Credit Risk Scorecard: Give Me Some Credit
================

End-to-end PD scorecard built in R (`scorecard`, `glm`) on the *Give Me
Some Credit* dataset (150k rows, ~6.7% default rate).

Main test set (30% holdout) results: - **AUC:** 0.839 (Train: 0.849) \|
**KS:** 0.521 - **Score PSI:** 0.0005 - **Binomial calibration test:** p
= 0.2473 (predicted PD 6.56% vs. actual 6.69%)

------------------------------------------------------------------------

## 1. Load Data & Train/Test Split

Drop the row index column and split 70/30. With ~7,000 defaults in the
training set, I kept the original class balance so predicted
probabilities match the true default rate without needing an intercept
adjustment later.

``` r
library(scorecard)
library(dplyr)

df <- read.csv("cs-training.csv") %>%
  select(-1)

df_list <- split_df(df, y = "SeriousDlqin2yrs", ratio = c(0.7, 0.3), seed = 42)
train <- df_list$train
test  <- df_list$test
```

------------------------------------------------------------------------

## 2. Data Cleaning

Instead of imputing missing values or capping outliers, I converted
system placeholder codes and invalid ratios to `NA` so `woebin()` groups
them into a separate `missing` bin: - `age == 0` -\> `NA` - `96` and
`98` in the three past-due columns -\> `NA` (system codes, not actual
delinquency counts) - `DebtRatio` where `MonthlyIncome` is missing or
`0` -\> `NA` (when income is missing, `DebtRatio` records raw dollar
debt instead of a ratio, creating values up to 300k+)

``` r
clean_gmsc <- function(data) {
  data %>%
    mutate(
      age = ifelse(age == 0, NA, age),
      NumberOfTime30.59DaysPastDueNotWorse = ifelse(NumberOfTime30.59DaysPastDueNotWorse %in% c(96, 98), NA, NumberOfTime30.59DaysPastDueNotWorse),
      NumberOfTime60.89DaysPastDueNotWorse = ifelse(NumberOfTime60.89DaysPastDueNotWorse %in% c(96, 98), NA, NumberOfTime60.89DaysPastDueNotWorse),
      NumberOfTimes90DaysLate              = ifelse(NumberOfTimes90DaysLate %in% c(96, 98), NA, NumberOfTimes90DaysLate),
      DebtRatio = ifelse(is.na(MonthlyIncome) | MonthlyIncome == 0, NA, DebtRatio)
    )
}

train_yclean <- clean_gmsc(train)
test_yclean  <- clean_gmsc(test)

prop.table(table(train_yclean$SeriousDlqin2yrs))
```

    ## 
    ##          0          1 
    ## 0.93324427 0.06675573

``` r
prop.table(table(test_yclean$SeriousDlqin2yrs))
```

    ## 
    ##         0         1 
    ## 0.9329646 0.0670354

------------------------------------------------------------------------

## 3. WoE Binning & IV Selection

Filter out variables with `IV < 0.02`
(`NumberOfTime60.89DaysPastDueNotWorse` drops out here). For
`NumberRealEstateLoansOrLines`, I set manual cutoffs at `c(1, 2)` so the
WoE trend stays monotonic.

``` r
bins <- woebin(train_yclean, y = "SeriousDlqin2yrs")
```

    ## ✔ Binning on 104800 rows and 11 columns in 00:00:01

``` r
iv_table <- data.frame(
  var = names(bins),
  iv  = sapply(bins, function(x) unique(x$total_iv))
) %>%
  arrange(desc(iv))
iv_table
```

    ##                                                                       var
    ## RevolvingUtilizationOfUnsecuredLines RevolvingUtilizationOfUnsecuredLines
    ## NumberOfTimes90DaysLate                           NumberOfTimes90DaysLate
    ## NumberOfTime30.59DaysPastDueNotWorse NumberOfTime30.59DaysPastDueNotWorse
    ## age                                                                   age
    ## NumberOfOpenCreditLinesAndLoans           NumberOfOpenCreditLinesAndLoans
    ## MonthlyIncome                                               MonthlyIncome
    ## DebtRatio                                                       DebtRatio
    ## NumberRealEstateLoansOrLines                 NumberRealEstateLoansOrLines
    ## NumberOfDependents                                     NumberOfDependents
    ## NumberOfTime60.89DaysPastDueNotWorse NumberOfTime60.89DaysPastDueNotWorse
    ##                                              iv
    ## RevolvingUtilizationOfUnsecuredLines 1.08037519
    ## NumberOfTimes90DaysLate              0.80359622
    ## NumberOfTime30.59DaysPastDueNotWorse 0.69202646
    ## age                                  0.24524942
    ## NumberOfOpenCreditLinesAndLoans      0.06956008
    ## MonthlyIncome                        0.06600859
    ## DebtRatio                            0.06515159
    ## NumberRealEstateLoansOrLines         0.05245048
    ## NumberOfDependents                   0.03374325
    ## NumberOfTime60.89DaysPastDueNotWorse 0.00000000

``` r
keep_var    <- iv_table$var[iv_table$iv >= 0.02]
train_clean <- train_yclean[, c("SeriousDlqin2yrs", keep_var), with = FALSE]
test_clean  <- test_yclean[,  c("SeriousDlqin2yrs", keep_var), with = FALSE]

# Manual split points on real estate loans to keep WoE monotonic
#adj_woe <- woebin_adj(train_clean,y="SeriousDlqin2yrs",bins=bins_clean["RevolvingUtilizationOfUnsecuredLines"])
breaks_adj <- list(NumberRealEstateLoansOrLines = c(1, 2))
bins_adj   <- woebin(train_clean, y = "SeriousDlqin2yrs", breaks_list = breaks_adj)
```

    ## ✔ Binning on 104800 rows and 10 columns in 00:00:01

``` r
woebin_plot(bins_adj[c("RevolvingUtilizationOfUnsecuredLines", "NumberOfTimes90DaysLate", "DebtRatio", "NumberRealEstateLoansOrLines")])
```

    ## $RevolvingUtilizationOfUnsecuredLines

![](02_scorecard_files/figure-gfm/woe-binning-1.png)<!-- -->

    ## 
    ## $NumberOfTimes90DaysLate

![](02_scorecard_files/figure-gfm/woe-binning-2.png)<!-- -->

    ## 
    ## $DebtRatio

![](02_scorecard_files/figure-gfm/woe-binning-3.png)<!-- -->

    ## 
    ## $NumberRealEstateLoansOrLines

![](02_scorecard_files/figure-gfm/woe-binning-4.png)<!-- -->

------------------------------------------------------------------------

## 4. Logistic Regression & VIF Check

Stepwise selection drops `MonthlyIncome_woe` (`p = 0.76`, likely because
its signal overlaps with `DebtRatio_woe` and credit utilization) and
keeps 8 variables. All coefficients are positive as expected, and `GVIF`
values are all under 1.4.

``` r
train_woe <- woebin_ply(train_clean, bins_adj)
```

    ## ✔ Woe transformating on 104800 rows and 9 columns in 00:00:01

``` r
test_woe  <- woebin_ply(test_clean,  bins_adj)
```

    ## ✔ Woe transformating on 45200 rows and 9 columns in 00:00:01

``` r
m1     <- glm(SeriousDlqin2yrs ~ ., family = binomial(), data = train_woe)
m_step <- step(m1, direction = "both", trace = FALSE)

summary(m_step)
```

    ## 
    ## Call:
    ## glm(formula = SeriousDlqin2yrs ~ RevolvingUtilizationOfUnsecuredLines_woe + 
    ##     NumberOfTimes90DaysLate_woe + NumberOfTime30.59DaysPastDueNotWorse_woe + 
    ##     age_woe + DebtRatio_woe + NumberRealEstateLoansOrLines_woe, 
    ##     family = binomial(), data = train_woe)
    ## 
    ## Coefficients:
    ##                                          Estimate Std. Error  z value Pr(>|z|)
    ## (Intercept)                              -2.62613    0.01511 -173.857   <2e-16
    ## RevolvingUtilizationOfUnsecuredLines_woe  0.66245    0.01446   45.805   <2e-16
    ## NumberOfTimes90DaysLate_woe               0.61727    0.01323   46.647   <2e-16
    ## NumberOfTime30.59DaysPastDueNotWorse_woe  0.61738    0.01508   40.933   <2e-16
    ## age_woe                                   0.47585    0.03180   14.966   <2e-16
    ## DebtRatio_woe                             0.85277    0.05591   15.254   <2e-16
    ## NumberRealEstateLoansOrLines_woe          0.61658    0.07402    8.329   <2e-16
    ##                                             
    ## (Intercept)                              ***
    ## RevolvingUtilizationOfUnsecuredLines_woe ***
    ## NumberOfTimes90DaysLate_woe              ***
    ## NumberOfTime30.59DaysPastDueNotWorse_woe ***
    ## age_woe                                  ***
    ## DebtRatio_woe                            ***
    ## NumberRealEstateLoansOrLines_woe         ***
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## (Dispersion parameter for binomial family taken to be 1)
    ## 
    ##     Null deviance: 51387  on 104799  degrees of freedom
    ## Residual deviance: 39176  on 104793  degrees of freedom
    ## AIC: 39190
    ## 
    ## Number of Fisher Scoring iterations: 6

``` r
scorecard::vif(m_step, merge_coef = TRUE)
```

    ##                                    variable   Estimate Std. Error   z value
    ##                                      <char>      <num>      <num>     <num>
    ## 1:                              (Intercept) -2.6261263     0.0151 -173.8567
    ## 2: RevolvingUtilizationOfUnsecuredLines_woe  0.6624484     0.0145   45.8055
    ## 3:              NumberOfTimes90DaysLate_woe  0.6172746     0.0132   46.6469
    ## 4: NumberOfTime30.59DaysPastDueNotWorse_woe  0.6173809     0.0151   40.9328
    ## 5:                                  age_woe  0.4758465     0.0318   14.9655
    ## 6:                            DebtRatio_woe  0.8527666     0.0559   15.2535
    ## 7:         NumberRealEstateLoansOrLines_woe  0.6165763     0.0740    8.3294
    ##    Pr(>|z|)     gvif
    ##       <num>    <num>
    ## 1:        0       NA
    ## 2:        0 1.143476
    ## 3:        0 1.106906
    ## 4:        0 1.066313
    ## 5:        0 1.048348
    ## 6:        0 1.186086
    ## 7:        0 1.223771

------------------------------------------------------------------------

## 5. Scorecard Scaling & Validation (ROC / KS / PSI)

Scale log-odds to points (`points0 = 600`, `odds0 = 1/19`, `pdo = 50`).
Test AUC is `0.8386` (down ~1% from train `0.8492`), and score PSI
between train and test is `0.0005`.

``` r
pred_list <- list(
  train = predict(m_step, newdata = train_woe, type = "response"),
  test  = predict(m_step, newdata = test_woe,  type = "response")
)
y_list <- list(
  train = train_woe$SeriousDlqin2yrs,
  test  = test_woe$SeriousDlqin2yrs
)

performance <- perf_eva(pred = pred_list, label = y_list, show_plot = c("ks", "roc"))
```

![](02_scorecard_files/figure-gfm/validation-psi-1.png)<!-- -->

``` r
performance$binomial_metric
```

    ## $train
    ##           MSE      RMSE   LogLoss        R2        KS       AUC      Gini
    ##         <num>     <num>     <num>     <num>     <num>     <num>     <num>
    ## 1: 0.05134436 0.2265929 0.1869078 0.1758451 0.5426921 0.8468418 0.6936835
    ## 
    ## $test
    ##           MSE      RMSE   LogLoss        R2        KS       AUC      Gini
    ##         <num>     <num>     <num>     <num>     <num>     <num>     <num>
    ## 1: 0.05185393 0.2277146 0.1882319 0.1708897 0.5447578 0.8479648 0.6959296

``` r
# Build scorecard and check score stability (PSI)
card <- scorecard(bins_adj, m_step, points0 = 600, odds0 = 1/19, pdo = 50)
score_list <- list(
  train = scorecard_ply(train_clean, card, only_total_score = TRUE),
  test  = scorecard_ply(test_clean,  card, only_total_score = TRUE)
)

psi_res <- perf_psi(score = score_list, label = y_list, show_plot = TRUE)
psi_res$psi
```

    ##    variable    dataset          psi
    ##      <char>     <char>        <num>
    ## 1:    score train_test 0.0002594336

``` r
# Check rank-ordering on final scores (negated since higher score = lower risk)
performance_score <- perf_eva(
  pred  = list(train = -score_list$train$score, test = -score_list$test$score),
  label = y_list,
  show_plot = c("ks","roc","Gini")
)
```

![](02_scorecard_files/figure-gfm/validation-psi-2.png)<!-- -->

``` r
performance_score$binomial_metric
```

    ## $train
    ##         MSE     RMSE LogLoss       R2        KS       AUC      Gini
    ##       <num>    <num>   <num>    <num>     <num>     <num>     <num>
    ## 1: 400072.4 632.5127     NaN -6421768 0.5421144 0.8468761 0.6937523
    ## 
    ## $test
    ##         MSE     RMSE LogLoss       R2        KS       AUC     Gini
    ##       <num>    <num>   <num>    <num>     <num>     <num>    <num>
    ## 1: 400098.9 632.5337     NaN -6397318 0.5442618 0.8479835 0.695967

------------------------------------------------------------------------

## 6. Calibration Backtest

On the 30% test set, the exact binomial test gives `p = 0.2473` (no
significant gap between average predicted PD of 6.56% and actual default
rate of 6.69%). Splitting into 5 risk tiers, actual default rates step
up cleanly from 0.7% in Tier 1 to 22.2% in Tier 5.

``` r
binom.test(x = sum(y_list$test), n = length(y_list$test), p = mean(pred_list$test, na.rm = TRUE))
```

    ## 
    ##  Exact binomial test
    ## 
    ## data:  sum(y_list$test) and length(y_list$test)
    ## number of successes = 3030, number of trials = 45200, p-value = 0.3888
    ## alternative hypothesis: true probability of success is not equal to 0.06603135
    ## 95 percent confidence interval:
    ##  0.06474671 0.06937989
    ## sample estimates:
    ## probability of success 
    ##              0.0670354

``` r
data.frame(actual = y_list$test, pred = pred_list$test) %>%
  filter(!is.na(pred)) %>%
  mutate(tier = ntile(pred, 5)) %>%
  group_by(tier) %>%
  summarise(
    n         = n(),
    pred_pd   = round(mean(pred), 3),
    actual_pd = round(mean(actual), 3)
  )
```

    ## # A tibble: 5 × 4
    ##    tier     n pred_pd actual_pd
    ##   <int> <int>   <dbl>     <dbl>
    ## 1     1  9040   0.011     0.005
    ## 2     2  9040   0.016     0.011
    ## 3     3  9040   0.026     0.028
    ## 4     4  9040   0.056     0.061
    ## 5     5  9040   0.221     0.23
