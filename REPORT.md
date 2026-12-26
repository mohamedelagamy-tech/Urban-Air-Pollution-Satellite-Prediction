# Urban Air Pollution Satellite Prediction - Project Report

## 1. Introduction

This project predicts daily PM2.5 concentrations from weather observations and Sentinel-5P satellite measurements. PM2.5 is fine particulate matter with a diameter below 2.5 micrometres and is an important air-quality and respiratory-health indicator. The challenge is to estimate it across many cities and days, including locations without ground-based air-quality sensors.

## 2. Motivation and objectives

Air quality can change with weather, emissions, and human activity; broad claims that it improved during COVID-19 do not describe every city. Satellite and weather data offer a way to track air quality where monitoring stations are sparse. The project objectives were to:

- Explore the data and its missingness, outliers, and geographic structure.
- Compare modelling before and after cleaning and feature engineering.
- Predict PM2.5 while validating generalization to locations not used for training.
- Examine whether satellite-data availability and location profiles improve predictions.
- Produce sample-key-aligned prediction submissions.

## 3. Dataset and preparation

The supplied training data contain 30,557 daily records from 340 `Place_ID`s, with 82 columns in the raw training table (including identifiers and target; 74 numeric predictors). The test table contains 16,136 records and 77 columns. The target is `target` (PM2.5); the submission key is `Place_ID X Date`. The challenge describes roughly three months of observations across hundreds of cities.

Exploratory analysis found substantial missingness, high outliers, uneven target distributions, and satellite-product availability patterns. Cleaning removed predictors with more than 80% missing values, median-imputed remaining numeric missing values, and retained outliers rather than risk deleting valid pollution extremes. Identifier keys were excluded from predictors. Engineered inputs included date/calendar, cloud and missingness summaries, CO-related aggregates, ratios, wind features, and later site-level means and standard deviations.

**Preprocessing comparison (five-fold grouped benchmark; lower RMSE is better):**

| Training representation | Best reported model | Mean RMSE (fold SD) | Mean MAE |
|---|---|---:|---:|
| Raw `Train.csv` | LightGBM, normalized | 32.350 (3.924) | 22.322 |
| `Train_Cleaned.csv` | LightGBM, unnormalized | 32.455 (3.917) | 22.404 |
| `features_selected_111.csv` | Four-model blend | 29.452 (3.360) | 19.896 |

Cleaning alone did not improve the LightGBM benchmark: RMSE increased by about 0.105. The selected/engineered feature table scored better, but this involved feature development and selection as well as preprocessing, so it is not a pure cleaning-only comparison.

## 4. Evaluation

The main validation method was five-fold `GroupKFold` by `Place_ID`, so a location was held out as a whole rather than allowing records from the same location in both training and validation. RMSE was the primary metric; MAE, R^2, and MAPE were also reported in the broad benchmark. MAPE can be unstable for target values near zero. Fold-to-fold variability was material, reflecting differences among locations.

Scores below are reported from the saved notebook outputs and CSVs. They are not all directly comparable: experiments used different feature sets, model configurations, and sometimes pooled out-of-fold RMSE rather than mean fold RMSE. No external leaderboard score is present in the project artifacts.

## 5. Approaches, results, limitations, and issues

### 5.1 EDA and cleaning - notebooks 01-02

- Reviewed distributions, correlations, missingness, and outliers; the initial analysis favoured tree-based models given uneven distributions and extreme values.
- Removed columns above the 80%-missing threshold, median-imputed remaining numeric values, and kept outliers.
- **Result:** the cleaned-table LightGBM score was slightly worse than raw data (32.455 vs. 32.350 RMSE).
- **Limitations:** a global missingness threshold can discard useful sparse signals; median imputation can erase information carried by missingness; retaining outliers leaves potentially influential extremes in the target and predictors.

### 5.2 Feature engineering, ablation, and PCA - notebook 03

- Started with a 115-feature engineered representation and tested feature groups with grouped validation. The notebook recorded a 30.9159 RMSE starting point; the selected 111-feature version after dropping `cloud_missing` and `daily_co` groups scored 31.1857 in that experiment.
- A separate initial baseline in the notebook reported 31.0893 RMSE.
- PCA with 50 components scored 33.5546 RMSE and was not retained.
- The resulting 111-feature dataset was carried into the broader model benchmark.
- **Limitations:** the ablation results varied by run/setup, and selecting features using the same dataset-level validation later used to report model performance can make the score optimistic. PCA reduced performance in the tested setup.

### 5.3 Broad regression benchmark and blending - notebook 04

The benchmark compared normalized and unnormalized pipelines across linear/ridge/Bayesian and polynomial models, PLS, KNN, tree models, boosting, SVR, and ensembles (including LightGBM, XGBoost, CatBoost, ExtraTrees, Random Forest, HistGradientBoosting, AdaBoost, Bagging, and GradientBoosting).

- On raw and cleaned tables, LightGBM was best at approximately 32.35 and 32.46 mean fold RMSE respectively.
- On the selected 111-feature table, LightGBM scored 29.664 (SD 3.365); normalized XGBoost scored 29.667.
- The equal four-model blend (LightGBM, XGBoost, CatBoost, ExtraTrees) scored **29.452 mean RMSE (SD 3.360), MAE 19.896**, the best score in this benchmark.
- **Limitations:** feature selection preceded this benchmark's cross-validation, so the score is not a fully independent estimate. MAPE is difficult to interpret near zero. The benchmark score is a validation estimate, not a public leaderboard result.

### 5.4 Hyperparameter tuning - notebook 05

Nested grouped tuning of LightGBM compared with an untuned baseline. Mean RMSE moved from **29.637 to 29.625** (reported improvement 0.043%); mean MAE remained approximately **20.060**. Some folds improved and others worsened.

A later multi-family search was staged with a fixed fold manifest, but its saved outputs do not show a complete, final search result; only partial fold output is present. The notebook notes that the full search would require hundreds of model fits.

- **Conclusion:** the completed tuning result was negligible and did not justify claiming a meaningful gain.
- **Limitations/issues:** computational cost was high; globally preselected features remained a caveat, which motivated leakage-safe follow-up work.

### 5.5 Satellite missingness and zero-block experiments - notebook 06

Using fixed grouped folds and a common LightGBM setup, five representations were compared:

| Representation | Pooled OOF RMSE |
|---|---:|
| Native NaNs | **32.518** |
| Median imputation | 32.582 |
| Product-family availability features | 32.647 |
| Zero-block indicators | 32.666 |
| Individual missingness indicators | 32.666 |

Native NaNs ranked first, but its paired location-bootstrap interval versus median imputation was **-0.158 to +0.020 RMSE** (1,000 resamples), crossing zero. The small apparent gain is therefore uncertain. More elaborate missingness indicators did not help in this experiment.

### 5.6 Final-model and submission artifacts - notebook 07

The final-model workflow validates feature availability, checks unique submission keys, aligns predictions to the sample-submission key order, clips predictions below zero, and saves refit model and submission artifacts. The repository contains final LightGBM/model joblib files and several candidate CSV submissions, including the champion blend. No official score for these submissions is recorded. The notebook's saved execution output reaches data/feature setup but does not preserve a complete final evaluation table, so the benchmark results above are the strongest documented performance evidence.

### 5.7 Leakage-safe feature selection - notebook 08

This experiment was designed to build features from raw train/test inputs and perform ExtraTrees-based feature selection inside grouped training folds, with input-only date, wind, missingness, lag, rolling, and ratio features. This avoids reusing the earlier global feature ranking.

- **Result:** no completed validation score or candidate submission is recorded.
- **Issue:** execution was interrupted with `KeyboardInterrupt` after feature construction. Repeated pandas `PerformanceWarning`s reported a highly fragmented DataFrame caused by inserting many columns individually.

### 5.8 Leakage-safe blend optimization - notebook 09

The notebook documents an exploratory screen of saved OOF predictions and a more rigorous nested, group-cross-fitted blend evaluation. It explicitly warns that optimizing and scoring a blend on the same historical OOF predictions is optimistic.

- **Result:** no executed cells or completed nested evaluation outputs are saved; no defensible score can be reported for this stage.
- **Limitation:** the intended nested inner refits are computationally expensive. The exploratory OOF screen must not be presented as unbiased validation.

### 5.9 Supervised-learning v2 - notebook 10

The raw 74 predictors were expanded to 95 engineered features and models were compared using five-fold `GroupKFold` by location. Stored pooled OOF RMSEs were:

| Model | Pooled OOF RMSE |
|---|---:|
| LightGBM, engineered | **32.268** |
| ExtraTrees, engineered | 32.413 |
| LightGBM, raw | 32.540 |
| HistGradientBoosting, engineered | 32.759 |
| CatBoost, engineered | 32.903 |

Engineering modestly helped LightGBM relative to its raw-input version, but this experiment did not beat the selected-feature benchmark.

- **Issue:** the notebook's saved execution encountered `ModuleNotFoundError: catboost`; the stored comparison CSV nevertheless contains a CatBoost row, so reproducing the whole table requires the missing dependency and a consistent environment.
- **Other caveat:** date-feature code emitted a pandas deprecation warning for `Series.dt.dayofweek`.

### 5.10 Place-profile experiment - notebook 11

This controlled experiment added target-free within-location predictor summaries to the 111-feature baseline, using the fixed five-fold location splits:

| Feature arm | Features | Pooled OOF RMSE | OOF MAE |
|---|---:|---:|---:|
| Baseline | 111 | 29.908 | 20.085 |
| Site means | 133 | 29.490 | 19.556 |
| Site means + standard deviations | 155 | **29.204** | **19.267** |

The 155-feature arm improved pooled RMSE by 0.704 versus this experiment's baseline. However, the paired `Place_ID` bootstrap 95% interval for that change was **-1.860 to +0.402**, which includes zero; the improvement is promising but not conclusive. A candidate submission was saved.

- **Limitations:** profiles use all predictor rows available for a location in the relevant partition. Although they do not use target values, this assumes batch access to the location's observations and may not be suitable for strictly forward-in-time or one-record-at-a-time prediction.

### 5.11 Place-level modeling follow-up - notebook 12

This notebook extended the profile model with neighbor summaries of other training places' target distributions and cross-fitted place-level model predictions. The validation used five folds grouped by `Place_ID`; the profile and target-derived neighbor features were recomputed within each fold.

| OOF approach | Pooled RMSE |
|---|---:|
| Four-champion blend, 111 features | 29.6472 |
| Same blend, centered 3-day smoothing (alpha 0.75) | 29.5634 |
| LightGBM with site profiles (`C_profiles`) | 28.9877 |
| Profiles plus nearest-neighbor summaries (`E_neighbors`) | 28.8715 |
| Profiles, neighbors, and place-model predictions (`F_neighborsPlaceModel`) | **28.5983** |

Smoothing `F_neighborsPlaceModel` reduced OOF RMSE from 28.5983 to 28.5775 and improved all five folds. A paired `Place_ID` bootstrap comparing F with C estimated a -0.3895 RMSE change, but its 95% interval (-1.2888, +0.5522) included zero; the probability of improvement was 0.8135. Against the four-champion OOF blend, F's estimated change was -1.049 (95% interval -2.308 to +0.166; probability of improvement 0.956), also with an interval crossing zero.

The notebook screened simple blends of C, F, and the four-champion OOF predictions. The best tested weights were 40% C, 40% F, and 20% champion blend: 28.2271 pooled OOF RMSE, five folds better than C, worst-fold RMSE 33.6261. Equal thirds scored 28.2367, only 0.0096 higher. This small margin is exploratory and was selected from the same OOF predictions, so it is not an unbiased estimate of the improvement.

**Leaderboard result:** the user-reported `submission_mix_3way.csv` received **29.60671063 (rank 33)**. It is an equal-thirds mix of the 155-feature profile submission, the smoothed F submission, and `profile_four_model_equal_blend_candidate.csv`. The notebook's OOF mix instead uses the 111-feature four-champion OOF predictions for its third component and unsmoothed, single-seed F OOF predictions. Therefore, the 28.2271/28.2367 OOF mix scores do not directly validate the submitted file.

The F candidate itself has 16,136 rows, unique keys matching the sample submission, and finite nonnegative predictions. It has not received a reported leaderboard score. The notebook's final blend cell has been revised to use the corresponding 111-feature champion submission and to score the smoothed F OOF component before writing a separate 40/40/20 candidate. That revised cell has not been executed, so no candidate file or new score from it is claimed here.

**Limitations and next step:** the F test predictions average three random seeds, whereas the saved F OOF predictions use one seed, so even the revised weight check is approximate. The next useful check is to run the revised cell and submit that candidate once; avoid repeatedly tuning weights against the leaderboard. For stronger evidence, regenerate multi-seed OOF predictions and evaluate blend weights inside nested location-grouped folds. The target-free location profiles assume batch access to each location's predictor rows, and centered smoothing is unsuitable for a strictly real-time forecast.

### 5.12 Train/test domain-shift audit

Location-level domain classifiers only weakly separated train from test sites (mean AUC 0.532 for logistic regression and 0.524 for ExtraTrees; random guessing is 0.5). The largest reported absolute standardized mean difference among audited site-profile features was about 0.273. This suggests modest, not zero, distribution shift; the audit does not prove that model errors are unaffected by it.

## 6. Overall findings and remaining caveats

The best reported leaderboard result is currently the equal-thirds `submission_mix_3way.csv` at 29.60671063 (rank 33). Notebook 12's best explored grouped-OOF mix is 40/40/20 C/F/champion at 28.2271, but it is only a screening score and does not directly match the submitted mix's components. The F place-level model scored 28.5983 OOF before smoothing and 28.5775 after smoothing; its bootstrap interval still includes no gain. A corrected, separate 40/40/20 candidate is prepared in notebook 12 but its cell has not yet been run or leaderboard-tested.

The main methodological risk was validation optimism from selecting features or blends using the same OOF evidence later used to quote performance. Grouping by location, fixed fold manifests, and the leakage-safe follow-up designs address this risk, but the leakage-safe feature-selection run was interrupted and the nested blend run was not executed. Results across distinct notebooks should not be treated as directly comparable. Finally, no public leaderboard result or independent ground-sensor validation is available, so real-world accuracy and transfer to future dates remain unverified.
