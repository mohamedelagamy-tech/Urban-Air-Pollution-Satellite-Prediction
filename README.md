# Urban Air Pollution Satellite Prediction using regression 

Predicting daily PM2.5 concentrations from weather observations and Sentinel-5P satellite measurements, including at locations without ground-based air-quality sensors.

**Team:** Mohamed Mazen Elagamy · Yassin Ossama Sabry · Mohamed Ashraf · Youssef Akram

**Best leaderboard score:** 29.60671063 RMSE (rank #33) with `submission_mix_3way.csv`

**Status:** experimentation has ended.

## Objectives

- Explore missingness, outliers and geographic structure.
- Compare modelling before and after cleaning and feature engineering.
- Predict PM2.5 at locations not used for training.
- Test whether satellite-data availability and location profiles help.

## Data

| Item | Value |
|---|---|
| Training set | 30,557 daily records, 340 locations, 82 columns (74 numeric predictors) |
| Test set | 16,136 records, 77 columns |
| Target | `target` (PM2.5) |
| Submission key | `Place_ID X Date` |

Cleaning drops predictors with more than 80% missing values, median-imputes the remaining numeric gaps and keeps outliers. Engineered features cover dates, wind, cloud and missingness summaries, CO aggregates, ratios and location-level statistics.

## Getting started

```bash
pip install numpy pandas scikit-learn lightgbm xgboost catboost matplotlib jupyter
```

1. Put `Train.csv`, `Test.csv` and `SampleSubmission.csv` in `Data/` at the project root.
2. Run the notebooks in numerical order.
3. Before notebook 12, check that these exist:
   - `Data/features_selected_111.csv`
   - `results/missingness_availability_experiment/fold_manifest.csv`
   - `results/oof_predictions/`

Candidate submissions are written to `submissions/`.

## Notebooks

| No. | Topic | Outcome |
|---|---|---|
| 01–02 | EDA and cleaning | Cleaning alone did not improve LightGBM |
| 03 | Feature engineering, ablation, PCA | 111 features selected; PCA rejected |
| 04 | Model benchmark and blending | Four-model blend performed best |
| 05 | Hyperparameter tuning | Negligible gain |
| 06 | Satellite missingness | Native NaNs ranked first, within uncertainty |
| 07 | Final model and submissions | Submission workflow |
| 08 | Leakage-safe feature selection | Interrupted, no score |
| 09 | Nested blend evaluation | Not executed |
| 10 | Supervised learning v2 | Did not beat the 111-feature benchmark |
| 11 | Location profiles | Improved OOF RMSE, within uncertainty |
| 12 | Place-level modelling | Best out-of-fold results |

## Validation

Five-fold `GroupKFold` by `Place_ID`, so each location is held out as a whole. RMSE is the primary metric. Scores from different experiments are not all directly comparable, as feature sets, configurations and RMSE aggregation differ.

## Results

### Preprocessing (mean fold RMSE)

| Representation | Best model | RMSE (SD) | MAE |
|---|---|---:|---:|
| Raw | LightGBM, normalized | 32.350 (3.924) | 22.322 |
| Cleaned | LightGBM, unnormalized | 32.455 (3.917) | 22.404 |
| 111 selected features | LightGBM + XGBoost + CatBoost + ExtraTrees | **29.452 (3.360)** | **19.896** |

### Location profiles, notebook 11 (pooled OOF)

| Feature set | Features | RMSE | MAE |
|---|---:|---:|---:|
| Baseline | 111 | 29.908 | 20.085 |
| + site means | 133 | 29.490 | 19.556 |
| + site means and standard deviations | 155 | **29.204** | **19.267** |

### Place-level modelling, notebook 12 (pooled OOF)

| Approach | RMSE |
|---|---:|
| Four-model blend, 111 features | 29.6472 |
| Same blend, 3-day smoothing | 29.5634 |
| C: site profiles | 28.9877 |
| E: C + nearest-neighbour summaries | 28.8715 |
| F: E + place-model predictions | 28.5983 |
| F, smoothed | **28.5775** |
| Exploratory mix: 40% C, 40% F, 20% blend | 28.2271 |

The mix weights were chosen on the same out-of-fold predictions used to score them, so 28.2271 is optimistic.

### Leaderboard

The submitted file is an equal-thirds mix of the 155-feature profile submission, the smoothed F submission and the four-model profile blend candidate. Its components differ from those in the out-of-fold mix above, so that score does not directly validate it.

### Train/test shift

Location-level classifiers barely separated train from test sites (mean AUC 0.524–0.532), suggesting modest shift.

## Limitations

- The bootstrap intervals for the profile and place-level gains include zero.
- Features for the 111-column set were selected before cross-validation.
- Location profiles assume batch access to all of a location's rows.
- Centred smoothing uses later days, so it is unsuitable for real-time forecasting.
- F test predictions average three seeds; its out-of-fold predictions use one.
- There is no independent ground-sensor validation.
