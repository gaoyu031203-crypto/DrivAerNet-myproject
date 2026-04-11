# Outputs Analysis Report
## Model ranking by dataset and train size (mean_r2)
### Fastback_F
- 20%: best=LightGBM mean_r2=0.6902 (std=0.0224, ci=0.0105), runner_up=GradientBoosting 0.6765, gap=0.0137
- 40%: best=LightGBM mean_r2=0.7236 (std=0.0133, ci=0.0062), runner_up=GradientBoosting 0.7228, gap=0.0008
- 60%: best=GradientBoosting mean_r2=0.7466 (std=0.0122, ci=0.0057), runner_up=LightGBM 0.7453, gap=0.0014
- 80%: best=GradientBoosting mean_r2=0.7605 (std=0.0093, ci=0.0044), runner_up=LightGBM 0.7539, gap=0.0066
- 95%: best=GradientBoosting mean_r2=0.7641 (std=0.0047, ci=0.0022), runner_up=LightGBM 0.7580, gap=0.0061
### Combined_All
- 20%: best=GradientBoosting mean_r2=0.7051 (std=0.0080, ci=0.0037), runner_up=LightGBM 0.6988, gap=0.0063
- 40%: best=LightGBM mean_r2=0.7407 (std=0.0076, ci=0.0036), runner_up=GradientBoosting 0.7382, gap=0.0025
- 60%: best=LightGBM mean_r2=0.7640 (std=0.0058, ci=0.0027), runner_up=XGBoost 0.7600, gap=0.0040
- 80%: best=LightGBM mean_r2=0.7794 (std=0.0056, ci=0.0026), runner_up=XGBoost 0.7741, gap=0.0053
- 95%: best=LightGBM mean_r2=0.7859 (std=0.0036, ci=0.0017), runner_up=XGBoost 0.7836, gap=0.0024

## Learning gain from 20% to 95%
### Fastback_F
- RandomForest: 0.2->0.95 mean_r2 0.6128->0.6977, +0.0850
- GradientBoosting: 0.2->0.95 mean_r2 0.6765->0.7641, +0.0876
- XGBoost: 0.2->0.95 mean_r2 0.6321->0.7465, +0.1145
- LightGBM: 0.2->0.95 mean_r2 0.6902->0.7580, +0.0678
### Combined_All
- RandomForest: 0.2->0.95 mean_r2 0.6522->0.7307, +0.0784
- GradientBoosting: 0.2->0.95 mean_r2 0.7051->0.7674, +0.0623
- XGBoost: 0.2->0.95 mean_r2 0.6913->0.7836, +0.0923
- LightGBM: 0.2->0.95 mean_r2 0.6988->0.7859, +0.0871

## Stability snapshot at 95% (lower std/ci is more stable)
### Fastback_F
- GradientBoosting: mean_r2=0.7641, std=0.0047, ci=0.0022
- RandomForest: mean_r2=0.6977, std=0.0052, ci=0.0025
- XGBoost: mean_r2=0.7465, std=0.0058, ci=0.0027
- LightGBM: mean_r2=0.7580, std=0.0059, ci=0.0028
### Combined_All
- RandomForest: mean_r2=0.7307, std=0.0021, ci=0.0010
- XGBoost: mean_r2=0.7836, std=0.0022, ci=0.0010
- GradientBoosting: mean_r2=0.7674, std=0.0022, ci=0.0011
- LightGBM: mean_r2=0.7859, std=0.0036, ci=0.0017

## Prediction residual stats by dataset/model/size
(residual = y_true - y_pred; +bias means under-prediction)
### Combined_All
- 20pct: best_rmse=GradientBoosting rmse=0.01203, mae=0.00939, bias=+0.00039, p90|e|=0.01978
- 40pct: best_rmse=LightGBM rmse=0.01119, mae=0.00867, bias=+0.00017, p90|e|=0.01878
- 60pct: best_rmse=LightGBM rmse=0.01058, mae=0.00815, bias=+0.00008, p90|e|=0.01709
- 80pct: best_rmse=LightGBM rmse=0.01017, mae=0.00795, bias=-0.00007, p90|e|=0.01589
- 95pct: best_rmse=LightGBM rmse=0.00994, mae=0.00769, bias=-0.00031, p90|e|=0.01545
### Fastback_F
- 20pct: best_rmse=LightGBM rmse=0.01014, mae=0.00783, bias=-0.00000, p90|e|=0.01597
- 40pct: best_rmse=LightGBM rmse=0.00889, mae=0.00691, bias=+0.00023, p90|e|=0.01441
- 60pct: best_rmse=LightGBM rmse=0.00835, mae=0.00659, bias=-0.00001, p90|e|=0.01404
- 80pct: best_rmse=LightGBM rmse=0.00830, mae=0.00647, bias=+0.00017, p90|e|=0.01359
- 95pct: best_rmse=GradientBoosting rmse=0.00821, mae=0.00640, bias=+0.00030, p90|e|=0.01319

## Final recommendations
- Fastback_F: pick GradientBoosting (95% mean_r2=0.7641, ci=0.0022)
- Combined_All: pick LightGBM (95% mean_r2=0.7859, ci=0.0017)