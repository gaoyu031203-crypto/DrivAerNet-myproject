from __future__ import annotations

from config import (
    DATASET_NAMES,
    DATASET_SIZES,
    N_SPLITS,
    METRIC_DIR,
    FIG_DIR,
    PRED_DIR,
    USE_AUTOGLUON,
)
from data_loader import (
    load_raw_data,
    add_design_category,
    basic_check,
    get_datasets,
    build_xy,
    split_train_test,
)
from train import (
    get_model_builders,
    subsample_training_data,
    fit_predict_standard_model,
    fit_predict_autogluon,
)
from evaluate import (
    evaluate_regression,
    summarize_scores,
    save_json,
    save_prediction_csv,
)
from plot_utils import (
    plot_learning_curve_results,
    plot_pred_vs_true,
    plot_r2_heatmap,
    plot_95pct_bar_with_ci,
)


def main():
    df = load_raw_data()
    df = add_design_category(df)
    basic_check(df)

    datasets = get_datasets(df)
    datasets = {k: v for k, v in datasets.items() if k in DATASET_NAMES}

    model_builders = get_model_builders()
    all_results = {}

    for dataset_name, dataset in datasets.items():
        print(f"\n{'=' * 80}")
        print(f"Processing dataset: {dataset_name}")
        print(f"{'=' * 80}")

        X, y = build_xy(dataset)
        X_train_full, X_test, y_train_full, y_test = split_train_test(X, y)

        dataset_results = {}

        for model_name, model_builder in model_builders.items():
            print(f"\n{'-' * 60}")
            print(f"Model: {model_name}")
            print(f"{'-' * 60}")

            r2_results_by_size = {size: [] for size in DATASET_SIZES}

            for size in DATASET_SIZES:
                print(f"\nTraining size: {int(size * 100)}%")
                last_y_pred = None

                for split in range(N_SPLITS):
                    X_train, y_train = subsample_training_data(
                        X_train_full,
                        y_train_full,
                        train_size=size,
                        split_seed=split,
                    )

                    if model_name == "AutoGluon" and USE_AUTOGLUON:
                        _, y_pred = fit_predict_autogluon(
                            model_builder,
                            X_train,
                            y_train,
                            X_test,
                            y_test,
                        )
                    else:
                        _, y_pred = fit_predict_standard_model(
                            model_builder,
                            X_train,
                            y_train,
                            X_test,
                        )

                    metrics = evaluate_regression(y_test, y_pred)
                    r2_results_by_size[size].append(metrics["r2"])
                    last_y_pred = y_pred

                    print(
                        f"Split {split + 1}/{N_SPLITS} | "
                        f"R²={metrics['r2']:.4f}, "
                        f"MAE={metrics['mae']:.6f}, "
                        f"RMSE={metrics['rmse']:.6f}"
                    )

                pred_csv_path = PRED_DIR / f"{dataset_name}_{model_name}_{int(size * 100)}pct_predictions.csv"
                save_prediction_csv(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    y_true=y_test,
                    y_pred=last_y_pred,
                    file_path=pred_csv_path,
                )

                pred_fig_path = FIG_DIR / f"{dataset_name}_{model_name}_{int(size * 100)}pct_pred_vs_true.png"
                plot_pred_vs_true(
                    y_true=y_test,
                    y_pred=last_y_pred,
                    dataset_name=dataset_name,
                    model_name=f"{model_name}_{int(size * 100)}pct",
                    save_path=pred_fig_path,
                )

            results_summary = {
                str(size): summarize_scores(r2_results_by_size[size], N_SPLITS)
                for size in DATASET_SIZES
            }
            dataset_results[model_name] = results_summary

        all_results[dataset_name] = dataset_results

    result_json_path = METRIC_DIR / "model_results.json"
    save_json(all_results, result_json_path)
    print(f"\nSaved results to: {result_json_path}")

    learning_curve_fig = FIG_DIR / "results_plot.png"
    plot_learning_curve_results(
        results=all_results,
        dataset_sizes=DATASET_SIZES,
        save_path=learning_curve_fig,
    )
    print(f"Saved figure to: {learning_curve_fig}")

    heatmap_fig = FIG_DIR / "results_heatmap.png"
    plot_r2_heatmap(
        results=all_results,
        dataset_sizes=DATASET_SIZES,
        save_path=heatmap_fig,
    )
    print(f"Saved figure to: {heatmap_fig}")

    bar95_fig = FIG_DIR / "results_95pct_bar.png"
    plot_95pct_bar_with_ci(
        results=all_results,
        save_path=bar95_fig,
        size_key="0.95",
    )
    print(f"Saved figure to: {bar95_fig}")


if __name__ == "__main__":
    main()
