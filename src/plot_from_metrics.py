from __future__ import annotations

import json

from config import DATASET_SIZES, FIG_DIR, METRIC_DIR
from plot_utils import plot_learning_curve_results, plot_r2_heatmap, plot_95pct_bar_with_ci


def main() -> None:
    result_json_path = METRIC_DIR / "model_results.json"
    if not result_json_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {result_json_path}. Run main.py first to generate results."
        )

    with open(result_json_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    learning_curve_fig = FIG_DIR / "results_plot.png"
    plot_learning_curve_results(results=results, dataset_sizes=DATASET_SIZES, save_path=learning_curve_fig)
    print(f"Saved figure to: {learning_curve_fig}")

    heatmap_fig = FIG_DIR / "results_heatmap.png"
    plot_r2_heatmap(results=results, dataset_sizes=DATASET_SIZES, save_path=heatmap_fig)
    print(f"Saved figure to: {heatmap_fig}")

    bar95_fig = FIG_DIR / "results_95pct_bar.png"
    plot_95pct_bar_with_ci(results=results, save_path=bar95_fig, size_key="0.95")
    print(f"Saved figure to: {bar95_fig}")


if __name__ == "__main__":
    main()

