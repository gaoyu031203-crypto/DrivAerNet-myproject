from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curve_results(
    results: Dict[str, Dict[str, Dict[str, float]]],
    dataset_sizes: List[float],
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    sizes = [int(size * 100) for size in dataset_sizes]
    sizes[-1] = 100

    category_names = {
        "Fastback_F": "Fastback Only",
        "Combined_All": "Fastback + Notchback + Estateback",
    }

    fig, axes = plt.subplots(1, len(results), figsize=(18, 6), sharey=False)
    if len(results) == 1:
        axes = [axes]

    for idx, (dataset_name, dataset_results) in enumerate(results.items()):
        ax = axes[idx]

        for model_name, results_summary in dataset_results.items():
            mean_r2 = [results_summary[str(size)]["mean_r2"] for size in dataset_sizes]
            ci_r2 = [results_summary[str(size)]["ci"] for size in dataset_sizes]

            ax.plot(sizes, mean_r2, marker="o", linewidth=2, label=model_name)
            ax.fill_between(
                sizes,
                np.array(mean_r2) - np.array(ci_r2),
                np.array(mean_r2) + np.array(ci_r2),
                alpha=0.2,
            )

        ax.set_xlabel("Percentage of Training Data (%)")
        ax.set_ylabel("R²")
        ax.set_title(category_names.get(dataset_name, dataset_name))
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_pred_vs_true(y_true, y_pred, dataset_name: str, model_name: str, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")
    plt.xlabel("True Average Cd")
    plt.ylabel("Predicted Average Cd")
    plt.title(f"{dataset_name} - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_r2_heatmap(
    results: Dict[str, Dict[str, Dict[str, float]]],
    dataset_sizes: List[float],
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    size_labels = [f"{int(size * 100)}%" for size in dataset_sizes]
    size_keys = [str(size) for size in dataset_sizes]
    dataset_items = list(results.items())
    fig, axes = plt.subplots(1, len(dataset_items), figsize=(8 * len(dataset_items), 5), squeeze=False)

    global_min = np.inf
    global_max = -np.inf
    matrices = []
    model_names_all = []
    for _, dataset_results in dataset_items:
        model_names = list(dataset_results.keys())
        model_names_all.append(model_names)
        mat = np.array(
            [[dataset_results[m][k]["mean_r2"] for k in size_keys] for m in model_names],
            dtype=float,
        )
        matrices.append(mat)
        global_min = min(global_min, float(mat.min()))
        global_max = max(global_max, float(mat.max()))

    for idx, (dataset_name, _) in enumerate(dataset_items):
        ax = axes[0, idx]
        mat = matrices[idx]
        model_names = model_names_all[idx]

        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=global_min, vmax=global_max)
        ax.set_xticks(np.arange(len(size_labels)))
        ax.set_xticklabels(size_labels)
        ax.set_yticks(np.arange(len(model_names)))
        ax.set_yticklabels(model_names)
        ax.set_xlabel("Training Data Size")
        ax.set_ylabel("Model")
        ax.set_title(f"{dataset_name} - mean R2")

        # Annotate each grid cell for quick side-by-side comparison.
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                text_color = "white" if val > (global_min + global_max) / 2 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=text_color, fontsize=9)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92)
    cbar.set_label("mean R2")
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_95pct_bar_with_ci(
    results: Dict[str, Dict[str, Dict[str, float]]],
    save_path: Path,
    size_key: str = "0.95",
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_items = list(results.items())
    fig, axes = plt.subplots(1, len(dataset_items), figsize=(8 * len(dataset_items), 5), squeeze=False)

    for idx, (dataset_name, dataset_results) in enumerate(dataset_items):
        ax = axes[0, idx]
        rows = []
        for model_name, summary in dataset_results.items():
            vals = summary.get(size_key)
            if vals is None:
                continue
            rows.append((model_name, vals["mean_r2"], vals["ci"]))

        rows.sort(key=lambda x: x[1], reverse=True)
        model_names = [r[0] for r in rows]
        mean_vals = [r[1] for r in rows]
        ci_vals = [r[2] for r in rows]
        x = np.arange(len(model_names))

        bars = ax.bar(x, mean_vals, yerr=ci_vals, capsize=4, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=20, ha="right")
        ax.set_ylabel("mean R2")
        ax.set_title(f"{dataset_name} - 95% Train Size")
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)

        for bar, val in zip(bars, mean_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

