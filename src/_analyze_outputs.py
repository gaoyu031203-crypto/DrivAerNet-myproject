import json
from pathlib import Path
import pandas as pd
import numpy as np
root = Path(r"E:\DrivAerNet\myproject\src\_outputs_snapshot")
metrics_path = root / "metrics" / "model_results.json"
pred_dir = root / "predictions"
lines = []
lines.append("# Outputs Analysis Report")
if not metrics_path.exists():
    lines.append("metrics/model_results.json not found")
    Path(r"E:\DrivAerNet\myproject\src\_outputs_snapshot\analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
    raise SystemExit
data = json.loads(metrics_path.read_text(encoding="utf-8"))
lines.append("## Model ranking by dataset and train size (mean_r2)")
for dname, models in data.items():
    lines.append(f"### {dname}")
    sizes = sorted({float(s) for m in models.values() for s in m.keys()})
    for sz in sizes:
        k = str(sz)
        rows = []
        for mname, mvals in models.items():
            v = mvals[k]
            rows.append((mname, v["mean_r2"], v["std_r2"], v["ci"]))
        rows.sort(key=lambda x: x[1], reverse=True)
        best, second = rows[0], rows[1]
        gap = best[1] - second[1]
        lines.append(
            f"- {int(sz*100)}%: best={best[0]} mean_r2={best[1]:.4f} (std={best[2]:.4f}, ci={best[3]:.4f}), "
            f"runner_up={second[0]} {second[1]:.4f}, gap={gap:.4f}"
        )
lines.append("\n## Learning gain from 20% to 95%")
for dname, models in data.items():
    lines.append(f"### {dname}")
    for mname, mvals in models.items():
        r20 = mvals["0.2"]["mean_r2"]
        r95 = mvals["0.95"]["mean_r2"]
        improve = r95 - r20
        lines.append(f"- {mname}: 0.2->0.95 mean_r2 {r20:.4f}->{r95:.4f}, +{improve:.4f}")
lines.append("\n## Stability snapshot at 95% (lower std/ci is more stable)")
for dname, models in data.items():
    lines.append(f"### {dname}")
    rows = []
    for mname, mvals in models.items():
        v = mvals["0.95"]
        rows.append((mname, v["mean_r2"], v["std_r2"], v["ci"]))
    rows.sort(key=lambda x: (x[2], x[3]))
    for m in rows:
        lines.append(f"- {m[0]}: mean_r2={m[1]:.4f}, std={m[2]:.4f}, ci={m[3]:.4f}")
# residual stats from predictions
lines.append("\n## Prediction residual stats by dataset/model/size")
lines.append("(residual = y_true - y_pred; +bias means under-prediction)")
records = []
for fp in sorted(pred_dir.glob("*.csv")):
    df = pd.read_csv(fp)
    if not {"y_true", "y_pred"}.issubset(df.columns):
        continue
    e = (df["y_true"] - df["y_pred"]).to_numpy(dtype=float)
    name = fp.stem.replace("_predictions", "")
    # split name into dataset/model/size from right
    parts = name.split("_")
    size = parts[-1]
    model = parts[-2]
    dataset = "_".join(parts[:-2])
    records.append({
        "dataset": dataset,
        "model": model,
        "size": size,
        "n": len(df),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(e)),
        "p90_abs_e": float(np.percentile(np.abs(e), 90)),
    })
rdf = pd.DataFrame(records)
for d in sorted(rdf["dataset"].unique()):
    lines.append(f"### {d}")
    sub = rdf[rdf["dataset"] == d]
    # best by RMSE in each size
    for size in ["20pct","40pct","60pct","80pct","95pct"]:
        ss = sub[sub["size"] == size].sort_values("rmse")
        if ss.empty:
            continue
        row = ss.iloc[0]
        lines.append(f"- {size}: best_rmse={row['model']} rmse={row['rmse']:.5f}, mae={row['mae']:.5f}, bias={row['bias']:+.5f}, p90|e|={row['p90_abs_e']:.5f}")
# overall best per dataset by 95pct mean_r2
lines.append("\n## Final recommendations")
for dname, models in data.items():
    rows = [(m, v["0.95"]["mean_r2"], v["0.95"]["ci"]) for m, v in models.items()]
    rows.sort(key=lambda x: x[1], reverse=True)
    best = rows[0]
    lines.append(f"- {dname}: pick {best[0]} (95% mean_r2={best[1]:.4f}, ci={best[2]:.4f})")
Path(r"E:\DrivAerNet\myproject\src\_outputs_snapshot\analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
