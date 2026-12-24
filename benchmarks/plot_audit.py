"""Generate the audited deadline sensitivity figure and baseline table."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    with (folder/"sensitivity.csv").open() as f:
        rows = list(csv.DictReader(f))

    def subset(model, regime):
        return [r for r in rows if r["model"] == model and r["regime"] == regime and r["multiplier"] != "2.5s"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.15), constrained_layout=True)
    conditions = [
        ("v2", "nominal", "Nominal limits", "#1f558e", "-"),
        ("v2", "channel_shift", "Limited channel shifted", "#966417", "--"),
        ("v2", "closer", "Targets 25% closer", "#586c4b", "-."),
        ("v2", "farther", "Targets 25% farther", "#94637a", ":"),
        ("tip_proxy", "no_limiter", "No limiter, corrected contacts", "#444444", "--"),
    ]
    for model, regime, label, color, style in conditions:
        block = subset(model, regime)
        x = [float(r["multiplier"]) for r in block]
        axes[0].plot(x, [100 * float(r["G"]) for r in block], label=label, color=color,
                     linestyle=style, marker="o", markersize=4)
        if regime == "nominal":
            axes[0].fill_between(x, [100 * float(r["g_lower"]) for r in block],
                                 [100 * float(r["g_upper"]) for r in block], color=color, alpha=.15)
    block = subset("v2", "nominal")
    x = [float(r["multiplier"]) for r in block]
    for key, label, color in (("shortest", "Shortest Path", "#91691e"), ("max_z", "Max-Z", "#708344"),
                               ("analytic", "Analytic ETA", "#9c5a7e"), ("goal", "Goal-conditioned oracle", "#1f558e")):
        axes[1].plot(x, [100 * float(r[key]) for r in block], label=label, color=color, marker="o", markersize=4)
    for ax in axes:
        ax.axvline(1, color="#8d9499", linewidth=1)
        ax.grid(axis="y", alpha=.24)
        ax.set_xlabel("Multiplier on PARK and CROSS deadlines")
        ax.legend(frameon=False, fontsize=8, loc="best")
    axes[0].set_ylabel("Goal-conditioned − shared oracle (pp)")
    axes[1].set_ylabel("Success (%)")
    axes[0].set_title("Independent scenes across conditions")
    axes[1].set_title("Analytical policies, nominal limits")
    for ext in ("png", "pdf"):
        fig.savefig(folder/f"deadline_sensitivity.{ext}", dpi=200)

    with (folder/"baseline_table.tex").open("w") as f:
        end = r" \\" + "\n"
        f.write("\\begin{tabular}{llrrrrrr}\n\\toprule\n")
        f.write("Model & Condition & Shared & Goal & $G$ (pp) & Shortest & Max-Z & ETA" + end)
        f.write("\\midrule\n")
        for r in rows:
            if r["multiplier"] == "1.0":
                stats = [f"{100*float(r[k]):.2f}" for k in ("shared", "goal", "G", "shortest", "max_z", "analytic")]
                f.write(" & ".join([r["model"].replace("_", r"\_"), r["regime"].replace("_", r"\_"), *stats]) + end)
        f.write("\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
