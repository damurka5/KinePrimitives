"""Optional report figure. Requires matplotlib, tested with 3.9.2."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from analyze_design import conflict_counts, read, summarize


def plot(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    report = summarize(folder)
    deadline = report["exploratory_b_deadline_ms"]
    data = {}
    for mode in ["unlimited", "limited"]:
        _, col = read(folder / (mode + ".csv"), manifest)
        if not col("success").all():
            raise ValueError("This plot requires observed completion times for all candidates")
        data[mode] = col("b_ticks") * manifest["timestep_s"] * 1000

    ink, gray, grid, teal, orange = "#14283e", "#506477", "#dce3e9", "#00756f", "#b95119"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "xtick.color": gray, "ytick.color": gray, "font.size": 10})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=.062, right=.975, top=.72, bottom=.23, wspace=.37)
    fig.text(.036, .913, "Когда для двух целей нужны разные точки перехода?",
             fontsize=18, weight="bold")
    fig.text(.036, .85, "CDPR в MuJoCo    /    64 раскладки × 4 цепочки    /    Две цели и пять точек завершения первого навыка",
             color=gray, fontsize=11)
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
        a.grid(axis="y", color=grid, lw=.8)
    ax.set_title("Выигрыш от знания цели, п.п.", loc="left", pad=14, weight="bold")
    for mode, color, name in [("limited", teal, "С ограничением"),
                              ("unlimited", "#8297b0", "Без ограничения")]:
        ts, n = conflict_counts(data[mode])
        y = n * 50 / (manifest["scene_count"] * 4)
        ax.step(np.r_[0, ts, 2500] / 1000, np.r_[0, y, 0], color=color, lw=1.65,
                where="post", label=name)
    ax.axhline(5, color=orange, ls="--", lw=1)
    ax.text(2.49, 5.16, "Порог 5 п.п.", ha="right", color=orange)
    ax.axvline(deadline / 1000, color=gray, ls=":", lw=1)
    ax.set(xlim=(.36, 2.53), ylim=(-.08, 5.65), xticks=[.5, 1, 1.5, 2, 2.5])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))
    ax.set_xlabel("Лимит времени второго навыка, с", labelpad=9)
    ax.legend(loc="center right", bbox_to_anchor=(1, .62), frameon=False, fontsize=9)
    ax.annotate("Исходный лимит", (2.5, .04), (2.46, .9), ha="right", fontsize=9,
                arrowprops=dict(arrowstyle="->", color=ink))
    bx.set_title("Сцена 14   /   SHIFT → CROSS", loc="left", pad=14, weight="bold")
    values = data["limited"][14, 3]
    bx.axvspan(900, deadline, alpha=.07, color=teal)
    bx.axvline(deadline, ls="--", color=gray, lw=1)
    bx.text(deadline, 4.56, f"{deadline} мс", ha="center", color=gray, fontsize=9)
    for i, name in enumerate(["Левая цель", "Правая цель"]):
        bx.scatter(values[i], np.arange(4, -1, -1), s=64, color=["#2366ad", "#ca4640"][i],
                   marker=["o", "D"][i], label=name, zorder=4)
    bx.set(ylim=(-.5, 4.95), xlim=(900, 1180), yticks=[4, 3, 2, 1, 0],
           yticklabels=["Центр", "Влево", "Вправо", "К камере", "От камеры"])
    bx.set_xlabel("Время второго навыка, мс", labelpad=9)
    bx.legend(loc="upper right", bbox_to_anchor=(1.02, 1.045), fontsize=8, frameon=False)
    fig.text(.036, .052, "Слева сравниваются лучшие варианты постфактум. Справа показан пример с ограниченным приводом и сокращённым временем.",
             color=gray, fontsize=9.5)
    fig.savefig(folder / "design.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
