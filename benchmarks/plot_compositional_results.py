"""Render the README charts from the published compositional reports."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "results" / "compositional.AQH5Cd0i"
OUTPUT = ROOT / "docs" / "figures"
CONDITION = "novel_held"
ROBOTS = {"cdpr": "CDPR", "panda": "Franka Panda", "ur5e": "UR5e"}
PARTITIONS = ("primary", "repeat")
ROW_POSITIONS = (7, 6, 5, 3, 2, 1)
MODELS = ("baseline_rgb", "composed_rgb")
NAMES = ("Декодер v3", "Композиционный планировщик")
COLORS = ("#586982", "#087c70")
INK = "#17283e"
MUTED = "#526379"
GRID = "#dfe7ed"


def reports():
    return [
        json.loads((REPORTS / partition / robot / "report.json").read_text(encoding="utf-8"))
        for partition in PARTITIONS
        for robot in ROBOTS
    ]


def format_number(value, places=2):
    return f"{value:.{places}f}".replace(".", ",").replace("-", "−")


def style_axes(ax, show_labels=True):
    ax.set_ylim(0.35, 8.2)
    ax.set_yticks(ROW_POSITIONS, list(ROBOTS.values()) * len(PARTITIONS))
    ax.tick_params(axis="y", length=0, pad=9, labelleft=show_labels, colors=INK)
    ax.tick_params(axis="x", length=0, pad=7, colors=MUTED, labelsize=10)
    ax.grid(axis="x", color=GRID)
    ax.axhline(4, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_labels:
        for y, label in zip((7.78, 3.76), ("Основное разбиение", "Повторное разбиение")):
            ax.text(-0.03, y, label, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", color=MUTED, fontsize=9, fontweight="bold")


def combined_score(report, model):
    return next(
        row["mean"] for row in report["rankers"]["scores"]
        if row["condition"] == CONDITION and row["ranker"] == "next"
        and row["program_source"] == model and row["metric"] == "matches_intended_program_and_deadline"
    )


def plot_planner(data):
    accuracy = [[report["metrics"][model][CONDITION]["exact"]["mean"] for model in MODELS]
                for report in data]
    completed = [[combined_score(report, model) for model in MODELS] for report in data]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.5))
    fig.subplots_adjust(left=0.182, right=0.967, bottom=0.125, top=0.69, wspace=0.15)
    fig.text(0.035, 0.93, "От команды до исполнения", fontsize=23, fontweight="bold", color=INK)
    fig.text(0.036, 0.866, "Новые формулировки отложенных пар навыков", fontsize=12, color=MUTED)
    handles = [Line2D([], [], color=color, marker=marker, markersize=8, linestyle="None", label=label)
               for color, marker, label in zip(COLORS, ("o", "D"), NAMES)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.025, 0.824),
               ncol=2, frameon=False, fontsize=10, labelcolor=INK)

    panels = (
        (axes[0], "Точная программа", accuracy),
        (axes[1], "Точная программа и исполнение в срок", completed),
    )
    for index, (ax, title, values) in enumerate(panels):
        style_axes(ax, show_labels=index == 0)
        ax.set_title(title, loc="left", pad=7, color=INK, fontsize=13, fontweight="bold")
        ax.set_xlim(-1.4, 40.5)
        ax.set_xticks(range(0, 41, 10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
        for y, fractions in zip(ROW_POSITIONS, values):
            rates = [fraction * 100 for fraction in fractions]
            ax.hlines(y, *rates, color="#b6c8cb", linewidth=2)
            for rate, color, marker, offset in zip(rates, COLORS, ("o", "D"), (-10, 10)):
                ax.scatter(rate, y, color=color, marker=marker, s=37, zorder=3)
                ax.annotate(format_number(rate), (rate, y), xytext=(4, offset),
                            textcoords="offset points", va="center", color=color, fontsize=9)
    fig.text(0.035, 0.035, "Для исполнения оба планировщика используют Next. Доли рассчитаны от всех команд.",
             fontsize=9.5, color=MUTED)
    fig.savefig(OUTPUT / "planner-results.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_handoff(data):
    differences = [report["rankers"]["oracle_program_next_minus_base"][CONDITION] for report in data]
    fig, ax = plt.subplots(figsize=(11.6, 5.4))
    fig.subplots_adjust(left=0.20, right=0.737, bottom=0.22, top=0.765)
    fig.text(0.035, 0.93, "Что даёт признак движения к следующей цели", fontsize=21, fontweight="bold", color=INK)
    fig.text(0.036, 0.866, "Разница Next и Base при правильной программе", fontsize=12, color=MUTED)
    style_axes(ax)
    ax.set_xlim(-0.26, 0.68)
    ax.set_xticks((-0.2, 0, 0.2, 0.4, 0.6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_number(value, 1)))
    ax.axvline(0, color="#8193a6", linewidth=1.15, zorder=1)
    ax.set_xlabel("Изменение доли исполнения в срок, п.п.", color=MUTED, labelpad=10)
    ax.text(1.08, 7.78, "Разница [95% ДИ]", transform=ax.get_yaxis_transform(),
            va="center", color=MUTED, fontsize=9, fontweight="bold")
    for y, result in zip(ROW_POSITIONS, differences):
        mean = result["mean"] * 100
        low, high = [bound * 100 for bound in result["ci95"]]
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], color=COLORS[1],
                    marker="D", markersize=5, capsize=3, linewidth=1.5, zorder=3)
        label = f"{format_number(mean)}   [{format_number(low)} … {format_number(high)}]"
        ax.text(1.08, y, label, transform=ax.get_yaxis_transform(), va="center", color=INK, fontsize=10)
    fig.text(0.035, 0.065, "Практический ориентир протокола — 5 п.п. Он находится за пределами шкалы.",
             fontsize=10, color=MUTED)
    fig.savefig(OUTPUT / "handoff-results.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = reports()
    plot_planner(data)
    plot_handoff(data)
