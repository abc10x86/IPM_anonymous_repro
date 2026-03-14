#!/usr/bin/env python3
"""
Dumbbell plot for low-vs-high support contrast, split by prompt mode and direction.

Reads:
  analysis_out_decomposition/cells.csv

Builds:
  analysis_out_exploratory/figure_sup_dumbbell_by_prompt_direction.png
  analysis_out_exploratory/figure_sup_dumbbell_by_prompt_direction.pdf
  analysis_out_exploratory/table_sup_accuracy_by_prompt_direction_bin.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PKG_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PKG_ROOT / "outputs" / "analysis_out_decomposition" / "cells.csv"
OUT_PNG = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "figure_sup_dumbbell_by_prompt_direction.png"
OUT_PDF = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "figure_sup_dumbbell_by_prompt_direction.pdf"
OUT_TABLE = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "table_sup_accuracy_by_prompt_direction_bin.csv"

SUP_BINS = [-np.inf, 291, 1240, 6955, np.inf]
SUP_LABELS = ["S1(low)", "S2", "S3", "S4(high)"]
DIRECTION_ORDER = ["SOs", "SsO"]
PROMPT_ORDER = ["few", "zero"]
PROMPT_LABEL = {"few": "Prompt: few-shot", "zero": "Prompt: zero-shot"}

COLOR_LOW = "#1f77b4"
COLOR_HIGH = "#d62728"
COLOR_LINE = "#7f7f7f"


def build_plot_df() -> pd.DataFrame:
    df = pd.read_csv(IN_CSV)
    need = ["sup", "n", "acc", "prompt_mode", "direction"]
    df = df.dropna(subset=need).copy()
    df["sup"] = pd.to_numeric(df["sup"], errors="coerce")
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df = df.dropna(subset=["sup", "n", "acc"])
    df = df[(df["sup"] > 0) & (df["n"] > 0)]

    df["sup_bin"] = pd.cut(
        df["sup"],
        bins=SUP_BINS,
        labels=SUP_LABELS,
        include_lowest=True,
        right=True,
    )
    df["correct"] = df["n"] * df["acc"]

    agg = (
        df.groupby(["prompt_mode", "direction", "sup_bin"], as_index=False)
        .agg(n_questions=("n", "sum"), correct=("correct", "sum"))
    )
    agg["accuracy_pct"] = 100.0 * agg["correct"] / agg["n_questions"]
    agg.to_csv(OUT_TABLE, index=False)

    agg = agg[agg["sup_bin"].isin(["S1(low)", "S4(high)"])].copy()

    rows = []
    for prompt in PROMPT_ORDER:
        for direction in DIRECTION_ORDER:
            sub = agg[(agg["prompt_mode"] == prompt) & (agg["direction"] == direction)]
            low = sub[sub["sup_bin"] == "S1(low)"]
            high = sub[sub["sup_bin"] == "S4(high)"]
            if low.empty or high.empty:
                continue
            lr = low.iloc[0]
            hr = high.iloc[0]
            rows.append(
                {
                    "prompt_mode": prompt,
                    "direction": direction,
                    "acc_low": float(lr["accuracy_pct"]),
                    "acc_high": float(hr["accuracy_pct"]),
                    "delta": float(hr["accuracy_pct"] - lr["accuracy_pct"]),
                    "n_s1": int(lr["n_questions"]),
                    "n_s4": int(hr["n_questions"]),
                }
            )

    plot_df = pd.DataFrame(rows)
    plot_df["y"] = plot_df["direction"].map({d: i for i, d in enumerate(DIRECTION_ORDER)})
    return plot_df


def draw_panel(ax: plt.Axes, panel_df: pd.DataFrame, title: str, x_left: float, x_right: float) -> None:
    for _, r in panel_df.iterrows():
        y = int(r["y"])
        gap = float(r["acc_high"] - r["acc_low"])

        ax.plot([r["acc_low"], r["acc_high"]], [y, y], color=COLOR_LINE, linewidth=2.0, alpha=0.9)
        ax.scatter(r["acc_low"], y, color=COLOR_LOW, s=45, zorder=3, label="S1(low)" if y == 0 else None)
        ax.scatter(r["acc_high"], y, color=COLOR_HIGH, s=45, zorder=3, label="S4(high)" if y == 0 else None)

        # Percentages always below the segment.
        value_y = y + 0.20
        if abs(gap) < 1.0:
            ax.text(
                (r["acc_low"] + r["acc_high"]) / 2,
                value_y,
                f"{r['acc_low']:.2f}% -> {r['acc_high']:.2f}%",
                ha="center",
                va="center",
                fontsize=8,
            )
        else:
            ax.text(r["acc_low"] - 0.14, value_y, f"{r['acc_low']:.2f}%", ha="right", va="center", fontsize=8)
            ax.text(r["acc_high"] + 0.14, value_y, f"{r['acc_high']:.2f}%", ha="left", va="center", fontsize=8)

        # Delta always above the segment.
        ax.text(
            (r["acc_low"] + r["acc_high"]) / 2,
            y - 0.20,
            f"Δ={r['delta']:+.2f} pp",
            ha="center",
            va="center",
            fontsize=8,
            color="#444444",
        )

    ax.set_xlim(x_left, x_right)
    ax.set_yticks(range(len(DIRECTION_ORDER)))
    ax.set_yticklabels(DIRECTION_ORDER)
    ax.set_ylim(len(DIRECTION_ORDER) - 0.45, -0.25)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Accuracy (%)")


def main() -> None:
    plot_df = build_plot_df()
    if plot_df.empty:
        raise RuntimeError("No S1/S4 rows available for prompt x direction plot.")

    xmin = min(plot_df["acc_low"].min(), plot_df["acc_high"].min())
    xmax = max(plot_df["acc_low"].max(), plot_df["acc_high"].max())
    x_left = max(0.0, xmin - 0.8)
    x_right = xmax + max(2.2, 0.10 * xmax)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), dpi=220, sharey=True)
    for i, prompt in enumerate(PROMPT_ORDER):
        panel_df = plot_df[plot_df["prompt_mode"] == prompt].copy()
        draw_panel(
            axes[i],
            panel_df,
            PROMPT_LABEL.get(prompt, f"Prompt: {prompt}"),
            x_left=x_left,
            x_right=x_right,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Low-vs-High Support Accuracy Contrast by Prompt Mode and Direction", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=2, frameon=True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.18, top=0.76, wspace=0.18)

    fig.savefig(OUT_PNG, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"[ok] wrote {OUT_PNG}")
    print(f"[ok] wrote {OUT_PDF}")
    print(f"[ok] wrote {OUT_TABLE}")


if __name__ == "__main__":
    main()
