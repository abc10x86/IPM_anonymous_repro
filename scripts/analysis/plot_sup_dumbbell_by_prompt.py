#!/usr/bin/env python3
"""
Dumbbell plot for support-frequency exploratory analysis split by prompt mode.

Reads:
  analysis_out_exploratory/table_sup_accuracy_by_prompt_quartile_card_bin.csv

Builds:
  analysis_out_exploratory/figure_sup_dumbbell_by_prompt.png
  analysis_out_exploratory/figure_sup_dumbbell_by_prompt.pdf
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PKG_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "table_sup_accuracy_by_prompt_quartile_card_bin.csv"
OUT_PNG = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "figure_sup_dumbbell_by_prompt.png"
OUT_PDF = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "figure_sup_dumbbell_by_prompt.pdf"

CARD_ORDER = ["single", "few", "many"]
PROMPT_ORDER = ["few", "zero"]
PROMPT_LABEL = {"few": "Prompt: few-shot", "zero": "Prompt: zero-shot"}

COLOR_LOW = "#1f77b4"
COLOR_HIGH = "#d62728"
COLOR_LINE = "#7f7f7f"


def build_plot_df() -> pd.DataFrame:
    df = pd.read_csv(IN_CSV)
    df = df[df["sup_bin"].isin(["S1(low)", "S4(high)"])].copy()

    # Recompute weighted accuracies after pooling quartiles.
    df["correct"] = (df["accuracy_pct"] / 100.0) * df["n_questions"]
    agg = (
        df.groupby(["prompt_mode", "card_class", "sup_bin"], as_index=False)
        .agg(n_questions=("n_questions", "sum"), correct=("correct", "sum"))
    )
    agg["accuracy_pct"] = 100.0 * agg["correct"] / agg["n_questions"]

    rows = []
    for prompt in PROMPT_ORDER:
        for card in CARD_ORDER:
            sub = agg[(agg["prompt_mode"] == prompt) & (agg["card_class"] == card)]
            low = sub[sub["sup_bin"] == "S1(low)"]
            high = sub[sub["sup_bin"] == "S4(high)"]
            if low.empty or high.empty:
                continue
            lr = low.iloc[0]
            hr = high.iloc[0]
            rows.append(
                {
                    "prompt_mode": prompt,
                    "card_class": card,
                    "acc_low": float(lr["accuracy_pct"]),
                    "acc_high": float(hr["accuracy_pct"]),
                    "delta": float(hr["accuracy_pct"] - lr["accuracy_pct"]),
                }
            )

    plot_df = pd.DataFrame(rows)
    plot_df["y"] = plot_df["card_class"].map({c: i for i, c in enumerate(CARD_ORDER)})
    return plot_df


def draw_panel(ax: plt.Axes, panel_df: pd.DataFrame, title: str, x_left: float, x_right: float) -> None:
    max_y = max(panel_df["y"])
    for _, r in panel_df.iterrows():
        y = int(r["y"])
        gap = float(r["acc_high"] - r["acc_low"])

        ax.plot([r["acc_low"], r["acc_high"]], [y, y], color=COLOR_LINE, linewidth=2.0, alpha=0.9)
        ax.scatter(r["acc_low"], y, color=COLOR_LOW, s=45, zorder=3, label="S1(low)" if y == 0 else None)
        ax.scatter(r["acc_high"], y, color=COLOR_HIGH, s=45, zorder=3, label="S4(high)" if y == 0 else None)

        # Unified placement: percentages below the segment for every row.
        base_offset = 0.22
        if abs(gap) < 1.0:
            ax.text(
                (r["acc_low"] + r["acc_high"]) / 2,
                y + base_offset,
                f"{r['acc_low']:.2f}% -> {r['acc_high']:.2f}%",
                ha="center",
                va="center",
                fontsize=8,
            )
        else:
            ax.text(r["acc_low"] - 0.14, y + base_offset, f"{r['acc_low']:.2f}%", ha="right", va="center", fontsize=8)
            ax.text(r["acc_high"] + 0.14, y + base_offset, f"{r['acc_high']:.2f}%", ha="left", va="center", fontsize=8)

        # Place delta near the segment (not in a far-right fixed column).
        # Unified placement: delta above the segment for every row.
        delta_y = y - 0.24
        ax.text(
            (r["acc_low"] + r["acc_high"]) / 2,
            delta_y,
            f"Δ={r['delta']:+.2f} pp",
            ha="center",
            va="center",
            fontsize=8,
            color="#444444",
        )

    ax.set_xlim(x_left, x_right)
    ax.set_yticks(range(len(CARD_ORDER)))
    ax.set_yticklabels(CARD_ORDER)
    # Extra vertical padding to keep delta labels for the bottom row fully visible.
    ax.set_ylim(len(CARD_ORDER) - 0.65, -0.35)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Accuracy (%)")


def main() -> None:
    plot_df = build_plot_df()
    xmin = min(plot_df["acc_low"].min(), plot_df["acc_high"].min())
    xmax = max(plot_df["acc_low"].max(), plot_df["acc_high"].max())

    x_left = max(0.0, xmin - 0.9)
    x_right = xmax + max(2.5, 0.12 * xmax)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=220, sharey=True)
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
    fig.suptitle("Low-vs-High Support Accuracy Contrast by Prompt Mode and Cardinality", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.17, top=0.78, wspace=0.17)

    fig.savefig(OUT_PNG, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"[ok] wrote {OUT_PNG}")
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
