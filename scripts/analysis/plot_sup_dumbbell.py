#!/usr/bin/env python3
"""
Dumbbell plot for support-frequency exploratory analysis (aggregated, no prompt split).

Reads:
  analysis_out_exploratory/table_sup_accuracy_by_card_bin.csv

Builds:
  analysis_out_exploratory/figure_sup_dumbbell_overall.png
  analysis_out_exploratory/figure_sup_dumbbell_overall.pdf
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PKG_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "table_sup_accuracy_by_card_bin.csv"
OUT_PNG = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "figure_sup_dumbbell_overall.png"
OUT_PDF = PKG_ROOT / "outputs" / "analysis_out_exploratory" / "figure_sup_dumbbell_overall.pdf"

CARD_ORDER = ["single", "few", "many"]
COLOR_LOW = "#1f77b4"
COLOR_HIGH = "#d62728"
COLOR_LINE = "#7f7f7f"


def main() -> None:
    df = pd.read_csv(IN_CSV)
    df = df[df["sup_bin"].isin(["S1(low)", "S4(high)"])].copy()

    rows = []
    for card in CARD_ORDER:
        sub = df[df["card_class"] == card]
        low = sub[sub["sup_bin"] == "S1(low)"]
        high = sub[sub["sup_bin"] == "S4(high)"]
        if low.empty or high.empty:
            continue
        lr = low.iloc[0]
        hr = high.iloc[0]
        rows.append(
            {
                "card_class": card,
                "acc_low": float(lr["accuracy_pct"]),
                "acc_high": float(hr["accuracy_pct"]),
                "delta": float(hr["accuracy_pct"] - lr["accuracy_pct"]),
                "n_low": int(lr["n_questions"]),
                "n_high": int(hr["n_questions"]),
            }
        )
    plot_df = pd.DataFrame(rows)
    plot_df["y"] = range(len(plot_df))

    fig, ax = plt.subplots(figsize=(8.0, 3.9), dpi=220)

    xmin = min(plot_df["acc_low"].min(), plot_df["acc_high"].min())
    xmax = max(plot_df["acc_low"].max(), plot_df["acc_high"].max())
    pad = 1.2
    x_left = max(0, xmin - pad)
    x_right = xmax + 3.6
    delta_x = xmax + 1.0
    ax.set_xlim(x_left, x_right)

    for _, r in plot_df.iterrows():
        y = r["y"]
        ax.plot([r["acc_low"], r["acc_high"]], [y, y], color=COLOR_LINE, linewidth=2.0, alpha=0.9)
        ax.scatter(r["acc_low"], y, color=COLOR_LOW, s=45, zorder=3, label="S1(low)" if y == 0 else None)
        ax.scatter(r["acc_high"], y, color=COLOR_HIGH, s=45, zorder=3, label="S4(high)" if y == 0 else None)

        label_y_offset = -0.20 if y == plot_df["y"].max() else 0.20
        ax.text(r["acc_low"] - 0.16, y + label_y_offset, f"{r['acc_low']:.2f}%", ha="right", va="center", fontsize=8)
        ax.text(r["acc_high"] + 0.16, y + label_y_offset, f"{r['acc_high']:.2f}%", ha="left", va="center", fontsize=8)

        ax.text(
            delta_x,
            y,
            f"Δ={r['delta']:+.2f} pp",
            ha="left",
            va="center",
            fontsize=8,
            color="#444444",
        )

    ax.set_yticks(plot_df["y"].tolist())
    ax.set_yticklabels(plot_df["card_class"].tolist())
    ax.invert_yaxis()  # show single at top
    ax.set_xlabel("Accuracy (%)")
    ax.grid(axis="x", alpha=0.25)

    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle("Low-vs-High Support Accuracy Contrast by Cardinality", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, frameon=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.18, top=0.84)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"[ok] wrote {OUT_PNG}")
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
