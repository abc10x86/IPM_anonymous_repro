#!/usr/bin/env python3
"""
Compact one-figure visualization for knee analysis.

Design choices for paper-space efficiency:
- single plot only
- color encodes card_class (single/few/many)
- line style encodes pattern_family x direction
- points are weighted means over models and prompt modes
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PKG_ROOT = Path(__file__).resolve().parents[2]
IN_DIR = PKG_ROOT / "outputs" / "analysis_out_knee"
OUT_PNG = IN_DIR / "figure_knee_compact_overlay.png"
OUT_PDF = IN_DIR / "figure_knee_compact_overlay.pdf"


def weighted_avg(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return np.nan
    return float(np.average(values[ok], weights=weights[ok]))


def main():
    curves = pd.read_csv(IN_DIR / "binned_curves.csv")
    knees = pd.read_csv(IN_DIR / "knee_results.csv")

    # Keep only families where knee fitting actually ran.
    eligible_families = sorted(knees["pattern_family"].dropna().unique().tolist())
    curves = curves[curves["pattern_family"].isin(eligible_families)].copy()

    # Remove empty artifacts from categorical groupby output.
    curves["n_questions"] = pd.to_numeric(curves["n_questions"], errors="coerce")
    curves["acc_pct"] = pd.to_numeric(curves["acc_pct"], errors="coerce")
    curves["freq_bin_center"] = pd.to_numeric(curves["freq_bin_center"], errors="coerce")
    curves = curves.dropna(subset=["acc_pct", "n_questions", "freq_bin_center"])
    curves = curves[curves["n_questions"] > 0].copy()

    # Aggregate across models and prompt modes for one compact line per family x direction x card.
    grp_cols = ["pattern_family", "direction", "card_class", "freq_bin_center"]
    agg = (
        curves.groupby(grp_cols, as_index=False)
        .apply(
            lambda d: pd.Series(
                {
                    "acc_pct_w": weighted_avg(d["acc_pct"], d["n_questions"]),
                    "n_questions": float(d["n_questions"].sum()),
                }
            )
        )
        .reset_index(drop=True)
    )
    agg = agg.dropna(subset=["acc_pct_w"])

    card_colors = {
        "single": "#1f77b4",
        "few": "#ff7f0e",
        "many": "#2ca02c",
    }

    style_map = {
        ("Televisionshow_Person", "SOs"): "-",
        ("Televisionshow_Person", "SsO"): "--",
        ("VideoGame_Company", "SOs"): "-.",
        ("VideoGame_Company", "SsO"): ":",
    }

    fig, ax = plt.subplots(figsize=(11.5, 6.0), dpi=200)

    for (fam, direction, card), g in agg.groupby(["pattern_family", "direction", "card_class"], sort=False):
        if len(g) < 2:
            continue
        g = g.sort_values("freq_bin_center")

        color = card_colors.get(card, "#666666")
        ls = style_map.get((fam, direction), "-")
        label = f"{fam} | {direction} | {card}"
        ax.plot(
            g["freq_bin_center"],
            g["acc_pct_w"],
            color=color,
            linestyle=ls,
            linewidth=2.1,
            alpha=0.95,
            label=label,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Support frequency (log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Frequency-Accuracy Curves (Compact Overlay)")
    ax.grid(True, which="both", axis="both", alpha=0.22)
    ax.set_ylim(bottom=0)

    # Legend 1: card colors
    card_handles = [
        Line2D([0], [0], color=card_colors["single"], lw=3, label="card: single"),
        Line2D([0], [0], color=card_colors["few"], lw=3, label="card: few"),
        Line2D([0], [0], color=card_colors["many"], lw=3, label="card: many"),
    ]

    # Legend 2: family x direction line styles
    style_handles = [
        Line2D([0], [0], color="black", lw=2.5, linestyle="-", label="Televisionshow_Person | SOs"),
        Line2D([0], [0], color="black", lw=2.5, linestyle="--", label="Televisionshow_Person | SsO"),
        Line2D([0], [0], color="black", lw=2.5, linestyle="-.", label="VideoGame_Company | SOs"),
        Line2D([0], [0], color="black", lw=2.5, linestyle=":", label="VideoGame_Company | SsO"),
    ]

    leg1 = ax.legend(handles=card_handles, loc="upper left", frameon=True, title="Color mapping")
    ax.add_artist(leg1)
    ax.legend(handles=style_handles, loc="upper right", frameon=True, title="Line-style mapping")

    fig.tight_layout()
    fig.savefig(OUT_PNG, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print("Wrote:", OUT_PNG)
    print("Wrote:", OUT_PDF)


if __name__ == "__main__":
    main()
