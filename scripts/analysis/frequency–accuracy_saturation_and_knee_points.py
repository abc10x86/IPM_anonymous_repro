import argparse
import re
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import statsmodels.api as sm
except Exception:  # optional dependency; fallback WLS is provided below
    sm = None

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation_label_utils import classify_outcomes as classify_outcomes_with_mode

# =========================================================
# CONFIG — EDIT THIS
# =========================================================
ROOT_DIR = REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET"
OUT_DIR = REPO_ROOT / "outputs" / "analysis_out_knee"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# If True: drop rows where model answered "unsure" (accuracy conditional on answering)
# If False: "unsure" counts as incorrect (overall accuracy)
EXCLUDE_UNSURE = False

# Minimum number of points needed to fit a knee model in a group
MIN_POINTS = 8

# Candidate knee points: ignore extremes to avoid degenerate fits
DROP_EXTREME_KNOTS = 1  # ignore 1 smallest and 1 largest x values as candidate knots

# Plateau threshold: if post-knee slope (pp per 10x freq) is <= this, consider it saturated
PLATEAU_SLOPE_THRESHOLD = 0.5  # percentage-points per log10 unit

# For plotting: bin log10(freq) into these step sizes
LOG_BIN_WIDTH = 0.25
LABEL_MODE = "primary"

# =========================================================
# HELPERS
# =========================================================
def lower_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()

def detect_direction_from_folder(folder_name: str) -> str:
    fn = folder_name.lower()
    if fn.endswith("_sos") or "sos" in fn:
        return "SOs"
    if fn.endswith("_sso") or "sso" in fn:
        return "SsO"
    return "UNK"

def pattern_family_from_folder(folder_name: str) -> str:
    # e.g., Book_Writer_SOs -> Book_Writer
    m = re.match(r"(.+?)_(SOs|SsO)$", folder_name, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return re.sub(r"_(SOs|SsO)$", "", folder_name, flags=re.IGNORECASE)

def looks_like_model_results(df: pd.DataFrame) -> bool:
    if "model_answer" not in df.columns:
        return False
    if not any(c.startswith("verdict_") for c in df.columns):
        return False
    needed = {"predicate", "sup", "card_class", "pr_quartile", "model_name", "prompt_mode", "question"}
    return len(needed.intersection(df.columns)) >= 6

def compute_correct_unsure(df: pd.DataFrame, label_mode: str):
    classified = classify_outcomes_with_mode(df, label_mode=label_mode)
    return classified["is_correct"].astype(int), classified["is_unsure"].astype(int)

# =========================================================
# LOADING
# =========================================================
def load_all_results(root_dir: Path) -> pd.DataFrame:
    frames = []
    folders = [p for p in root_dir.iterdir() if p.is_dir()]
    if not folders:
        raise RuntimeError(f"No subfolders found in ROOT_DIR={root_dir}")

    for folder in sorted(folders):
        direction = detect_direction_from_folder(folder.name)
        fam = pattern_family_from_folder(folder.name)

        for csv_path in sorted(folder.glob("*.csv")):
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue

            if not looks_like_model_results(df):
                continue

            df = df.copy()
            df["direction"] = direction
            df["pattern_family"] = fam
            df["source_file"] = csv_path.name

            # Ensure expected columns exist
            for col in ["pattern_id", "predicate", "sup", "card_class", "pr_quartile",
                        "model_family", "model_size", "model_name", "prompt_mode", "question"]:
                if col not in df.columns:
                    df[col] = np.nan

            df["sup"] = pd.to_numeric(df["sup"], errors="coerce")
            frames.append(df)

    if not frames:
        raise RuntimeError(f"No model-result CSVs found under {root_dir}.")
    return pd.concat(frames, ignore_index=True)

# =========================================================
# BUILD FREQUENCY POINTS
# =========================================================
def build_frequency_points(raw: pd.DataFrame, label_mode: str) -> pd.DataFrame:
    df = raw.dropna(subset=[
        "predicate", "sup", "card_class",
        "model_name", "prompt_mode", "direction", "pattern_family", "question"
    ]).copy()

    correct, unsure = compute_correct_unsure(df, label_mode=label_mode)
    df["correct"] = correct
    df["unsure"] = unsure

    if EXCLUDE_UNSURE:
        df = df[df["unsure"] == 0].copy()

    # One point per predicate within family, per model/prompt/direction/card_class
    # (Averages over PR quartiles implicitly, weighted by number of questions)
    group_cols = [
        "model_name", "model_family", "model_size", "prompt_mode",
        "pattern_family", "direction",
        "predicate", "sup", "card_class"
    ]

    pts = (df.groupby(group_cols, dropna=False)
             .agg(n=("question", "size"),
                  acc=("correct", "mean"))
             .reset_index())

    pts["accuracy_pct"] = 100.0 * pts["acc"]
    pts["log10_sup"] = np.log10(pts["sup"].astype(float))

    # enforce standard ordering
    pts["card_class"] = pd.Categorical(pts["card_class"], categories=["single", "few", "many"], ordered=True)
    pts["direction"] = pd.Categorical(pts["direction"], categories=["SOs", "SsO"], ordered=True)

    pts = pts.replace([np.inf, -np.inf], np.nan).dropna(subset=["log10_sup", "accuracy_pct", "n"])
    return pts

# =========================================================
# PIECEWISE KNEE FIT
# Model: y = b0 + b1*x + b2*max(0, x-k)
# slope_pre = b1
# slope_post = b1 + b2
# Choose k by minimum BIC among candidates
# =========================================================
def _wls_fit_numpy(y, X, w):
    """Minimal WLS fit for environments without statsmodels."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)

    sw = np.sqrt(np.clip(w, 1e-12, None))
    Xw = X * sw[:, None]
    yw = y * sw
    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)

    yhat = X @ beta
    resid = y - yhat
    rss = float(np.sum(w * resid * resid))
    n, p = X.shape
    ybar = float(np.average(y, weights=w))
    tss = float(np.sum(w * (y - ybar) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else np.nan

    xtwx = X.T @ (w[:, None] * X)
    xtwx_inv = np.linalg.pinv(xtwx)
    dof = max(n - p, 1)
    sigma2 = rss / dof
    cov = sigma2 * xtwx_inv
    bse = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    bic = n * math.log(max(rss / max(n, 1), 1e-12)) + p * math.log(max(n, 1))
    return beta, bse, cov, bic, r2

def fit_piecewise_knee(x, y, w, candidate_knots):
    best = None
    best_bic = np.inf

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    for k in candidate_knots:
        hinge = np.maximum(0.0, x - k)
        X = np.column_stack([np.ones_like(x), x, hinge])
        if sm is None:
            beta, bse, cov, bic, r2 = _wls_fit_numpy(y, X, w)
            fit_obj = {
                "params": beta,
                "bse": bse,
                "cov": cov,
                "bic": bic,
                "r2": r2,
            }
        else:
            model = sm.WLS(y, X, weights=w).fit()
            fit_obj = {
                "params": np.asarray(model.params, dtype=float),
                "bse": np.asarray(model.bse, dtype=float),
                "cov": np.asarray(model.cov_params(), dtype=float),
                "bic": float(model.bic),
                "r2": float(model.rsquared),
            }

        if fit_obj["bic"] < best_bic:
            best_bic = fit_obj["bic"]
            best = (k, fit_obj)

    if best is None:
        return None

    k, fit_obj = best
    b0, b1, b2 = fit_obj["params"]

    # slope pre / post
    slope_pre = float(b1)
    slope_post = float(b1 + b2)

    # SE for slope_post via covariance
    cov = fit_obj["cov"]
    var_post = cov[1, 1] + cov[2, 2] + 2.0 * cov[1, 2]
    se_post = float(math.sqrt(max(var_post, 0.0)))

    # SE for slope_pre is just se of b1
    se_pre = float(fit_obj["bse"][1])

    return {
        "knee_log10": float(k),
        "knee_freq": float(10 ** k),
        "slope_pre": slope_pre,
        "se_pre": se_pre,
        "slope_post": slope_post,
        "se_post": se_post,
        "delta_slope": float(slope_post - slope_pre),
        "bic": float(fit_obj["bic"]),
        "r2": float(fit_obj["r2"]),
        "n_points": int(len(x)),
    }

def knee_analysis(points: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Keep pattern families separated to avoid mixing heterogeneous predicate sets.
    group_cols = ["model_name", "prompt_mode", "direction", "card_class", "pattern_family"]

    for keys, g in points.groupby(group_cols, sort=False):
        g = g.copy()
        if len(g) < MIN_POINTS:
            continue

        # Aggregate to unique x values (some predicates share same sup)
        # Weighted mean accuracy at each log10_sup
        gg = (g.groupby("log10_sup", as_index=False)
                .apply(lambda d: pd.Series({
                    "y": np.average(d["accuracy_pct"], weights=d["n"]),
                    "w": float(d["n"].sum()),
                    "n_predicates": int(d.shape[0]),
                }))
                .reset_index(drop=True))

        if len(gg) < MIN_POINTS:
            continue

        gg = gg.sort_values("log10_sup").reset_index(drop=True)

        xs = gg["log10_sup"].values
        ys = gg["y"].values
        ws = gg["w"].values

        uniq = np.unique(xs)
        if len(uniq) < MIN_POINTS:
            continue

        # Candidate knots = unique x values excluding extremes
        cand = uniq.copy()
        if DROP_EXTREME_KNOTS > 0 and len(cand) > 2 * DROP_EXTREME_KNOTS:
            cand = cand[DROP_EXTREME_KNOTS:-DROP_EXTREME_KNOTS]

        fit = fit_piecewise_knee(xs, ys, ws, candidate_knots=cand)
        if fit is None:
            continue

        # plateau flag
        plateau = (abs(fit["slope_post"]) <= PLATEAU_SLOPE_THRESHOLD)

        rows.append({
            "model_name": keys[0],
            "prompt_mode": keys[1],
            "direction": str(keys[2]),
            "card_class": str(keys[3]),
            "pattern_family": str(keys[4]),
            "n_points": fit["n_points"],
            "x_min": float(xs.min()),
            "x_max": float(xs.max()),
            "knee_log10": fit["knee_log10"],
            "knee_freq": fit["knee_freq"],
            "slope_pre_pp_per_10x": fit["slope_pre"],
            "slope_post_pp_per_10x": fit["slope_post"],
            "delta_slope": fit["delta_slope"],
            "plateau_detected": int(plateau),
            "bic": fit["bic"],
            "r2": fit["r2"],
        })

        # Save the curve points for plotting (per group)
        safe = re.sub(r"[^A-Za-z0-9]+", "_", f"{keys[0]}_{keys[1]}_{keys[2]}_{keys[3]}_{keys[4]}")
        gg_out = gg.copy()
        gg_out["knee_log10"] = fit["knee_log10"]
        gg_out.to_csv(OUT_DIR / f"curve_points_{safe}.csv", index=False)

    return pd.DataFrame(rows)

# =========================================================
# BINNED CURVES (for nicer plots)
# =========================================================
def binned_curves(points: pd.DataFrame) -> pd.DataFrame:
    pts = points.copy()
    pts["log_bin"] = (np.floor(pts["log10_sup"] / LOG_BIN_WIDTH) * LOG_BIN_WIDTH).round(6)

    group_cols = ["model_name", "prompt_mode", "direction", "card_class", "pattern_family", "log_bin"]
    out = (pts.groupby(group_cols, dropna=False)
             .apply(lambda d: pd.Series({
                 "acc_pct": np.average(d["accuracy_pct"], weights=d["n"]),
                 "n_questions": float(d["n"].sum()),
                 "n_predicate_points": int(d.shape[0]),
             }))
             .reset_index())
    out["freq_bin_center"] = 10 ** (out["log_bin"] + LOG_BIN_WIDTH / 2.0)
    return out

# =========================================================
# MAIN
# =========================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-dir", type=Path, default=ROOT_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--label-mode", choices=["legacy", "primary"], default=LABEL_MODE)
    return ap.parse_args()


def main():
    args = parse_args()
    global ROOT_DIR, OUT_DIR, LABEL_MODE
    ROOT_DIR = args.root_dir
    OUT_DIR = args.out_dir
    LABEL_MODE = args.label_mode
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Loading all model-response CSVs...")
    raw = load_all_results(ROOT_DIR)
    print(f"   loaded rows: {len(raw):,}")

    print("2) Building frequency points (predicate-level, stratified by card_class)...")
    pts = build_frequency_points(raw, label_mode=LABEL_MODE)
    pts.to_csv(OUT_DIR / "frequency_points.csv", index=False)
    print(f"   wrote frequency_points.csv with {len(pts):,} rows")

    print("3) Fitting knee models (piecewise saturation)...")
    knees = knee_analysis(pts)
    knees.to_csv(OUT_DIR / "knee_results.csv", index=False)
    print(f"   wrote knee_results.csv with {len(knees):,} rows")

    print("4) Writing binned curves (plot-ready)...")
    curves = binned_curves(pts)
    curves.to_csv(OUT_DIR / "binned_curves.csv", index=False)
    print(f"   wrote binned_curves.csv with {len(curves):,} rows")

    # quick summary table (median knee per stratum)
    if not knees.empty:
        summary = (knees.groupby(["prompt_mode", "direction", "card_class", "pattern_family"], dropna=False)
                        .agg(n_models=("model_name", "nunique"),
                             median_knee_log10=("knee_log10", "median"),
                             median_knee_freq=("knee_freq", "median"),
                             median_slope_pre=("slope_pre_pp_per_10x", "median"),
                             median_slope_post=("slope_post_pp_per_10x", "median"),
                             pct_plateau=("plateau_detected", "mean"))
                        .reset_index())
        summary["pct_plateau"] = 100.0 * summary["pct_plateau"]
        summary.to_csv(OUT_DIR / "knee_summary.csv", index=False)
        print("   wrote knee_summary.csv")

    print("\nDONE. Outputs in:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
