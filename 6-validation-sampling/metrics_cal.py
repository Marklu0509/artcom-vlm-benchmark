"""
Inter-Rater Reliability Analysis
=================================
- Weighted Kappa (quadratic) for each dimension: Factuality, Logicality, Completeness, Grounding
- ICC + Pearson / Spearman correlation for Total Score
 
File 1 = Rater 1's dimension scores
File 2 = Rater 2's dimension scores
"""
 
import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score
from scipy import stats
import pingouin as pg
import warnings
warnings.filterwarnings("ignore")
 
# ── 1. Load data ──────────────────────────────────────────────────────────────
df1 = pd.read_csv("CS65_Human_Validation_Checklist_-_工作表1.csv")
df2 = pd.read_csv("CS65_Human_Validation_Checklist_2_-_工作表1.csv")
 
assert (df1["image_id"].values == df2["image_id"].values).all(), \
    "image_id mismatch between the two files!"
 
DIMS = ["Factuality", "Logicality", "Completeness", "Grounding"]
 
# ── 2. Weighted Kappa per dimension ──────────────────────────────────────────
print("=" * 60)
print("  Weighted Kappa (quadratic weights) per Dimension")
print("=" * 60)
 
def kappa_level(k):
    if k < 0:      return "Poor"
    elif k < 0.20: return "Slight"
    elif k < 0.40: return "Fair"
    elif k < 0.60: return "Moderate"
    elif k < 0.80: return "Substantial"
    else:          return "Almost Perfect"
 
kappa_results = {}
for dim in DIMS:
    r1 = df1[dim].values.astype(float)
    r2 = df2[dim].values.astype(float)
    mask = ~(np.isnan(r1) | np.isnan(r2))
    r1_clean = r1[mask].astype(int)
    r2_clean = r2[mask].astype(int)
 
    kappa = cohen_kappa_score(r1_clean, r2_clean, weights="quadratic")
    kappa_results[dim] = kappa
    pct_agree = (r1_clean == r2_clean).mean() * 100
    print(f"  {dim:<15}  κ_w = {kappa:.4f}  [{kappa_level(kappa):<16}]  Exact agree: {pct_agree:.1f}%")
 
# ── 3. Total Score: ICC + Correlation ────────────────────────────────────────
print()
print("=" * 60)
print("  Total Score  (sum of 4 dimensions, range 4–16)")
print("=" * 60)
 
total_r1 = df1[DIMS].sum(axis=1)
total_r2 = df2[DIMS].sum(axis=1)
 
# --- ICC (pingouin) -----------------------------------------------------------
icc_long = (
    pd.DataFrame({"subject": range(len(total_r1)),
                  "rater1": total_r1,
                  "rater2": total_r2})
    .melt(id_vars="subject", var_name="rater", value_name="score")
)
icc_res = pg.intraclass_corr(
    data=icc_long, targets="subject", raters="rater", ratings="score"
)
icc_res = icc_res.set_index("Type")
 
# ICC(A,1): Two-way random, absolute agreement, single measures
# ICC(C,1): Two-way mixed, consistency, single measures
for icc_type, label in [("ICC(A,1)", "Two-way random, absolute agreement"),
                         ("ICC(C,1)", "Two-way mixed, consistency")]:
    row = icc_res.loc[icc_type]
    print(f"\n  {icc_type} — {label}")
    print(f"    ICC  = {row['ICC']:.4f}")
    print(f"    95% CI = {row['CI95']}")
    print(f"    F({row['df1']:.0f}, {row['df2']:.0f}) = {row['F']:.3f},  p = {row['pval']:.4e}")
 
# --- Pearson & Spearman -------------------------------------------------------
r_p, p_p = stats.pearsonr(total_r1, total_r2)
r_s, p_s = stats.spearmanr(total_r1, total_r2)
print(f"\n  Pearson r   = {r_p:.4f}  (p = {p_p:.4e})")
print(f"  Spearman ρ  = {r_s:.4f}  (p = {p_s:.4e})")
 
# ── 4. Summary table ──────────────────────────────────────────────────────────
print()
print("=" * 60)
print("  Summary Table")
print("=" * 60)
summary = pd.DataFrame({
    "Metric": (
        [f"Weighted κ – {d}" for d in DIMS] +
        ["ICC(A,1) – Total", "ICC(C,1) – Total",
         "Pearson r – Total", "Spearman ρ – Total"]
    ),
    "Value": (
        [round(kappa_results[d], 4) for d in DIMS] +
        [round(icc_res.loc["ICC(A,1)", "ICC"], 4),
         round(icc_res.loc["ICC(C,1)", "ICC"], 4),
         round(r_p, 4), round(r_s, 4)]
    ),
    "95% CI": (
        ["—"] * 4 +
        [str(icc_res.loc["ICC(A,1)", "CI95"]),
         str(icc_res.loc["ICC(C,1)", "CI95"]),
         "—", "—"]
    ),
    "p-value": (
        ["—"] * 4 +
        [f"{icc_res.loc['ICC(A,1)', 'pval']:.4e}",
         f"{icc_res.loc['ICC(C,1)', 'pval']:.4e}",
         f"{p_p:.4e}", f"{p_s:.4e}"]
    ),
})
print(summary.to_string(index=False))
 
# ── 5. Save ───────────────────────────────────────────────────────────────────
out_path = "irr_results.csv"
summary.to_csv(out_path, index=False)
print(f"\n  ✓ Saved → {out_path}")
 
