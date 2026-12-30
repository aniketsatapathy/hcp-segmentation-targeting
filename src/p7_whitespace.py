"""
PHASE 7 - ENGAGEMENT x OPPORTUNITY: THE WHITE-SPACE MATRIX
===========================================================
Phase 5 gave every prescriber a target_score (potential x gap). Phase 6 gave
155,249 of them an observed industry-engagement footprint. Crossing the two
produces the deliverable a commercial leader can act on tomorrow:

                      LOW engagement          HIGH engagement
   HIGH opportunity   WHITE SPACE             DEFEND
                      (nobody is calling)     (competitor is already there)
   LOW  opportunity   DEPRIORITISE            OVER-SERVED
                                              (deciles 3-10, so includes Tier B)

Two analytical cautions I state explicitly rather than paper over:

1. ABSENCE OF EVIDENCE. A zero in Open Payments means "no reportable transfer
   of value was made to this NPI by any manufacturer in 2024". It does NOT
   mean no rep ever visited - a call with no meal attached is not reportable.
   So "unengaged" is a lower bound on coverage, and the white-space list is
   a prioritised hypothesis to validate against internal CRM, not a fact.

2. CORRELATION IS NOT CAUSATION, AND HERE IT IS PROBABLY REVERSE-CAUSAL.
   Payments correlate with new-class prescribing. The naive read is "detailing
   drives adoption". The likelier mechanism is that manufacturers target
   physicians who already prescribe, so high prescribing causes payments at
   least as much as the reverse. Nothing in observational data separates the
   two. I therefore report the association and refuse to price it.

The correct causal design - which this dataset cannot support - is a matched
difference-in-differences on newly-engaged physicians against never-engaged
controls with parallel pre-trends, or a field test that randomises call plans.
"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- portable paths -----------------------------------------------------------
# Resolved from THIS file's location, so the script runs from any working
# directory on any OS. Repo layout assumed:
#   src/ (this file)  data/  figures/  reports/
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
DATA.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
# ------------------------------------------------------------------------------




plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(f"{DATA}/prescriber_targeted.csv")
op = pd.read_csv(f"{DATA}/openpayments_npi.csv")
print(f"prescribers : {len(df):,}")
print(f"OP records  : {len(op):,}")

# ---- LEFT join. Every prescriber is kept; no match means no reported payment,
# which is information, not missingness. Filling with 0 is the correct
# semantics here - an inner join would silently delete the entire unengaged
# population, i.e. precisely the group the analysis exists to find.
m = df.merge(op, on="npi", how="left")
opcols = ["op_n_payments", "op_total_usd", "op_promo_n", "op_promo_usd", "op_n_mfrs"]
m[opcols] = m[opcols].fillna(0)
m[["op_top_nature", "op_top_product"]] = m[["op_top_nature", "op_top_product"]].fillna("None")

matched = (m.op_n_payments > 0).sum()
print(f"\nmatched     : {matched:,} ({matched/len(m):.1%} of prescribers)")
print(f"unmatched   : {len(m)-matched:,} - treated as zero engagement")

# ---- engagement banding ------------------------------------------------------
# Thresholds are judgement calls tied to what the money buys, not quantiles:
#   $0        no reportable contact
#   <$100     a meal or two - passive presence
#   $100-1k   repeated detailing
#   >$1k      speaker / advisory / consulting relationship
def band(v):
    if v == 0:      return "0 None"
    if v < 100:     return "1 Minimal (<$100)"
    if v < 1000:    return "2 Moderate ($100-1k)"
    return "3 Deep (>$1k)"
m["engagement"] = m.op_total_usd.apply(band)
m["engaged"] = m.op_total_usd > 0

eng = (m.groupby("engagement")
         .agg(n=("npi", "size"), claims=("tot_claims", "sum"),
              avg_claims=("tot_claims", "mean"),
              newclass_share=("newclass_share", "mean"),
              cost=("tot_cost", "sum"), avg_usd=("op_total_usd", "mean"))
         .assign(pct_prescribers=lambda d: d.n / d.n.sum(),
                 pct_claims=lambda d: d.claims / d.claims.sum()))
eng.to_csv(f"{DATA}/engagement_profile.csv")
print("\n--- ENGAGEMENT BANDS -------------------------------------------------")
print(eng[["n", "pct_prescribers", "pct_claims", "avg_claims",
           "newclass_share", "avg_usd"]].round(3).to_string())

# ---- the association, stated carefully ---------------------------------------
a = m.loc[m.engaged, "newclass_share"].mean()
b = m.loc[~m.engaged, "newclass_share"].mean()
print(f"\nnew-class share | engaged   : {a:.1%}")
print(f"new-class share | unengaged : {b:.1%}")
print(f"gap (association only, causal direction unidentified): {(a-b)*100:+.1f} pts")
print(f"Spearman(op_total_usd, tot_claims)     : "
      f"{m.op_total_usd.corr(m.tot_claims, method='spearman'):.3f}")
print(f"Spearman(op_total_usd, newclass_share) : "
      f"{m.op_total_usd.corr(m.newclass_share, method='spearman'):.3f}")

# ---- white-space matrix ------------------------------------------------------
# Opportunity axis = the Phase 5 decile (1 = best). Engagement axis = binary.
m["opportunity"] = np.where(m.decile <= 2, "High (D1-D2)",
                     np.where(m.decile <= 5, "Medium (D3-D5)", "Low (D6-D10)"))
m["quadrant"] = np.select(
    [(m.opportunity == "High (D1-D2)") & ~m.engaged,
     (m.opportunity == "High (D1-D2)") & m.engaged,
     (m.opportunity != "High (D1-D2)") & m.engaged],
    ["WHITE SPACE", "DEFEND", "OVER-SERVED"], default="DEPRIORITISE")

q = (m.groupby("quadrant")
       .agg(prescribers=("npi", "size"), claims=("tot_claims", "sum"),
            opportunity_usd=("opportunity_usd", "sum"),
            avg_target_score=("target_score", "mean"),
            op_spend=("op_total_usd", "sum"))
       .sort_values("opportunity_usd", ascending=False))
q["pct_of_opportunity"] = q.opportunity_usd / q.opportunity_usd.sum()
q.to_csv(f"{DATA}/whitespace_quadrants.csv")
print("\n--- WHITE-SPACE MATRIX -----------------------------------------------")
print(q.round(3).to_string())

ws = m[m.quadrant == "WHITE SPACE"].nlargest(2000, "target_score")
ws[["npi", "state", "city", "specialty", "segment_name", "tot_claims",
    "tot_cost", "newclass_share", "target_score", "decile", "tier",
    "addressable_claims", "opportunity_usd", "op_total_usd"]].to_csv(
        f"{DATA}/whitespace_top_2000.csv", index=False)
print(f"\nwrote whitespace_top_2000.csv - ${ws.opportunity_usd.sum()/1e9:.2f}B "
      f"opportunity across 2,000 physicians with zero reported industry contact")

# ---- segment x engagement ----------------------------------------------------
se = pd.crosstab(m.segment_name, m.engagement, normalize="index")
se.to_csv(f"{DATA}/segment_engagement.csv")
print("\n--- ENGAGEMENT MIX BY SEGMENT (row %) --------------------------------")
print((se * 100).round(1).to_string())

# ---- allocation efficiency: is spend where the opportunity is? ---------------
alloc = q[["opportunity_usd", "op_spend"]].copy()
alloc["pct_opportunity"] = alloc.opportunity_usd / alloc.opportunity_usd.sum()
alloc["pct_industry_spend"] = alloc.op_spend / alloc.op_spend.sum()
alloc["index"] = (alloc.pct_industry_spend / alloc.pct_opportunity).round(2)
alloc.to_csv(f"{DATA}/allocation_efficiency.csv")
print("\n--- ALLOCATION EFFICIENCY (index 1.0 = spend proportional to opportunity)")
print(alloc[["pct_opportunity", "pct_industry_spend", "index"]].round(3).to_string())
print("\nCAVEAT - the two 0.00 rows are TAUTOLOGICAL, not findings. WHITE SPACE and")
print("DEPRIORITISE are *defined* as zero engagement, so their spend share must be")
print("zero. Quoting them as evidence of mis-allocation would be circular.")
print("\nThe non-circular comparison is within the ENGAGED population, where both")
print("quadrants could in principle have received anything:")
sub = alloc.loc[["DEFEND", "OVER-SERVED"]].copy()
sub["pct_opportunity"] = sub.opportunity_usd / sub.opportunity_usd.sum()
sub["pct_industry_spend"] = sub.op_spend / sub.op_spend.sum()
sub["index"] = (sub.pct_industry_spend / sub.pct_opportunity).round(2)
print(sub[["pct_opportunity", "pct_industry_spend", "index"]].round(3).to_string())
print("\nREAD THIS WITH HEADCOUNT. OVER-SERVED holds most of the paid prescribers, so a")
print("large share of spend is expected. The fair comparison is per paid prescriber:")
t = m[m.engaged].groupby("tier").agg(paid=("npi", "size"), spend=("op_total_usd", "sum"),
                                     opportunity_usd=("opportunity_usd", "sum"))
t["spend_each"] = t.spend / t.paid
t["opportunity_each"] = t.opportunity_usd / t.paid
t["pct_paid"] = m.groupby("tier").engaged.mean()
t.to_csv(f"{DATA}/spend_by_tier.csv")
print(t.round(2).to_string())
print("Spend per head is about the same in every tier; opportunity per head is not.")

# ---- figures -----------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4))

e = eng.reset_index()
ax[0].bar(range(len(e)), e.newclass_share * 100, color="#2b6cb0")
ax[0].set_xticks(range(len(e)))
ax[0].set_xticklabels([x.split(" ", 1)[1] for x in e.engagement], rotation=20, ha="right")
ax[0].set_ylabel("mean new-class share (%)")
ax[0].set_title("Association, not causation:\nengagement vs new-class prescribing")
for i, v in enumerate(e.newclass_share * 100):
    ax[0].text(i, v + 0.7, f"{v:.1f}", ha="center", fontsize=8)

# Coverage is highest in D10, whose members already prescribe only the new
# classes, but D3 is almost level. From D3 to D9 coverage falls while share
# rises, so coverage does not simply follow share. What the panel does show is
# that coverage is not concentrated where the opportunity is.
dec = m.groupby("decile").agg(pct_engaged=("engaged", "mean"),
                              share=("newclass_share", "mean"),
                              med_usd=("op_total_usd", "median"))
ax[1].bar(dec.index, dec.pct_engaged * 100, color="#dd6b20", label="% engaged")
ax1b = ax[1].twinx()
ax1b.plot(dec.index, dec.share * 100, "o-", color="#2c5282", lw=1.6, ms=4,
          label="mean new-class share")
ax1b.set_ylabel("mean new-class share (%)", color="#2c5282")
ax1b.spines["top"].set_visible(False)
ax[1].set_xlabel("targeting decile (1 = highest opportunity)")
ax[1].set_ylabel("% with any reported payment", color="#dd6b20")
ax[1].set_title("Coverage by decile: highest in D10,\nwhere no opportunity remains")
ax[1].set_xticks(range(1, 11))
ax[1].set_ylim(0, 58)
ax[1].annotate("D10: no gap left,\nalready converted", xy=(9.9, 46), xytext=(7.0, 53),
               fontsize=7, ha="center", color="#4a5568",
               arrowprops=dict(arrowstyle="->", lw=0.7, color="#4a5568"))

order = ["WHITE SPACE", "DEFEND", "OVER-SERVED", "DEPRIORITISE"]
vals = [q.loc[k, "opportunity_usd"] / 1e9 for k in order]
cols = ["#c53030", "#2f855a", "#b7791f", "#a0aec0"]
ax[2].barh(order[::-1], vals[::-1], color=cols[::-1])
ax[2].set_xlabel("addressable opportunity ($B)")
ax[2].set_title("Where the money is vs\nwhere the industry is")
for i, v in enumerate(vals[::-1]):
    ax[2].text(v, i, f" ${v:.1f}B", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(f"{FIGS}/f8_engagement.png", bbox_inches="tight")
print(f"\nwrote {FIGS}/f8_engagement.png")

m.to_csv(f"{DATA}/prescriber_final.csv", index=False)
print(f"wrote {DATA}/prescriber_final.csv  {m.shape}")
