"""
PHASE 9 - BI EXPORTS
=====================
Two different consumers need two different shapes, and conflating them is a
common BI mistake:

  1. TABLEAU / POWER BI  -> one wide, flat, row-per-physician extract. BI tools
     do their own aggregation, so pre-aggregating destroys the ability to slice.
     Keep it denormalised (segment NAME on the row, not a segment key), because
     these tools join slowly and a 277k-row flat file is trivial for them.

  2. EXECUTIVE / EXCEL   -> pre-aggregated rollups. Nobody opens a 277k-row
     sheet to answer "how big is Tier A". Those are built in p10.

This script also builds the geography rollup, which neither phase produced yet.
"""
import pandas as pd, numpy as np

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



from load_data import load_prescribers, id_column
df = load_prescribers()
ID = id_column(df)
prop = pd.read_csv(f"{DATA}/propensity_scores.csv")
df = df.merge(prop, on=ID, how="left")
print(f"rows: {len(df):,}   cols: {df.shape[1]}")

# ---------- 1. flat BI extract -------------------------------------------------
BI = [ID, "state", "city", "specialty", "segment", "segment_name",
      "tot_claims", "tot_cost", "tot_benes", "n_drugs", "claims_per_bene",
      "cost_per_claim", "newclass_clms", "newclass_share", "insulin_share",
      "biguanide_share", "glp1_share", "sglt2_share", "branded_share",
      "potential", "gap", "target_score", "decile", "tier",
      "addressable_claims", "opportunity_usd",
      "op_total_usd", "op_promo_usd", "op_n_payments", "op_n_mfrs",
      "op_top_nature", "op_top_product", "engagement", "engaged", "quadrant",
      "adoption_propensity"]
bi = df[[c for c in BI if c in df.columns]].copy()   # city and payment detail need a full run
bi["opportunity_musd"] = (bi.opportunity_usd / 1e6).round(3)   # $mm is readable
bi.to_csv(f"{DATA}/bi_extract_prescribers.csv", index=False)
print(f"wrote bi_extract_prescribers.csv  {bi.shape}")

# ---------- 2. geography rollup ------------------------------------------------
# Weighted, not averaged. mean(newclass_share) across physicians gives every
# 21-claim prescriber the same weight as a 9,000-claim one and understates
# adoption badly. The claim-weighted share is the real market number.
geo = (df.groupby("state")
         .agg(prescribers=(ID, "size"),
              claims=("tot_claims", "sum"),
              cost=("tot_cost", "sum"),
              newclass_clms=("newclass_clms", "sum"),
              opportunity_usd=("opportunity_usd", "sum"),
              tier_a=("tier", lambda s: (s == "A").sum()),
              whitespace=("quadrant", lambda s: (s == "WHITE SPACE").sum()),
              engaged=("engaged", "sum"),
              op_usd=("op_total_usd", "sum"))
         .reset_index())
geo["newclass_share_wtd"] = geo.newclass_clms / geo.claims
geo["claims_per_prescriber"] = geo.claims / geo.prescribers
geo["pct_tier_a"] = geo.tier_a / geo.prescribers
geo["pct_whitespace"] = geo.whitespace / geo.prescribers
geo["pct_engaged"] = geo.engaged / geo.prescribers
geo["opportunity_musd"] = geo.opportunity_usd / 1e6
geo = geo.sort_values("opportunity_usd", ascending=False)
geo.to_csv(f"{DATA}/geo_state_rollup.csv", index=False)
print(f"wrote geo_state_rollup.csv  {geo.shape}")

um = df.tot_claims.sum()
print(f"\nsanity: claim-weighted national new-class share "
      f"{df.newclass_clms.sum()/um:.3%}  vs unweighted mean "
      f"{df.newclass_share.mean():.3%}")
print("The gap between those two numbers is exactly why the rollup is weighted.")

print("\n--- TOP 10 STATES BY OPPORTUNITY --------------------------------------")
print(geo.head(10)[["state", "prescribers", "claims", "opportunity_musd",
                    "newclass_share_wtd", "pct_tier_a", "pct_whitespace",
                    "pct_engaged"]].round(3).to_string(index=False))

# ---------- 3. specialty rollup ------------------------------------------------
spec = (df.groupby("specialty")
          .agg(prescribers=(ID, "size"), claims=("tot_claims", "sum"),
               newclass_clms=("newclass_clms", "sum"),
               cost=("tot_cost", "sum"),
               opportunity_usd=("opportunity_usd", "sum"),
               tier_a=("tier", lambda s: (s == "A").sum()),
               mean_propensity=("adoption_propensity", "mean"))
          .reset_index())
spec["newclass_share_wtd"] = spec.newclass_clms / spec.claims
spec["opportunity_musd"] = spec.opportunity_usd / 1e6
spec = spec[spec.prescribers >= 200].sort_values("opportunity_usd", ascending=False)
spec.to_csv(f"{DATA}/specialty_rollup.csv", index=False)
print(f"\nwrote specialty_rollup.csv  {spec.shape} (specialties with >=200 prescribers)")
print(spec.head(12)[["specialty", "prescribers", "claims", "opportunity_musd",
                     "newclass_share_wtd", "tier_a"]].round(3).to_string(index=False))

# ---------- 4. call plan -------------------------------------------------------
# Translate tiers into the artefact a sales ops team actually receives.
CALLS = {"A": 12, "B": 6, "C": 0}
CALLS_PER_REP = 1600
cp = (df.assign(calls=df.tier.map(CALLS))
        .groupby(["state", "tier"])
        .agg(prescribers=(ID, "size"), calls=("calls", "sum"),
             opportunity_usd=("opportunity_usd", "sum"))
        .reset_index())
cp["reps_required"] = cp.calls / CALLS_PER_REP
cp.to_csv(f"{DATA}/call_plan_by_state.csv", index=False)
tot_calls = cp.calls.sum()
print(f"\nwrote call_plan_by_state.csv")
print(f"total annual calls {tot_calls:,.0f} / {CALLS_PER_REP} per rep "
      f"= {np.ceil(tot_calls/CALLS_PER_REP):,.0f} reps")
