"""
PHASE 13 - POWER BI STAR-SCHEMA MODEL
======================================
WHY NOT JUST IMPORT THE FLAT EXTRACT?
--------------------------------------
`bi_extract_prescribers.csv` is 104 MB of one wide table. Power BI will load it
and it will work, so the case for a star schema is not "it won't run" - it is
three specific things that a flat table cannot do:

1. DESCRIPTIVE ATTRIBUTES HAVE NOWHERE TO LIVE. "Tier A gets 12 calls a year"
   and "the commercial job for this segment is retention, not conversion" are
   facts about the TIER and the SEGMENT, not about a physician. In a flat table
   they would have to be repeated on all 276,767 rows or, worse, hard-coded
   into every DAX measure. In DimTier they are one row each and DAX can
   reference them.

2. THE REP CALCULATION CANNOT BE INTERACTIVE. Call frequency is currently baked
   into a precomputed column. Put it in a dimension and the rep requirement
   becomes SUMX over DimTier - which means a what-if slicer can drive it, and
   the dashboard turns into a planning tool instead of a static report.

3. CARDINALITY AND COMPRESSION. VertiPaq compresses columns, not rows, and it
   compresses low-cardinality columns hardest. Replacing a repeated 30-character
   specialty string with a 2-byte key across 276k rows is a real saving, and the
   model refreshes and slices faster for it.

The grain of the fact table is ONE ROW PER PHYSICIAN. That is worth stating
explicitly because every measure depends on it: SUM(claims) is valid, but
AVERAGE(newclass_share) is a mean of ratios and is almost never what you want -
see the DAX library, where the share measures are all claim-weighted.

OUTPUT: pbi/ folder, ~9 CSVs, ~35 MB total (down from 104 MB).
"""
import pandas as pd, numpy as np, os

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


SRC = DATA
OUT = str(ROOT / "powerbi" / "data")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(f"{SRC}/bi_extract_prescribers.csv")
ID = "npi" if "npi" in df.columns else "prescriber_id"   # NPI only after a full run
print(f"source: {len(df):,} rows x {df.shape[1]} cols "
      f"({os.path.getsize(f'{SRC}/bi_extract_prescribers.csv')/1e6:.0f} MB)")

# ==========================================================================
# DIMENSIONS
# ==========================================================================

# ---- DimSegment ----------------------------------------------------------
# The commercial action column is the point of this table. It is the analyst's
# judgement, and putting it in the model means it appears in tooltips and
# tables without anyone having to remember it.
SEG_META = {
 "Core High-Volume": (
   "High volume across the full formulary. 27% of prescribers, 68% of claims.",
   "PRIORITISE", "78% of Tier A and 69% of opportunity. About half already receive industry payments."),
 "Mid-Volume Generalists": (
   "The largest segment by headcount. Moderate volume, mixed formulary.",
   "DEVELOP", "Second-largest opportunity. Mostly Tier B and C."),
 "Specialist New-Class Adopters": (
   "93.5% new-class share, $965 cost/claim. Cardiology and nephrology skew.",
   "RETAIN", "Nothing left to convert. Metric is retention, not acquisition."),
 "Insulin-Intensive Managers": (
   "33% insulin share. Advanced or brittle patients.",
   "EDUCATE", "Clinical-education play, not share-of-voice."),
 "Low-Volume Metformin-Only": (
   "76% biguanide, low volume. Early-line primary care.",
   "AUTOMATE", "Cheapest to reach. Non-personal promotion only."),
}
dim_seg = (df[["segment", "segment_name"]].drop_duplicates()
             .sort_values("segment").reset_index(drop=True))
dim_seg["SegmentDescription"] = dim_seg.segment_name.map(lambda s: SEG_META[s][0])
dim_seg["CommercialJob"]      = dim_seg.segment_name.map(lambda s: SEG_META[s][1])
dim_seg["RecommendedAction"]  = dim_seg.segment_name.map(lambda s: SEG_META[s][2])
dim_seg.columns = ["SegmentKey", "SegmentName", "SegmentDescription",
                   "CommercialJob", "RecommendedAction"]
# SortOrder so the segment always renders largest-first rather than alphabetically.
order = df.groupby("segment_name").tot_claims.sum().rank(ascending=False).astype(int)
dim_seg["SortOrder"] = dim_seg.SegmentName.map(order)
dim_seg.to_csv(f"{OUT}/DimSegment.csv", index=False)

# ---- DimTier -------------------------------------------------------------
# CallsPerYear lives HERE, not on the fact table. This is what makes the rep
# requirement a live calculation instead of a number baked in during Phase 5.
dim_tier = pd.DataFrame({
 "TierKey":      ["A", "B", "C"],
 "TierName":     ["Tier A - Priority", "Tier B - Develop", "Tier C - Maintain"],
 "Deciles":      ["1-2", "3-5", "6-10"],
 "CallsPerYear": [12, 6, 0],
 "Cadence":      ["Monthly", "Bi-monthly", "No personal promotion"],
 "Channel":      ["Field force", "Field force", "Non-personal / digital"],
 "SortOrder":    [1, 2, 3],
})
dim_tier.to_csv(f"{OUT}/DimTier.csv", index=False)

# ---- DimQuadrant ---------------------------------------------------------
dim_quad = pd.DataFrame({
 "QuadrantKey": ["WHITE SPACE", "DEFEND", "OVER-SERVED", "DEPRIORITISE"],
 "Opportunity": ["High (deciles 1-2)", "High (deciles 1-2)",
                 "Lower (deciles 3-10)", "Lower (deciles 3-10)"],
 "Engagement":  ["None reported", "Engaged", "Engaged", "None reported"],
 "Action": [
   "Highest priority, if CRM confirms nobody is calling.",
   "Protect. Industry already has a paid relationship with these physicians.",
   "Review. Deciles 3-5 are still Tier B; deciles 6-10 have little left to win.",
   "Non-personal promotion only."],
 "SortOrder": [1, 2, 3, 4],
})
dim_quad.to_csv(f"{OUT}/DimQuadrant.csv", index=False)

# ---- DimEngagement -------------------------------------------------------
dim_eng = pd.DataFrame({
 "EngagementKey": ["0 None", "1 Minimal (<$100)", "2 Moderate ($100-1k)", "3 Deep (>$1k)"],
 "EngagementBand": ["None", "Minimal (<$100)", "Moderate ($100-1k)", "Deep (>$1k)"],
 "Interpretation": [
   "No reportable transfer of value. A LOWER BOUND on non-coverage - a call with no meal attached is not reportable.",
   "A meal or two. Passive presence.",
   "Repeated detailing.",
   "Speaker, advisory or consulting relationship."],
 "SortOrder": [1, 2, 3, 4],
})
dim_eng.to_csv(f"{OUT}/DimEngagement.csv", index=False)

# ---- DimGeography --------------------------------------------------------
# Power BI's map visuals geocode far more reliably from a full state name than
# from a 2-letter abbreviation, and Country disambiguates entirely. Adding both
# is the cheapest fix for the commonest mapping failure.
STATES = {
 'AL':'Alabama','AK':'Alaska','AZ':'Arizona','AR':'Arkansas','CA':'California',
 'CO':'Colorado','CT':'Connecticut','DE':'Delaware','DC':'District of Columbia',
 'FL':'Florida','GA':'Georgia','HI':'Hawaii','ID':'Idaho','IL':'Illinois',
 'IN':'Indiana','IA':'Iowa','KS':'Kansas','KY':'Kentucky','LA':'Louisiana',
 'ME':'Maine','MD':'Maryland','MA':'Massachusetts','MI':'Michigan','MN':'Minnesota',
 'MS':'Mississippi','MO':'Missouri','MT':'Montana','NE':'Nebraska','NV':'Nevada',
 'NH':'New Hampshire','NJ':'New Jersey','NM':'New Mexico','NY':'New York',
 'NC':'North Carolina','ND':'North Dakota','OH':'Ohio','OK':'Oklahoma','OR':'Oregon',
 'PA':'Pennsylvania','RI':'Rhode Island','SC':'South Carolina','SD':'South Dakota',
 'TN':'Tennessee','TX':'Texas','UT':'Utah','VT':'Vermont','VA':'Virginia',
 'WA':'Washington','WV':'West Virginia','WI':'Wisconsin','WY':'Wyoming'}
REGION = {
 **{s:'Northeast' for s in ['CT','ME','MA','NH','RI','VT','NJ','NY','PA']},
 **{s:'Midwest'   for s in ['IL','IN','MI','OH','WI','IA','KS','MN','MO','NE','ND','SD']},
 **{s:'South'     for s in ['DE','DC','FL','GA','MD','NC','SC','VA','WV','AL','KY','MS','TN','AR','LA','OK','TX']},
 **{s:'West'      for s in ['AZ','CO','ID','MT','NV','NM','UT','WY','AK','CA','HI','OR','WA']}}
dim_geo = pd.DataFrame({"StateKey": sorted(df.state.dropna().unique())})
dim_geo["StateName"] = dim_geo.StateKey.map(STATES).fillna(dim_geo.StateKey)
dim_geo["Region"]    = dim_geo.StateKey.map(REGION).fillna("Other / Territory")
dim_geo["Country"]   = "United States"
dim_geo["IsUSState"] = dim_geo.StateKey.isin(STATES).map({True:"Yes", False:"No"})
dim_geo.to_csv(f"{OUT}/DimGeography.csv", index=False)

# ---- DimSpecialty --------------------------------------------------------
# 114 raw specialties is too many for a slicer. SpecialtyGroup collapses them to
# something a user can actually pick from; the raw value stays for drill-down.
def spec_group(s):
    s = str(s)
    if s in ("Family Practice", "Internal Medicine", "General Practice",
             "Geriatric Medicine", "Preventive Medicine"):        return "Primary Care"
    if s in ("Nurse Practitioner", "Physician Assistant"):        return "Advanced Practice"
    if s == "Endocrinology":                                      return "Endocrinology"
    if "Cardiolog" in s:                                          return "Cardiology"
    if s == "Nephrology":                                         return "Nephrology"
    if s == "Pharmacist":                                         return "Pharmacy"
    return "Other Specialty"
dim_spec = pd.DataFrame({"SpecialtyKey": sorted(df.specialty.dropna().unique())})
dim_spec["SpecialtyName"]  = dim_spec.SpecialtyKey
dim_spec["SpecialtyGroup"] = dim_spec.SpecialtyKey.map(spec_group)
vol = df.groupby("specialty").tot_claims.sum()
dim_spec["TotalClaims"] = dim_spec.SpecialtyKey.map(vol).fillna(0).astype(int)

# One prescriber in the CMS source has a null specialty. Three ways to handle
# it, and only one is right:
#   drop the physician        - loses 46 real claims and makes totals not tie
#   leave the null            - Power BI silently auto-creates a blank dimension
#                               row, which appears in every slicer as an empty
#                               string and is impossible for a user to interpret
#   explicit Unknown member   - the row survives, totals reconcile, and the gap
#                               is visible and labelled. This is the standard
#                               dimensional-modelling treatment.
n_null = int(df.specialty.isna().sum())
if n_null:
    dim_spec = pd.concat([dim_spec, pd.DataFrame([{
        "SpecialtyKey": "Unknown", "SpecialtyName": "Unknown / not reported",
        "SpecialtyGroup": "Other Specialty",
        "TotalClaims": int(df.loc[df.specialty.isna(), "tot_claims"].sum())}])],
        ignore_index=True)
    print(f"specialty: {n_null} null value(s) -> explicit 'Unknown' member")

dim_spec = dim_spec.sort_values("TotalClaims", ascending=False)
dim_spec.to_csv(f"{OUT}/DimSpecialty.csv", index=False)

# ---- DimDecile -----------------------------------------------------------
dim_dec = pd.DataFrame({"DecileKey": range(1, 11)})
dim_dec["DecileLabel"] = dim_dec.DecileKey.map(lambda d: f"D{d}")
dim_dec["Tier"] = np.select([dim_dec.DecileKey <= 2, dim_dec.DecileKey <= 5],
                            ["A", "B"], default="C")
dim_dec["Priority"] = np.select([dim_dec.DecileKey <= 2, dim_dec.DecileKey <= 5],
                                ["Priority", "Develop"], default="Maintain")
dim_dec.to_csv(f"{OUT}/DimDecile.csv", index=False)

# ==========================================================================
# FACT TABLE
# ==========================================================================
# Grain: ONE ROW PER PHYSICIAN (NPI). Stated explicitly because every measure
# in the DAX library depends on it.
#
# Columns dropped and why:
#   city              - 20k+ distinct values, blows up cardinality, never sliced on
#   segment_name      - now in DimSegment; keeping it here would duplicate 30 chars
#                       x 276k rows and create an ambiguous filter path
#   opportunity_musd  - a unit conversion, not data. Do it in the measure.
#   cost_per_claim, claims_per_bene - RATIOS. Never aggregate a stored ratio;
#                       these are recomputed as DAX measures from their
#                       components so they stay correct under any filter.
#   engagement        - now DimEngagement
#   engaged           - derivable from op_total_usd > 0; a measure, not a column
KEEP = {
 ID:"PrescriberID", "state":"StateKey", "specialty":"SpecialtyKey", "segment":"SegmentKey",
 "tier":"TierKey", "decile":"DecileKey", "quadrant":"QuadrantKey",
 "engagement":"EngagementKey",
 "tot_claims":"Claims", "tot_cost":"DrugCost", "tot_benes":"Beneficiaries",
 "n_drugs":"DistinctMolecules", "newclass_clms":"NewClassClaims",
 "potential":"Potential", "gap":"Gap", "target_score":"TargetScore",
 "addressable_claims":"AddressableClaims",
 "op_total_usd":"PaymentsUSD", "op_promo_usd":"PromoPaymentsUSD",
 "op_n_payments":"PaymentCount", "op_n_mfrs":"ManufacturerCount",
 "adoption_propensity":"AdoptionPropensity",
}
fact = df[list(KEEP)].rename(columns=KEEP)
# Match the explicit Unknown member added to DimSpecialty above, so no fact row
# points at a key the dimension does not contain.
fact["SpecialtyKey"] = fact.SpecialtyKey.fillna("Unknown")

# Types: the smallest that holds the data. VertiPaq compresses integers far
# better than floats, and float64 on a count column is pure waste.
for c in ["Claims","Beneficiaries","DistinctMolecules","NewClassClaims",
          "AddressableClaims","PaymentCount","ManufacturerCount"]:
    fact[c] = fact[c].fillna(0).round().astype("int64")
for c in ["DrugCost","PaymentsUSD","PromoPaymentsUSD"]:
    fact[c] = fact[c].fillna(0).round(2)
for c in ["Potential","Gap","TargetScore","AdoptionPropensity"]:
    fact[c] = fact[c].fillna(0).round(6)

fact.to_csv(f"{OUT}/FactPrescriber.csv", index=False)

# ---- FactTargetList ------------------------------------------------------
# The white-space list is what a sales ops team actually receives. It is kept
# as its own narrow table so the target-list page renders instantly rather than
# filtering 276k rows on every interaction.
tl = (df[df.quadrant == "WHITE SPACE"]
        .nlargest(2000, "target_score")
        [[c for c in [ID,"state","city","specialty","segment_name","tot_claims",
          "newclass_share","target_score","decile","tier","addressable_claims",
          "opportunity_usd","adoption_propensity"] if c in df.columns]]
        .rename(columns={ID:"PrescriberID","state":"StateKey","city":"City",
                         "specialty":"SpecialtyKey","segment_name":"SegmentName",
                         "tot_claims":"Claims","newclass_share":"NewClassShare",
                         "target_score":"TargetScore","decile":"DecileKey",
                         "tier":"TierKey","addressable_claims":"AddressableClaims",
                         "opportunity_usd":"OpportunityUSD",
                         "adoption_propensity":"AdoptionPropensity"}))
tl.insert(0, "Rank", range(1, len(tl) + 1))
tl.to_csv(f"{OUT}/FactTargetList.csv", index=False)

# ==========================================================================
# REPORT
# ==========================================================================
tot = 0
print(f"\n{'file':<26}{'rows':>10}{'cols':>7}{'MB':>8}")
print("-" * 51)
for f in sorted(os.listdir(OUT)):
    p = f"{OUT}/{f}"; mb = os.path.getsize(p)/1e6; tot += mb
    t = pd.read_csv(p, nrows=0)
    n = sum(1 for _ in open(p, encoding="utf-8")) - 1
    print(f"{f:<26}{n:>10,}{len(t.columns):>7}{mb:>8.1f}")
print("-" * 51)
print(f"{'TOTAL':<26}{'':>10}{'':>7}{tot:>8.1f}")
print(f"\nflat extract was 104.2 MB -> star schema {tot:.1f} MB "
      f"({1-tot/104.2:.0%} smaller)")

# ---- integrity checks ----------------------------------------------------
# Every fact key must exist in its dimension, or Power BI silently creates a
# blank row and the totals stop reconciling.
print("\nreferential integrity")
dims = {"SegmentKey": dim_seg.SegmentKey, "TierKey": dim_tier.TierKey,
        "QuadrantKey": dim_quad.QuadrantKey, "EngagementKey": dim_eng.EngagementKey,
        "StateKey": dim_geo.StateKey, "SpecialtyKey": dim_spec.SpecialtyKey,
        "DecileKey": dim_dec.DecileKey}
bad = 0
for k, d in dims.items():
    orphans = (~fact[k].isin(set(d))).sum()
    print(f"  {k:<16} orphans: {orphans:,}")
    bad += orphans
print(f"  ID unique        : {fact.PrescriberID.is_unique}")
print(f"\n{'PASS - model is clean' if bad == 0 and fact.PrescriberID.is_unique else 'FAIL - fix before import'}")
