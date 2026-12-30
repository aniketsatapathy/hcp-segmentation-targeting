"""
Shared loader for the prescriber table.

After a full run from the raw CMS files, data/prescriber_final.csv exists and is
used as is. A fresh clone does not have it (138 MB), so the same table is rebuilt
from data/prescribers.csv.gz: one row per prescriber with counts, segment and
payment totals. Provider numbers (NPI) and cities are left out of that file;
prescriber_id is only a row number. Shares, score, deciles, tiers and quadrants
are recalculated here with the same formulas as p2, p5 and p7.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

SEGMENTS = {3: "Core High-Volume", 2: "Mid-Volume Generalists",
            1: "Specialist New-Class Adopters", 0: "Insulin-Intensive Managers",
            4: "Low-Volume Metformin-Only"}


def load_prescribers():
    full = DATA / "prescriber_final.csv"
    if full.exists():
        return pd.read_csv(full)

    df = pd.read_csv(DATA / "prescribers.csv.gz")
    # p2: features
    df["newclass_clms"] = df.glp1_clms + df.sglt2_clms
    df["branded_clms"] = df.newclass_clms + df.dpp4_clms
    for name in ["newclass", "branded", "insulin", "glp1", "sglt2", "biguanide"]:
        df[f"{name}_share"] = df[f"{name}_clms"] / df.tot_claims
    df["cost_per_claim"] = df.tot_cost / df.tot_claims
    cpb = pd.Series(np.where(df.tot_benes > 0, df.tot_claims / df.tot_benes.where(df.tot_benes > 0), np.nan))
    df["claims_per_bene"] = cpb.fillna(cpb.median())
    df["log_tot_claims"] = np.log1p(df.tot_claims)
    # p5: targeting
    df["segment_name"] = df.segment.map(SEGMENTS)
    df["potential"] = df.tot_claims.rank(pct=True)
    df["share"] = df.newclass_share
    df["gap"] = 1 - df.share
    df["target_score"] = df.potential * df.gap
    df["decile"] = pd.qcut(df.target_score.rank(method="first"), 10,
                           labels=range(10, 0, -1)).astype(int)
    df["tier"] = np.select([df.decile <= 2, df.decile <= 5], ["A", "B"], default="C")
    cost_per_newclass_claim = df.newclass_cost.sum() / df.newclass_clms.sum()
    df["addressable_claims"] = df.tot_claims * df.gap
    df["opportunity_usd"] = df.addressable_claims * cost_per_newclass_claim
    # p7: engagement
    df["engagement"] = np.select(
        [df.op_total_usd == 0, df.op_total_usd < 100, df.op_total_usd < 1000],
        ["0 None", "1 Minimal (<$100)", "2 Moderate ($100-1k)"], default="3 Deep (>$1k)")
    df["engaged"] = df.op_total_usd > 0
    high = df.decile <= 2
    df["quadrant"] = np.select([high & ~df.engaged, high & df.engaged, ~high & df.engaged],
                               ["WHITE SPACE", "DEFEND", "OVER-SERVED"], default="DEPRIORITISE")
    return df


def id_column(df):
    return "npi" if "npi" in df.columns else "prescriber_id"
