"""
PHASE 6 - INDUSTRY ENGAGEMENT ENRICHMENT (CMS Open Payments / Sunshine Act 2024)
================================================================================
Business question
-----------------
Our Phase 5 targeting model ranks prescribers on (potential x gap) using claims
data alone. Claims tell us WHAT a physician prescribes, not whether anyone from
industry has ever spoken to them. Open Payments closes that loop: every transfer
of value from a manufacturer to a physician is publicly reported.

Joining the two lets us answer the question a commercial leader actually asks:

    "Of my high-opportunity prescribers, which ones is nobody calling on?"

That intersection - high target score, zero industry engagement - is a
genuinely un-worked white space, and it is the single most defensible output
of this project.

Engineering note (why this file looks the way it does)
------------------------------------------------------
The source file OP_DTL_GNRL_PGYR2024 is 8.4 GB across 15.6 M rows, and the
analysis box has 3 GB of RAM and 2 cores. A naive `pd.read_csv` or even a
DuckDB scan is OOM-killed. The working approach was a two-stage funnel:

  Stage 1 (shell, streaming): byte-range chunks piped through grep, so memory
          use is O(1) regardless of file size. 8554 MB read as 4 x 2200 MB:

            for s in 0 2200 4400 6600; do
              dd if="$OP" bs=1M skip=$s count=2200 2>/dev/null \
                | LC_ALL=C grep -i -E "$DRUG_PAT" >> data/op_diab.csv
            done

          Result: 8.4 GB -> 640 MB, 15.6 M rows -> 1,142,493 rows in ~55 s.
          grep is a coarse whole-line filter - it will match a brand name that
          appears in a free-text context field - so stage 2 re-checks properly.

  Stage 2 (this script): stream the 640 MB with csv.reader (never materialise
          it), confirm the match is in one of the five real product-name
          columns, and aggregate to NPI level on the fly. Peak memory is the
          size of the NPI dictionary, not the file.

This is the standard "filter wide and cheap, then verify narrow and exact"
pattern for data larger than memory.
"""
import csv, sys, re, os
from collections import defaultdict
import pandas as pd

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


csv.field_size_limit(10_000_000)

SRC   = sys.argv[1] if len(sys.argv) > 1 else str(DATA / "op_diab.csv")   # output of p6a, headerless


NCOL  = 91                          # column count of the 2024 general-payments layout

# --- column indices (0-based) from the published header -----------------------
C_NPI    = 6    # Covered_Recipient_NPI
C_MFR    = 38   # Applicable_Manufacturer_..._Making_Payment_Name
C_AMT    = 41   # Total_Amount_of_Payment_USDollars
C_NATURE = 45   # Nature_of_Payment_or_Transfer_of_Value
C_PROD   = [62, 68, 74, 80, 86]   # Name_of_Drug_or_Biological_..._1 through _5

# Diabetes portfolio: brands + molecules. Same therapeutic scope as Phase 1 so
# the two datasets describe the same market.
DRUG_RE = re.compile(
    r"ozempic|rybelsus|wegovy|trulicity|victoza|saxenda|mounjaro|zepbound|"
    r"jardiance|farxiga|invokana|steglatro|synjardy|xigduo|glyxambi|trijardy|"
    r"januvia|janumet|tradjenta|jentadueto|onglyza|kombiglyze|nesina|"
    r"lantus|basaglar|semglee|toujeo|tresiba|degludec|levemir|humalog|novolog|"
    r"lyumjev|fiasp|apidra|admelog|soliqua|xultophy|humulin|novolin|"
    r"byetta|bydureon|adlyxin|"
    r"semaglutide|tirzepatide|dulaglutide|liraglutide|exenatide|lixisenatide|"
    r"empagliflozin|dapagliflozin|canagliflozin|ertugliflozin|"
    r"sitagliptin|linagliptin|saxagliptin|alogliptin|"
    r"insulin|metformin|glipizide|glimepiride|pioglitazone",
    re.I)

# Natures of payment that indicate a *promotional* touchpoint (what a field
# force does) vs. clinical-research money, which is a different relationship.
PROMO = {"food and beverage", "travel and lodging", "gift", "entertainment",
         "education", "consulting fee", "compensation for services other than consulting, including serving as faculty or as a speaker at a venue other than a continuing education program",
         "honoraria"}

def main():
    if not os.path.exists(SRC):
        sys.exit(f"missing {SRC} - run the stage-1 shell filter first")

    agg = defaultdict(lambda: {"n": 0, "amt": 0.0, "promo_n": 0, "promo_amt": 0.0,
                               "mfrs": set(), "natures": defaultdict(float),
                               "prods": defaultdict(float)})
    read = kept = bad = 0

    with open(SRC, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            read += 1
            # chunk boundaries split ~3 lines; short/long rows are dropped
            if len(row) != NCOL:
                bad += 1
                continue
            npi = row[C_NPI].strip()
            if not npi.isdigit() or len(npi) != 10:
                continue
            # stage-2 verification: the drug must be in a real product column
            prods = [row[i].strip() for i in C_PROD if row[i].strip()]
            hits = [p for p in prods if DRUG_RE.search(p)]
            if not hits:
                continue
            try:
                amt = float(row[C_AMT] or 0)
            except ValueError:
                continue
            # a record can list up to 5 products; attribute the payment to the
            # record once, not once per product, to avoid double counting
            nat = row[C_NATURE].strip()
            a = agg[npi]
            a["n"] += 1
            a["amt"] += amt
            a["mfrs"].add(row[C_MFR].strip())
            a["natures"][nat] += amt
            for p in hits:
                a["prods"][p.upper()] += amt / len(hits)
            if nat.lower() in PROMO:
                a["promo_n"] += 1
                a["promo_amt"] += amt
            kept += 1

    print(f"rows read       : {read:,}")
    print(f"malformed rows  : {bad:,}   ({bad/read:.4%})")
    print(f"rows kept       : {kept:,}")
    print(f"unique NPIs     : {len(agg):,}")

    rows = []
    for npi, a in agg.items():
        top_nat = max(a["natures"], key=a["natures"].get) if a["natures"] else ""
        top_prod = max(a["prods"], key=a["prods"].get) if a["prods"] else ""
        rows.append((npi, a["n"], round(a["amt"], 2), a["promo_n"],
                     round(a["promo_amt"], 2), len(a["mfrs"]), top_nat, top_prod))
    op = pd.DataFrame(rows, columns=["npi", "op_n_payments", "op_total_usd",
                                     "op_promo_n", "op_promo_usd", "op_n_mfrs",
                                     "op_top_nature", "op_top_product"])
    op["npi"] = op.npi.astype("int64")
    op.to_csv(f"{DATA}/openpayments_npi.csv", index=False)
    print(f"\nwrote {DATA}/openpayments_npi.csv  {op.shape}")
    print(f"total diabetes-related value: ${op.op_total_usd.sum():,.0f}")
    print(op.op_total_usd.describe(percentiles=[.5, .9, .99]).round(2).to_string())

if __name__ == "__main__":
    main()
