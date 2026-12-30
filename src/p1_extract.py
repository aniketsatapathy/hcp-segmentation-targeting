import duckdb, sys, time
# --- portable paths -----------------------------------------------------------
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# Path to the raw CMS Part D file (3.8 GB), given on the command line:
#   python src/p1_extract.py "path/to/MUP_DPR_RY26_P04_V10_DY24_NPIBN.csv"
if len(sys.argv) != 2:
    raise SystemExit('usage: python src/p1_extract.py "<path to the CMS Part D csv>"')
PARTD = Path(sys.argv[1])
if not PARTD.exists():
    raise SystemExit(f"Part D file not found:\n  {PARTD}")
# ------------------------------------------------------------------------------
PD = str(PARTD)
con=duckdb.connect(str(DATA / "hcp.duckdb"))
t=time.time()

DRUG_PAT = "metformin|glipizide|glimepiride|glyburide|sitagliptin|linagliptin|saxagliptin|alogliptin|empagliflozin|empaglifloz|dapagliflozin|dapaglifloz|canagliflozin|ertugliflozin|semaglutide|dulaglutide|liraglutide|exenatide|tirzepatide|lixisenatide|insulin|pioglitazone|rosiglitazone|repaglinide|nateglinide|acarbose|miglitol"
DEVICE_PAT = "syringe|needle|pump|cart|device|bolus"

# class assignment by priority: newest/most specific first
CLASS_SQL = """
CASE
  WHEN regexp_matches(g,'semaglutide|dulaglutide|liraglutide|exenatide|tirzepatide|lixisenatide') THEN 'GLP1'
  WHEN regexp_matches(g,'empagliflozin|empaglifloz|dapagliflozin|dapaglifloz|canagliflozin|ertugliflozin') THEN 'SGLT2'
  WHEN regexp_matches(g,'sitagliptin|linagliptin|saxagliptin|alogliptin') THEN 'DPP4'
  WHEN regexp_matches(g,'insulin') THEN 'INSULIN'
  WHEN regexp_matches(g,'pioglitazone|rosiglitazone') THEN 'TZD'
  WHEN regexp_matches(g,'glipizide|glimepiride|glyburide') THEN 'SU'
  WHEN regexp_matches(g,'repaglinide|nateglinide') THEN 'MEGLITINIDE'
  WHEN regexp_matches(g,'acarbose|miglitol') THEN 'AGI'
  WHEN regexp_matches(g,'metformin') THEN 'BIGUANIDE'
  ELSE 'OTHER' END
"""

con.execute(f"""
CREATE OR REPLACE TABLE rx AS
SELECT Prscrbr_NPI AS npi,
       any_value(Prscrbr_Type)        AS specialty,
       any_value(Prscrbr_State_Abrvtn) AS state,
       any_value(Prscrbr_City)         AS city,
       lower(Gnrc_Name) AS g,
       Tot_Clms::DOUBLE AS clms,
       Tot_Drug_Cst::DOUBLE AS cost,
       TRY_CAST(Tot_Benes AS DOUBLE) AS benes,
       TRY_CAST(Tot_30day_Fills AS DOUBLE) AS fills
FROM read_csv_auto('{PD}', ignore_errors=true)
WHERE regexp_matches(lower(Gnrc_Name),'{DRUG_PAT}')
  AND NOT regexp_matches(lower(Gnrc_Name),'{DEVICE_PAT}')
GROUP BY Prscrbr_NPI, lower(Gnrc_Name), Tot_Clms, Tot_Drug_Cst, Tot_Benes, Tot_30day_Fills
""")
print("rx rows:", con.execute("SELECT count(*) FROM rx").fetchone()[0], "| elapsed", round(time.time()-t,1))

con.execute(f"CREATE OR REPLACE TABLE rxc AS SELECT *, {CLASS_SQL} AS cls FROM rx")

con.execute("""
CREATE OR REPLACE TABLE prescriber AS
SELECT npi,
  any_value(specialty) AS specialty, any_value(state) AS state, any_value(city) AS city,
  sum(clms) AS tot_claims, sum(cost) AS tot_cost, sum(fills) AS tot_fills,
  sum(benes) AS tot_benes, count(DISTINCT g) AS n_drugs,
  sum(CASE WHEN cls='GLP1'      THEN clms ELSE 0 END) AS glp1_clms,
  sum(CASE WHEN cls='SGLT2'     THEN clms ELSE 0 END) AS sglt2_clms,
  sum(CASE WHEN cls='DPP4'      THEN clms ELSE 0 END) AS dpp4_clms,
  sum(CASE WHEN cls='INSULIN'   THEN clms ELSE 0 END) AS insulin_clms,
  sum(CASE WHEN cls='BIGUANIDE' THEN clms ELSE 0 END) AS biguanide_clms,
  sum(CASE WHEN cls='SU'        THEN clms ELSE 0 END) AS su_clms,
  sum(CASE WHEN cls IN ('TZD','MEGLITINIDE','AGI','OTHER') THEN clms ELSE 0 END) AS other_clms,
  sum(CASE WHEN cls IN ('GLP1','SGLT2') THEN cost ELSE 0 END) AS newclass_cost
FROM rxc GROUP BY npi
""")
n=con.execute("SELECT count(*) FROM prescriber").fetchone()[0]
tc=con.execute("SELECT sum(tot_claims), sum(tot_cost) FROM prescriber").fetchone()
print(f"prescribers: {n:,} | claims: {tc[0]:,.0f} | cost: ${tc[1]:,.0f}")
# as_posix() so DuckDB gets forward slashes; backslashes in a SQL string
# literal are escape characters and break the COPY on Windows.
out_csv = (DATA / "prescriber_raw.csv").as_posix()
con.execute(f"COPY prescriber TO '{out_csv}' (HEADER, DELIMITER ',')")
print("class mix:"); print(con.execute("SELECT cls, count(*) AS n_rows, sum(clms) clms FROM rxc GROUP BY 1 ORDER BY clms DESC").df().to_string())
print("total elapsed", round(time.time()-t,1))
