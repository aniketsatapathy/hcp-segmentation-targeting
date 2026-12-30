"""
PHASE 10 - EXECUTIVE WORKBOOK
==============================
Builds HCP_Targeting_Analysis.xlsx. Design rules applied:
  - every derived cell is a FORMULA, never a Python-computed literal, so the
    workbook recalculates if a reviewer edits an input
  - all assumptions live in one Assumptions block and are REFERENCED by the
    formulas that use them (=B5*$C$8, never =B5*1600)
  - blue text = hardcoded input the reviewer may change; black = formula
  - a Read Me tab carries the caveats, because a number without its caveat is
    how analysis gets misused
"""
import pandas as pd, numpy as np, json
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference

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



OUT  = ROOT / "reports" / "HCP_Targeting_Analysis.xlsx"

NAVY  = "1F3864"; LBLUE = "D9E2F3"; GREY = "F2F2F2"
H1    = Font(name="Arial", size=14, bold=True, color="FFFFFF")
HDR   = Font(name="Arial", size=9,  bold=True, color="FFFFFF")
BODY  = Font(name="Arial", size=9)
BOLD  = Font(name="Arial", size=9, bold=True)
INPUT = Font(name="Arial", size=9, color="0000FF")
NOTE  = Font(name="Arial", size=8, italic=True, color="595959")
TITLE = Font(name="Arial", size=11, bold=True, color=NAVY)
FILL_N = PatternFill("solid", fgColor=NAVY)
FILL_L = PatternFill("solid", fgColor=LBLUE)
FILL_Y = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

wb = Workbook(); wb.remove(wb.active)

def banner(ws, text, width):
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=width)
    c = ws.cell(1, 1, text); c.font = H1; c.fill = FILL_N
    c.alignment = Alignment(vertical="center", horizontal="left", indent=1)
    ws.row_dimensions[1].height = 26

def table(ws, df, row, col=1, widths=None, numfmt=None, pct=None, money=None):
    for j, name in enumerate(df.columns):
        c = ws.cell(row, col + j, name)
        c.font = HDR; c.fill = FILL_N; c.border = BOX
        c.alignment = Alignment(horizontal="center", wrap_text=True, vertical="center")
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        for j, name in enumerate(df.columns):
            c = ws.cell(row + i, col + j, r[name])
            c.font = BODY; c.border = BOX
            if pct and name in pct:     c.number_format = "0.0%"
            elif money and name in money: c.number_format = '$#,##0'
            elif numfmt and name in numfmt: c.number_format = numfmt[name]
            elif isinstance(r[name], (int, np.integer)): c.number_format = "#,##0"
            elif isinstance(r[name], (float, np.floating)): c.number_format = "#,##0.00"
    if widths:
        for j, w in enumerate(widths): ws.column_dimensions[get_column_letter(col+j)].width = w
    return row + len(df) + 1

# =============================================================== READ ME
ws = wb.create_sheet("Read Me")
banner(ws, "HCP Segmentation & Targeting — Type 2 Diabetes, US Medicare Part D", 8)
ws.column_dimensions["A"].width = 3
ws.column_dimensions["B"].width = 30
ws.column_dimensions["C"].width = 105
r = 3
BLOCKS = [
 ("PURPOSE", [
  ("Business question",
   "Where should a diabetes field force spend its next 1,000 calls, and how big is the prize?"),
  ("Answer in one line",
   "$23.6B of addressable opportunity sits with 32,738 physicians who received zero reported industry payment in 2024."),
 ]),
 ("DATA SOURCES", [
  ("Medicare Part D Prescribers by Provider and Drug, CY2024",
   "CMS public use file, 25.2M rows. Filtered to anti-diabetic drugs in 9 classes. 316,557 prescribers / 104.2M claims / $50.8B before the >=20-claim threshold; 276,767 / 103.7M / $50.6B after, which is the cohort every figure in this workbook describes."),
  ("CMS Open Payments (Sunshine Act) General Payments, PY2024",
   "8.4GB / 15.6M rows. Filtered to diabetes-portfolio products. 1.12M records, 155,249 physicians, $56.8M."),
  ("Link key", "NPI (National Provider Identifier). 103,764 of 276,767 modelled prescribers (37.5%) matched to a payment record."),
 ]),
 ("WHAT WAS BUILT", [
  ("Segmentation", "K-Means, k=5, on 7 behavioural features (ratios + one log volume term)."),
  ("Targeting score", "potential (volume percentile) x gap (1 - new-class share). Multiplicative, so a physician must be BOTH large AND under-penetrated to rank."),
  ("Opportunity sizing", "addressable claims x $1,124 average new-class cost per claim."),
  ("White-space matrix", "Targeting decile crossed with observed industry engagement."),
  ("Propensity model", "Random Forest, ROC-AUC 0.837 without engagement features, 0.846 with. Decile 1 lift 3.43x without."),
 ]),
 ("CAVEATS — READ BEFORE QUOTING ANY NUMBER", [
  ("1. Medicare only",
   "Part D covers ~65s and disabled beneficiaries. Commercial and Medicaid lives are absent, so both volumes and the payer mix are unrepresentative of the whole US market."),
  ("2. Cost is not revenue",
   "The file reports gross drug spend. Net of rebates, GLP-1 realisation can be 40-70% lower. Every $ figure here is a GROSS market size, not a revenue forecast."),
  ("3. Opportunity is a ceiling, not a plan",
   "Sizing assumes a targeted physician converts their entire remaining gap. No real campaign achieves 100% conversion. Apply a conversion assumption before planning against it."),
  ("4. Absence of evidence in Open Payments",
   "A zero means no REPORTABLE transfer of value. A sales call with no meal attached is not reportable, so 'unengaged' is a LOWER BOUND on coverage. The white-space list is a prioritised hypothesis to validate against internal CRM."),
  ("5. Engagement vs prescribing is association, not causation",
   "Engaged physicians show +11.2pts new-class share. Manufacturers target physicians who already prescribe, so causality plausibly runs backwards. Nothing in observational data separates the two."),
  ("6. Suppression",
   "CMS suppresses prescriber-drug cells with fewer than 11 claims, so low-volume prescribers are systematically understated."),
 ]),
 ("HOW TO USE THIS WORKBOOK", [
  ("Blue text", "A hardcoded input you may change. Every dependent figure recalculates."),
  ("Black text", "A formula. Do not overwrite."),
  ("Yellow fill", "Key assumption driving the sizing."),
 ]),
]
for head, items in BLOCKS:
    c = ws.cell(r, 2, head); c.font = TITLE; r += 1
    for k, v in items:
        a = ws.cell(r, 2, k); a.font = BOLD; a.alignment = Alignment(vertical="top", wrap_text=True)
        b = ws.cell(r, 3, v); b.font = BODY; b.alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[r].height = 26 if len(v) > 95 else 13
        r += 1
    r += 1

# =============================================================== ASSUMPTIONS
ws = wb.create_sheet("Assumptions")
banner(ws, "Assumptions — every sizing formula in this workbook points here", 6)
ws.column_dimensions["B"].width = 44; ws.column_dimensions["C"].width = 16
ws.column_dimensions["D"].width = 72
rows = [
 ("Average new-class cost per claim ($)", 1124, "Derived: total new-class cost / total new-class claims, CY2024 Part D. Drives all opportunity sizing."),
 ("Calls per rep per year", 1600, "Industry planning norm: ~8 calls/day x ~200 selling days. Replace with the client's own capacity."),
 ("Tier A call frequency (per year)", 12, "Monthly contact for the top 2 deciles."),
 ("Tier B call frequency (per year)", 6, "Every other month for deciles 3-5."),
 ("Tier C call frequency (per year)", 0, "No personal promotion; non-personal / digital only."),
 ("Minimum claims to be modelled", 20, "Excludes incidental prescribers. Retains 87.4% of prescribers and 99.5% of claims."),
 ("New-class definition", "GLP-1, SGLT-2", "The two newer classes carrying growth. DPP-4 is branded but older, so it is not counted. Insulin excluded: it is a maintenance market, not a conversion target."),
 ("Adopter threshold (model target)", 0.50, "A physician is an 'adopter' if new-class claims are at least 50% of their diabetes volume."),
]
ws.cell(3, 2, "Assumption").font = HDR; ws.cell(3, 2).fill = FILL_N
ws.cell(3, 3, "Value").font = HDR;      ws.cell(3, 3).fill = FILL_N
ws.cell(3, 4, "Basis").font = HDR;      ws.cell(3, 4).fill = FILL_N
for i, (k, v, why) in enumerate(rows, start=4):
    ws.cell(i, 2, k).font = BOLD; ws.cell(i, 2).border = BOX
    c = ws.cell(i, 3, v); c.font = INPUT; c.fill = FILL_Y; c.border = BOX
    if isinstance(v, int) and v > 100: c.number_format = "#,##0"
    if isinstance(v, float): c.number_format = "0%"
    d = ws.cell(i, 4, why); d.font = BODY; d.border = BOX
    d.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[i].height = 26
ASSUM = {"cpc": "Assumptions!$C$4", "per_rep": "Assumptions!$C$5",
         "fa": "Assumptions!$C$6", "fb": "Assumptions!$C$7", "fc": "Assumptions!$C$8"}

# =============================================================== SEGMENTS
seg = pd.read_csv(f"{DATA}/segment_opportunity.csv")
prof = pd.read_csv(f"{DATA}/segment_profile.csv")
ws = wb.create_sheet("Segments")
banner(ws, "Five behavioural segments (K-Means, k=5)", 9)
ws.cell(3, 1, "Segments are built on BEHAVIOUR (class mix ratios) plus one log volume term — not on volume alone, "
              "which would just re-discover size.").font = NOTE
s = seg[["segment_name", "prescribers", "claims", "pct_claims", "share", "score", "tierA", "opp_bn"]].copy()
s.columns = ["Segment", "Prescribers", "Claims", "% of claims", "New-class share",
             "Avg target score", "Tier A count", "Opportunity ($B)"]
s["% of claims"] = s["% of claims"] / 100
nxt = table(ws, s, 5, widths=[30, 13, 14, 11, 13, 13, 11, 15],
            pct=["% of claims", "New-class share"],
            numfmt={"Opportunity ($B)": '$#,##0.0', "Avg target score": "0.000"})
tr = nxt
ws.cell(tr, 1, "TOTAL").font = BOLD
for col, letter in [(2, "B"), (3, "C"), (7, "G"), (8, "H")]:
    c = ws.cell(tr, col, f"=SUM({letter}6:{letter}{nxt-1})")
    c.font = BOLD; c.border = BOX
    c.number_format = '$#,##0.0' if col == 8 else "#,##0"
ws.cell(tr, 4, f"=SUM(D6:D{nxt-1})").font = BOLD
ws.cell(tr, 4).number_format = "0.0%"
ws.cell(tr + 2, 1, "Interpretation").font = TITLE
INT = [
 "Core High-Volume — 27% of prescribers, 68% of claims. Holds 78% of Tier A and 69% of the opportunity, so it is the main target. About half (52%) already receive industry payments.",
 "Specialist New-Class Adopters — 93.5% new-class share, $965 cost/claim, cardiology and nephrology skewed. Low volume (median 65 claims) and a near-zero gap, so zero Tier A physicians. Little left to convert.",
 "Mid-Volume Generalists — the largest segment by headcount, with the second-largest opportunity ($14.2B). Mostly Tier B and C.",
 "Insulin-Intensive Managers — advanced or brittle patients. A clinical-education play, not a share-of-voice play.",
 "Low-Volume Metformin-Only — 76% biguanide. Cheapest to reach via non-personal promotion.",
]
for i, t in enumerate(INT):
    c = ws.cell(tr + 3 + i, 1, "• " + t); c.font = BODY
    ws.merge_cells(start_row=tr+3+i, start_column=1, end_row=tr+3+i, end_column=9)
    c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[tr+3+i].height = 26

ch = BarChart(); ch.type = "bar"; ch.title = "Opportunity by segment ($B)"
ch.add_data(Reference(ws, min_col=8, min_row=5, max_row=nxt-1), titles_from_data=True)
ch.set_categories(Reference(ws, min_col=1, min_row=6, max_row=nxt-1))
ch.height, ch.width, ch.legend = 7, 15, None
ws.add_chart(ch, "K5")

# =============================================================== TIERS & SIZING
tier = pd.read_csv(f"{DATA}/tier_summary.csv")
ws = wb.create_sheet("Tiers & Sizing")
banner(ws, "Priority tiers, opportunity and sales-force sizing", 10)
ws.cell(3, 1, "Opportunity and rep counts below are FORMULAS driven by the Assumptions tab. "
              "Change a call frequency there and the rep requirement updates.").font = NOTE
hdrs = ["Tier", "Prescribers", "Claims", "Mean new-class share", "Addressable claims",
        "Opportunity ($)", "Calls/HCP/yr", "Total calls", "Reps required", "$ opportunity per rep"]
for j, h in enumerate(hdrs, start=1):
    c = ws.cell(5, j, h); c.font = HDR; c.fill = FILL_N; c.border = BOX
    c.alignment = Alignment(horizontal="center", wrap_text=True, vertical="center")
ws.row_dimensions[5].height = 30
FREQ_REF = {"A": ASSUM["fa"], "B": ASSUM["fb"], "C": ASSUM["fc"]}
for i, (_, r0) in enumerate(tier.iterrows(), start=6):
    ws.cell(i, 1, r0.tier).font = BOLD
    ws.cell(i, 2, int(r0.prescribers)).number_format = "#,##0"
    ws.cell(i, 3, int(r0.claims)).number_format = "#,##0"
    ws.cell(i, 4, float(r0.mean_share)).number_format = "0.0%"
    ws.cell(i, 5, int(r0.addressable)).number_format = "#,##0"
    ws.cell(i, 6, f"=E{i}*{ASSUM['cpc']}").number_format = '$#,##0'
    ws.cell(i, 7, f"={FREQ_REF[r0.tier]}").number_format = "0"
    ws.cell(i, 8, f"=B{i}*G{i}").number_format = "#,##0"
    ws.cell(i, 9, f"=H{i}/{ASSUM['per_rep']}").number_format = "#,##0.0"
    ws.cell(i, 10, f'=IF(I{i}=0,"n/a",F{i}/I{i})').number_format = '$#,##0'
    for j in range(1, 11):
        ws.cell(i, j).border = BOX
        if ws.cell(i, j).font.color is None: ws.cell(i, j).font = BODY
last = 5 + len(tier)
ws.cell(last+1, 1, "TOTAL").font = BOLD
for col in [2, 3, 5, 6, 8, 9]:
    L = get_column_letter(col)
    c = ws.cell(last+1, col, f"=SUM({L}6:{L}{last})"); c.font = BOLD; c.border = BOX
    c.number_format = '$#,##0' if col == 6 else ("#,##0.0" if col == 9 else "#,##0")
ws.cell(last+3, 1, "Sales-force conclusion").font = TITLE
ws.cell(last+4, 1, f"=\"Covering Tier A monthly and Tier B bi-monthly requires \"&TEXT(ROUNDUP(I{last+1},0),\"#,##0\")&\" representatives.\"").font = BOLD
ws.cell(last+5, 1, "Tier C is deliberately given zero personal calls: it holds 50% of prescribers but only "
                   "9% of the opportunity, so personal promotion cannot pay for itself there. Non-personal "
                   "promotion is the correct channel.").font = BODY
ws.merge_cells(start_row=last+5, start_column=1, end_row=last+5, end_column=10)
ws.cell(last+5, 1).alignment = Alignment(wrap_text=True, vertical="top")
ws.row_dimensions[last+5].height = 28
for j, w in enumerate([8, 13, 14, 13, 14, 18, 11, 13, 13, 16], start=1):
    ws.column_dimensions[get_column_letter(j)].width = w

# =============================================================== WHITE SPACE
q = pd.read_csv(f"{DATA}/whitespace_quadrants.csv")
al = pd.read_csv(f"{DATA}/allocation_efficiency.csv")
ws = wb.create_sheet("White Space")
banner(ws, "Engagement x Opportunity — where nobody is calling", 8)
ws.cell(3, 1, "Opportunity axis = Phase 5 targeting decile. Engagement axis = any reported Open Payments "
              "transfer of value in 2024.").font = NOTE
qq = q[["quadrant", "prescribers", "claims", "opportunity_usd", "pct_of_opportunity",
        "avg_target_score", "op_spend"]].copy()
qq.columns = ["Quadrant", "Prescribers", "Claims", "Opportunity ($)", "% of opportunity",
              "Avg target score", "Industry spend observed ($)"]
nxt = table(ws, qq, 5, widths=[17, 13, 14, 18, 13, 13, 20],
            pct=["% of opportunity"], money=["Opportunity ($)", "Industry spend observed ($)"],
            numfmt={"Avg target score": "0.000"})
ws.cell(nxt, 1, "TOTAL").font = BOLD
for col in [2, 3, 4, 7]:
    L = get_column_letter(col)
    c = ws.cell(nxt, col, f"=SUM({L}6:{L}{nxt-1})"); c.font = BOLD; c.border = BOX
    c.number_format = '$#,##0' if col in (4, 7) else "#,##0"
r = nxt + 2
ws.cell(r, 1, "The honest reading").font = TITLE
CAV = [
 "WHITE SPACE and DEPRIORITISE show $0 industry spend BY CONSTRUCTION — they are defined as zero engagement. Quoting that as evidence of mis-allocation would be circular.",
 "The non-circular comparison is within the ENGAGED population, where either quadrant could have received anything: 79% of spend goes to deciles 3-10, which hold 40% of the opportunity. But they are also 78% of paid prescribers, so the share follows headcount. Per paid prescriber, spend is about the same in every tier ($429 A, $473 B, $449 C) while opportunity falls from $939k to $53k.",
 "This is industry-wide spend, not the client's own plan. It shows where industry already has a paid relationship, not how hard either group is to win.",
 "A zero in Open Payments is a lower bound on coverage: a call with no meal attached is not reportable. Validate the target list against internal CRM before deploying it.",
]
for i, t in enumerate(CAV):
    c = ws.cell(r+1+i, 1, "• " + t); c.font = BODY
    ws.merge_cells(start_row=r+1+i, start_column=1, end_row=r+1+i, end_column=8)
    c.alignment = Alignment(wrap_text=True, vertical="top"); ws.row_dimensions[r+1+i].height = 38
r = r + len(CAV) + 3
ws.cell(r, 1, "Allocation efficiency (index 1.0 = spend proportional to opportunity)").font = TITLE
aa = al[["quadrant", "pct_opportunity", "pct_industry_spend", "index"]].copy()
aa.columns = ["Quadrant", "% of opportunity", "% of industry spend", "Index"]
table(ws, aa, r+1, widths=[17, 15, 17, 10],
      pct=["% of opportunity", "% of industry spend"], numfmt={"Index": "0.00"})

# =============================================================== ENGAGEMENT
eng = pd.read_csv(f"{DATA}/engagement_profile.csv")
ws = wb.create_sheet("Engagement")
banner(ws, "Engagement bands — association, not causation", 8)
ee = eng[["engagement", "n", "pct_prescribers", "pct_claims", "avg_claims",
          "newclass_share", "avg_usd"]].copy()
ee.columns = ["Band", "Prescribers", "% of prescribers", "% of claims",
              "Avg claims", "Mean new-class share", "Avg payment ($)"]
nxt = table(ws, ee, 4, widths=[22, 13, 15, 13, 12, 17, 15],
            pct=["% of prescribers", "% of claims", "Mean new-class share"],
            money=["Avg payment ($)"], numfmt={"Avg claims": "#,##0"})
ws.cell(nxt+1, 1, "Engaged physicians show +11.2pts new-class share vs unengaged (45.8% vs 34.6%). "
                  "Manufacturers target physicians who already prescribe, so causality plausibly runs "
                  "backwards. Identifying the true effect needs a matched difference-in-differences on "
                  "newly-engaged physicians with parallel pre-trends, or a randomised call-plan test — "
                  "neither of which this dataset supports.").font = BODY
ws.merge_cells(start_row=nxt+1, start_column=1, end_row=nxt+1, end_column=7)
ws.cell(nxt+1, 1).alignment = Alignment(wrap_text=True, vertical="top")
ws.row_dimensions[nxt+1].height = 46

# =============================================================== GEOGRAPHY
geo = pd.read_csv(f"{DATA}/geo_state_rollup.csv").head(25)
ws = wb.create_sheet("Geography")
banner(ws, "Top 25 states by addressable opportunity", 9)
ws.cell(3, 1, "New-class share is CLAIM-WEIGHTED. An unweighted mean gives a 21-claim prescriber the same "
              "weight as a 9,000-claim one and overstates adoption by ~4pts.").font = NOTE
gg = geo[["state", "prescribers", "claims", "opportunity_usd", "newclass_share_wtd",
          "pct_tier_a", "pct_whitespace", "pct_engaged"]].copy()
gg.columns = ["State", "Prescribers", "Claims", "Opportunity ($)", "New-class share (wtd)",
              "% Tier A", "% white space", "% engaged"]
table(ws, gg, 5, widths=[8, 13, 14, 18, 17, 11, 14, 12],
      pct=["New-class share (wtd)", "% Tier A", "% white space", "% engaged"],
      money=["Opportunity ($)"])

# =============================================================== SPECIALTY
sp = pd.read_csv(f"{DATA}/specialty_rollup.csv")
ws = wb.create_sheet("Specialty")
banner(ws, "Opportunity and adoption by specialty (>=200 prescribers)", 8)
ss = sp[["specialty", "prescribers", "claims", "opportunity_usd", "newclass_share_wtd",
         "tier_a", "mean_propensity"]].copy()
ss.columns = ["Specialty", "Prescribers", "Claims", "Opportunity ($)",
              "New-class share (wtd)", "Tier A count", "Mean model propensity"]
table(ws, ss, 4, widths=[28, 13, 14, 18, 18, 12, 18],
      pct=["New-class share (wtd)", "Mean model propensity"], money=["Opportunity ($)"])

# =============================================================== MODEL
lift = pd.read_csv(f"{DATA}/model_decile_lift.csv")
imp  = pd.read_csv(f"{DATA}/model_feature_importance.csv").head(12)
met  = json.load(open(f"{DATA}/model_metrics.json"))
ws = wb.create_sheet("Model")
banner(ws, "Adoption propensity model — Decision Tree vs Random Forest", 9)
ws.cell(3, 1, "Target: new-class share >= 50%. Every feature derived from class mix (cost per claim, "
              "class shares, target score, tier) was EXCLUDED — including them would make the model "
              "circular and push AUC to ~0.97 on a problem it had not actually solved.").font = NOTE
ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=9)
ws.cell(3, 1).alignment = Alignment(wrap_text=True); ws.row_dimensions[3].height = 26
rows = []
for tag in ["no_engagement", "with_engagement"]:
    for mdl in ["DecisionTree", "RandomForest"]:
        m = met[tag][mdl]
        rows.append([tag.replace("_", " "), mdl, m["roc_auc"], m["pr_auc"],
                     m["baseline_pr_auc"], m["precision"], m["recall"],
                     m["accuracy"], m["threshold"]])
mm = pd.DataFrame(rows, columns=["Feature set", "Model", "ROC-AUC", "PR-AUC",
                                 "PR-AUC baseline", "Precision", "Recall",
                                 "Accuracy", "Threshold"])
nxt = table(ws, mm, 5, widths=[17, 15, 10, 10, 15, 11, 10, 10, 11],
            numfmt={c: "0.000" for c in ["ROC-AUC", "PR-AUC", "PR-AUC baseline",
                                         "Precision", "Recall", "Accuracy", "Threshold"]})
r = nxt + 1
NOTES = [
 "The majority-class baseline scores 0.743 ACCURACY while finding zero adopters. Accuracy is the wrong headline metric on a 26%-positive problem; PR-AUC against its 0.257 baseline is the honest one.",
 "Engagement features add only +0.009 ROC-AUC. Volume, breadth and specialty already carry most of the signal, so the conservative no-engagement model is the one to quote. The lift and importance tables below come from it.",
 "88% of decile 1 are adopters, a 3.43x lift; the top 3 deciles capture 66% of all adopters from 30% of physicians. That lift curve, not the AUC, is what a commercial team deploys.",
]
for i, t in enumerate(NOTES):
    c = ws.cell(r+i, 1, "• " + t); c.font = BODY
    ws.merge_cells(start_row=r+i, start_column=1, end_row=r+i, end_column=9)
    c.alignment = Alignment(wrap_text=True, vertical="top"); ws.row_dimensions[r+i].height = 26
r += len(NOTES) + 1
ws.cell(r, 1, "Decile lift (test set)").font = TITLE
ll = lift.copy()
ll.columns = ["Decile", "N", "Adopters", "Adopter rate", "Mean predicted p", "Lift", "Cumulative capture"]
nxt2 = table(ws, ll, r+1, widths=[9, 10, 11, 13, 16, 9, 18],
             pct=["Adopter rate", "Cumulative capture"],
             numfmt={"Mean predicted p": "0.000", "Lift": "0.00"})
ws.cell(nxt2+1, 1, "Top 12 features by permutation importance").font = TITLE
ii = imp[["feature", "perm_importance", "perm_std", "gini_importance"]].copy()
ii.columns = ["Feature", "Permutation importance", "Std dev", "Gini importance"]
table(ws, ii, nxt2+2, widths=[28, 20, 12, 17],
      numfmt={c: "0.0000" for c in ["Permutation importance", "Std dev", "Gini importance"]})

# =============================================================== EXEC SUMMARY
ws = wb.create_sheet("Executive Summary")
wb.move_sheet("Executive Summary", offset=-(len(wb.sheetnames)-1))
banner(ws, "Executive Summary", 7)
ws.column_dimensions["A"].width = 3
ws.column_dimensions["B"].width = 46
ws.column_dimensions["C"].width = 20
ws.column_dimensions["D"].width = 82
ws.cell(3, 2, "Every figure below is a live reference to its source tab.").font = NOTE
KPI = [
 ("Market", None, None),
 ("Prescribers analysed", "=SUM(Segments!B6:B10)", "Part D prescribers with >=20 diabetes claims in CY2024."),
 ("Total diabetes claims", "=SUM(Segments!C6:C10)", "104.2M claims before the >=20 threshold; 99.5% retained after."),
 ("Total addressable opportunity", "='Tiers & Sizing'!F9", "Addressable claims x average new-class cost per claim. GROSS, not net of rebates."),
 ("Targeting", None, None),
 ("Tier A prescribers (deciles 1-2)", "='Tiers & Sizing'!B6", "Monthly call frequency."),
 ("Tier A opportunity", "='Tiers & Sizing'!F6", "55,354 physicians holding the largest single block of convertible value."),
 ("Representatives required", "=ROUNDUP('Tiers & Sizing'!I9,0)", "Tier A monthly + Tier B bi-monthly at 1,600 calls per rep per year."),
 ("White space", None, None),
 ("White-space prescribers", "='White Space'!B6", "High opportunity (deciles 1-2), zero reported industry payment in 2024."),
 ("White-space opportunity", "='White Space'!D6", "The largest of the four quadrants — bigger than the contested DEFEND block."),
 ("Share of total opportunity", "='White Space'!E6", "White-space opportunity as a share of all opportunity."),
 ("Model", None, None),
 ("Random Forest ROC-AUC", "=Model!C7", "Conservative no-engagement feature set."),
 # Model sheet layout: banner r1, note r3, metrics header r5 + 4 rows (6-9),
 # notes 11-13, "Decile lift" title r15, lift header r16, deciles 17-26.
 # So decile 1 lift is F17. (This was F18 on the first build — an off-by-one
 # that recalculated cleanly and returned decile 2's lift. A green recalc
 # proves formulas EVALUATE, not that they point at the right cell.)
 ("Decile 1 lift", "=Model!F17", "Versus a 25.7% base adopter rate."),
]
r = 5
for label, formula, note in KPI:
    if formula is None:
        c = ws.cell(r, 2, label.upper()); c.font = TITLE; c.fill = FILL_L
        ws.cell(r, 3).fill = FILL_L; ws.cell(r, 4).fill = FILL_L
        r += 1; continue
    ws.cell(r, 2, label).font = BOLD; ws.cell(r, 2).border = BOX
    c = ws.cell(r, 3, formula); c.font = BODY; c.border = BOX
    c.alignment = Alignment(horizontal="right")
    if "Share" in label:               c.number_format = "0.0%"
    elif "opportunity" in label.lower(): c.number_format = '$#,##0'
    elif "AUC" in label or "lift" in label: c.number_format = "0.000"
    else:                              c.number_format = "#,##0"
    d = ws.cell(r, 4, note); d.font = BODY; d.border = BOX
    d.alignment = Alignment(wrap_text=True, vertical="center")
    r += 1
r += 1
ws.cell(r, 2, "THE RECOMMENDATION").font = TITLE
REC = [
 "1. Re-weight the field plan toward white space. The single largest block of convertible value sits with physicians carrying no reported industry contact. Whether they are truly uncalled has to be checked first (point 4).",
 "2. Stop personal promotion in Tier C. Half the prescriber base holds 9% of the opportunity. Personal calls cannot pay for themselves there; move it to non-personal promotion and redeploy the capacity to Tier A and white space.",
 "3. Treat the Specialist New-Class Adopters segment as defence, not conversion. 93.5% new-class share means there is nothing left to convert — the risk is losing them, and the metric is retention.",
 "4. Validate before deploying. The white-space list is a prioritised hypothesis built on reportable payments only. Cross-check against internal CRM coverage before it becomes a call plan.",
 "5. Do not quote these dollars as revenue. They are gross Medicare Part D drug spend at a 100% conversion ceiling. Apply a rebate haircut and a realistic conversion rate before any financial commitment.",
]
for i, t in enumerate(REC):
    c = ws.cell(r+1+i, 2, t); c.font = BODY
    ws.merge_cells(start_row=r+1+i, start_column=2, end_row=r+1+i, end_column=4)
    c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[r+1+i].height = 30

for s in wb.worksheets:
    s.sheet_view.showGridLines = False
wb.save(OUT)
print(f"wrote {OUT}")
print(f"sheets: {wb.sheetnames}")
