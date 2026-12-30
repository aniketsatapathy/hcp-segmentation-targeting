# HCP Segmentation & Targeting — US Diabetes Market

Where should a pharmaceutical field force spend its next 1,000 calls, and how big is the prize?

Built end-to-end on public CMS data: **276,767 prescribers, 103.7M claims, $50.6B of drug
spend**, joined to **1.12M industry payment records**.

**The finding:** $23.6B of addressable opportunity — 31% of the total — sits with 32,738
prescribers who received **zero reported industry payment** in 2024. That is the largest of
four quadrants. It is a list to check against a company's own call records, not a proven gap.

![Engagement and opportunity](figures/f8_engagement.png)

---

## Data

Two public CMS datasets, joined on NPI (National Provider Identifier).

| Source | Size | Contribution |
|---|---|---|
| [Medicare Part D Prescribers by Provider and Drug, CY2024](https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers) | 3.8 GB, 25.2M rows | Claims, cost, beneficiaries per prescriber-drug pair |
| [CMS Open Payments, General Payments PY2024](https://openpaymentsdata.cms.gov/) | 8.4 GB, 15.6M rows | Industry transfers of value to physicians |

Both are free and require no registration. Neither is included in this repository — see
[Running it](#running-it).

## Pipeline

```
p1_extract.py       3.8 GB → 316,557 prescribers        DuckDB, out-of-core scan
p2_eda_features.py  30 features, ≥20-claim threshold    → 276,767 (99.5% of claims kept)
p4_segment.py       K-Means k=5 + Ward comparison       5 behavioural segments
p5_target.py        potential × gap → deciles → tiers   727-rep call plan
p6a + p6            8.4 GB → 640 MB → NPI aggregate     streaming filter
p7_whitespace.py    engagement × opportunity matrix     the key finding
p8_model.py         Decision Tree + Random Forest       0.837 ROC-AUC
p9 / p10 / p13      BI extract, Excel workbook, star schema
```

## Four design decisions

### 1. The targeting score is multiplicative, not additive

```python
potential    = tot_claims.rank(pct=True)   # volume percentile
gap          = 1 - newclass_share          # remaining headroom
target_score = potential * gap
```

Multiplying makes **both** conditions necessary: a prescriber with no headroom scores zero,
however large the practice.

**What difference it makes** (`src/checks.py`):

| Top 20% ranked by | Same as Tier A | Already ≥50% new-class | Gross opportunity |
|---|---:|---:|---:|
| **potential × gap** (used) | 100% | 0% | $44.8B |
| potential + gap | 95.5% | 0% | $45.9B |
| volume only | 70.9% | 10.2% | $47.2B |

The score replaces 29% of a volume-only list, mainly removing prescribers who already use
mostly new-class drugs. Against a simple sum it changes little. It also gives up some gross
opportunity, because a percentile compresses the difference between large and very large
practices. Ranking on addressable claims directly would recover that.

### 2. k=5 was chosen over the better-scoring k=4

| k | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Silhouette | 0.3116 | 0.3062 | **0.3208** | **0.2685** | 0.2916 | 0.2751 | 0.2673 |

k=5 is a business choice, not what the metric picked: only k=8 scores lower. At k=4 there is
no mid-volume group. Those 95,401 prescribers are split across all four clusters, and 8,152
of them land with the specialists although their needs differ. k=5 gives them their own
segment and call plan.

All these scores are low, so the segments overlap. They are a planning device, not five
natural types. Ward clustering on a 4,000 sample agrees only partly (adjusted Rand 0.42).

### 3. Industry spend is compared per paid prescriber

Comparing spend share with opportunity share by quadrant gives 0.00 for the two unengaged
quadrants **by construction**, because they are defined as zero engagement. Shares within the
paid group mislead too: deciles 3-10 receive 79% of the spend, but they are also 78% of the
people paid. So the comparison is per head:

| Tier | Paid prescribers | Average payment | Average opportunity |
|---|---:|---:|---:|
| A | 22,616 | $429 | $939k |
| B | 33,829 | $473 | $350k |
| C | 47,319 | $449 | $53k |

Payments are about the same in every tier, while opportunity differs about 18 times. Industry
spend does not appear to be weighted towards remaining opportunity.

### 4. The propensity model's exclusion list came first

Predicting new-class adoption from class-mix features would be a tautology. Adding cost per claim
alone takes the AUC to 0.97.

| Excluded | Reason |
|---|---|
| `newclass_share`, `newclass_clms`, `gap` | Literally the target |
| All class shares and counts | Algebraic complements — shares sum to ~1 |
| `cost_per_claim`, `tot_cost` | GLP-1s cost ~$1,000/claim, metformin ~$10. Cost **is** class mix |
| `target_score`, `decile`, `tier`, `segment` | Outputs of earlier phases — leakage through the back door |

**Allowed:** panel size, claim volume, prescribing breadth, specialty, region, engagement.

| Feature set | Model | ROC-AUC | PR-AUC | Baseline |
|---|---|---:|---:|---:|
| No engagement | Decision Tree | 0.763 | 0.552 | 0.257 |
| No engagement | **Random Forest** | **0.837** | **0.711** | 0.257 |
| With engagement | Random Forest | 0.846 | 0.723 | 0.257 |

Engagement features add only **+0.009 AUC**, so the no-engagement model is the one quoted.
Its top decile is 88% adopters (**3.43× lift**), and its top three deciles hold 66% of all
adopters.

The tree's first cut is `n_drugs ≤ 4.5`: prescribing breadth. In the forest, fill volume and
breadth matter about equally, followed by specialty.

## Results

| Segment | Prescribers | % claims | New-class share | Opportunity |
|---|---:|---:|---:|---:|
| Core High-Volume | 73,634 | 67.6% | 33.4% | $52.3B |
| Mid-Volume Generalists | 95,401 | 18.8% | 37.4% | $14.2B |
| Specialist New-Class Adopters | 39,915 | 4.2% | 93.5% | $0.4B |
| Insulin-Intensive Managers | 25,023 | 6.4% | 22.8% | $5.7B |
| Low-Volume Metformin-Only | 42,794 | 3.1% | 9.5% | $3.2B |

| Quadrant | Prescribers | Opportunity | % of total |
|---|---:|---:|---:|
| **WHITE SPACE** — high opportunity, no engagement | 32,738 | **$23.6B** | **31%** |
| DEFEND — high opportunity, engaged | 22,616 | $21.2B | 28% |
| DEPRIORITISE — low opportunity, no engagement | 140,265 | $16.6B | 22% |
| OVER-SERVED — low opportunity, engaged | 81,148 | $14.3B | 19% |

**Sales force:** Tier A monthly + Tier B bi-monthly = 1,162,422 calls ÷ 1,600 per rep = **727
representatives.**

## Association, not causation

Engaged physicians show **+11.2 points** of new-class share (45.8% vs 34.6%), rising with
payment size. **This is not a finding and is not priced into any recommendation.**

Companies may simply pay prescribers who already use these drugs. Coverage is highest in
decile 10 (45%), where nothing is left to convert, which fits that reading. But decile 3 is
almost level (44%), so it is a hint and not proof.

Identifying the real effect needs a matched difference-in-differences on newly-engaged
physicians with parallel pre-trends, or a randomised call-plan test. This dataset supports
neither.

## The engineering problem was memory, not modelling

Open Payments is 8.4 GB against 3 GB of RAM. Both pandas and DuckDB were OOM-killed — DuckDB
*silently*, leaving a zero-byte output that looked like success.

The fix is a two-stage funnel that never materialises the file:

```bash
# Stage 1 — byte-range streaming, O(1) memory regardless of file size
for (( skip=0; skip<SIZE_MB; skip+=CHUNK )); do
  dd if="$OP" bs=1M skip="$skip" count="$CHUNK" 2>/dev/null \
    | LC_ALL=C grep -i -E "$PAT" >> "$OUT"
done
```

8.4 GB → 640 MB, 15.6M rows → 1.14M, in ~55 seconds. Stage 2 streams that with `csv.reader`
and re-checks each match against the five real product-name columns, because grep is a coarse
whole-line filter that will match a brand name in a free-text field.

**Filter wide and cheap, then verify narrow and exact.**

## Limitations

| Limitation | Consequence |
|---|---|
| Medicare only | Commercial and Medicaid lives absent; volumes unrepresentative |
| Gross spend, not revenue | Net of rebates, GLP-1 realisation can be 40–70% lower |
| Opportunity is a ceiling | Assumes 100% conversion of the remaining gap |
| Engagement is a lower bound | A call with no *reportable* transfer of value is invisible |
| Association, not causation | The +11.2pt gap plausibly runs backwards |
| No external validation | Tiers and white space have not been tested against real call records |
| CMS cell suppression | Prescriber-drug cells below 11 claims are suppressed |

**The white-space list is a prioritised hypothesis to validate against internal CRM, not a
proven gap.**

## Repository

```
src/         p1 … p13          the pipeline, each script documented inline
             checks.py         evidence for the decisions above
             load_data.py      rebuilds the full table from the file in data/
notebooks/   walkthrough       the argument from top to bottom, with outputs
data/        prescribers.csv.gz  276,767 rows, no provider numbers, plus rollups
figures/     f1 … f9           every chart in the analysis
reports/     deck, workbook    12-slide deck, 10-tab Excel model
```

Provider numbers (NPI) and cities are left out of the data here, and so is the ranked list of
individual prescribers. The scripts create both when run on the CMS files.

## Running it

From a fresh clone, using the data in this repo:

```bash
git clone https://github.com/aniketsatapathy/hcp-segmentation-targeting.git
cd hcp-segmentation-targeting
pip install -r requirements.txt
python src/check_env.py              # Python version and packages
python src/checks.py                 # evidence behind the design decisions
python src/p8_model.py               # the model, one to two minutes
python src/p9_exports.py             # rollups and BI extract
python src/p10_workbook.py           # the Excel workbook
python src/p13_powerbi_model.py      # star schema tables
```

From the raw CMS downloads (12 GB), run these first. `p6a` needs a Bash shell, such as Git
Bash on Windows:

```bash
python src/p1_extract.py "path/to/part_d_by_provider_and_drug.csv"
python src/p2_eda_features.py
python src/p4_segment.py
python src/p5_target.py
bash   src/p6a_filter_openpayments.sh "path/to/open_payments_general.csv"
python src/p6_openpayments.py
python src/p7_whitespace.py
```

Everything is seeded (`random_state=42`) and deterministic. Checkpoints to verify a correct run:

| After | Expect |
|---|---|
| `p1_extract.py` | 316,557 prescribers · 104,232,789 claims · $50,817,366,109 |
| `p4_segment.py` | k=4 silhouette 0.3208 · k=5 0.2685 |
| `p5_target.py` | Tier A 55,354 · 1,162,422 calls · 727 reps |
| `p7_whitespace.py` | White space 32,738 · $23.6B · 31.1% |
| `p8_model.py` | RF no-engagement ROC-AUC 0.8368 · decile 1 lift 3.43× |

There is no `p3` — that phase was EDA, which belongs with feature engineering in `p2`.

---

*Independent project. Data from the Centers for Medicare & Medicaid Services, used under
their public use terms.*
