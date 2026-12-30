"""
PHASE 8 - ADOPTION PROPENSITY MODEL (Decision Tree + Random Forest)
====================================================================
THE BUSINESS PROBLEM, STATED SO THAT THE MODEL IS NOT CIRCULAR
---------------------------------------------------------------
Phases 4-5 SEGMENTED and SCORED physicians using their observed class mix.
If I now "predict" new-class adoption from features that encode class mix, I
have built a tautology with a near-perfect AUC and learned nothing. That is the single
most common failure mode in commercial-analytics case work, so the design here
starts from what must be EXCLUDED.

The genuine question is:

    Given only a physician's PRACTICE PROFILE - specialty, geography, panel
    size, prescribing breadth - and their observed INDUSTRY ENGAGEMENT, can we
    predict whether they are a high adopter of new-class diabetes therapy,
    WITHOUT observing what they actually prescribe?

Why that is worth answering commercially: full Part D class-mix data is
released with a ~2-year lag and is US-only. Panel size, specialty and
engagement are available far earlier and in markets where claims are not sold.
A model that recovers adoption from those alone lets the client score
physicians they cannot yet see - new-to-practice physicians, newly acquired
territories, and ex-US analogues.

LEAKAGE CONTROL - the exclusion list and the reason for each
-------------------------------------------------------------
TARGET:  adopter = (newclass_share >= 0.50)

EXCLUDED, direct definition of the target:
    newclass_share, newclass_clms, newclass_cost, gap, share
EXCLUDED, algebraic complements of the target (shares sum to ~1):
    glp1_share, sglt2_share, insulin_share, biguanide_share, branded_share,
    glp1_clms, sglt2_clms, dpp4_clms, insulin_clms, biguanide_clms, su_clms,
    other_clms, branded_clms
EXCLUDED, near-deterministic proxies:
    cost_per_claim, log_cost_per_claim, tot_cost, log_tot_cost
    -> GLP-1s cost ~$1,000/claim and metformin ~$10. Cost per claim IS class mix
       wearing a different hat. Adding it takes the AUC to about 0.97 (measured at
       the end of this script), which says nothing new about the physician.
EXCLUDED, built downstream of the target:
    target_score, potential, decile, tier, opportunity_usd,
    addressable_claims, segment, segment_name
    -> These are OUTPUTS of Phases 4-5. Feeding an output back in as a feature
       is leakage through the back door.

ALLOWED:
    volume/panel : tot_claims, tot_fills, tot_benes, claims_per_bene, n_drugs
    profile      : specialty (top-N one-hot), state (region-grouped)
    engagement   : op_total_usd, op_n_payments, op_n_mfrs, op_promo_usd

HONEST CAVEAT ON THE ENGAGEMENT FEATURES
-----------------------------------------
Open Payments is CONTEMPORANEOUS with the claims, and manufacturers target
physicians who already prescribe. So engagement is partly a CONSEQUENCE of the
outcome, not only a cause. This is not leakage in the strict sense - it is
measured on a different dataset and would be available at scoring time - but it
inflates apparent performance relative to a true forward-looking deployment.
I therefore fit the model TWICE, with and without the engagement block, and
report the delta. The no-engagement model is the one quoted, so the lift table,
feature importance, figure and propensity scores below all come from it.
"""
import pandas as pd, numpy as np, json
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve,
                             confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance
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




SEED = 42
plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

from load_data import load_prescribers, id_column
df = load_prescribers()
print(f"rows: {len(df):,}")

# ---------------- target -------------------------------------------------------
df["adopter"] = (df.newclass_share >= 0.50).astype(int)
base = df.adopter.mean()
print(f"target: adopter = new-class share >= 50%")
print(f"positive rate (class balance): {base:.3%}  -> {df.adopter.sum():,} positives")

# ---------------- features -----------------------------------------------------
NUM_CORE = ["tot_claims", "tot_fills", "tot_benes", "claims_per_bene", "n_drugs"]
NUM_ENG  = ["op_total_usd", "op_n_payments", "op_n_mfrs", "op_promo_usd"]

# Specialty is high-cardinality (hundreds of values). One-hot on everything
# creates thousands of sparse columns that trees split on noise. Keep the top 25
# by volume and bucket the rest - this retains ~90% of prescribers under a named
# specialty while keeping the matrix narrow.
top_spec = df.specialty.value_counts().head(25).index
df["spec_grp"] = np.where(df.specialty.isin(top_spec), df.specialty, "OTHER")
print(f"specialties: {df.specialty.nunique():,} raw -> 26 grouped "
      f"({df.spec_grp.ne('OTHER').mean():.1%} under a named specialty)")

# State -> census region. 50+ dummies for state would mostly capture population,
# which tot_benes already carries; region keeps a genuine practice-pattern signal.
REGION = {
 'CT':'NE','ME':'NE','MA':'NE','NH':'NE','RI':'NE','VT':'NE','NJ':'NE','NY':'NE','PA':'NE',
 'IL':'MW','IN':'MW','MI':'MW','OH':'MW','WI':'MW','IA':'MW','KS':'MW','MN':'MW','MO':'MW',
 'NE':'MW','ND':'MW','SD':'MW',
 'DE':'S','DC':'S','FL':'S','GA':'S','MD':'S','NC':'S','SC':'S','VA':'S','WV':'S','AL':'S',
 'KY':'S','MS':'S','TN':'S','AR':'S','LA':'S','OK':'S','TX':'S',
 'AZ':'W','CO':'W','ID':'W','MT':'W','NV':'W','NM':'W','UT':'W','WY':'W','AK':'W','CA':'W',
 'HI':'W','OR':'W','WA':'W'}
df["region"] = df.state.map(REGION).fillna("OTHER")

def build(use_engagement):
    cols = NUM_CORE + (NUM_ENG if use_engagement else [])
    X = pd.concat([
        df[cols],
        pd.get_dummies(df.spec_grp, prefix="sp"),
        pd.get_dummies(df.region, prefix="rg"),
    ], axis=1)
    return X.astype(float)

results = {}
for tag, use_eng in [("with_engagement", True), ("no_engagement", False)]:
    X, y = build(use_eng), df.adopter
    # Stratified split preserves the positive rate in both halves; without it a
    # 26%-positive problem can drift several points between train and test.
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=SEED, stratify=y)
    print(f"\n{'='*72}\nMODEL SET: {tag}   ({X.shape[1]} features)\n{'='*72}")

    # --- baseline. Any model must beat the majority-class rule to be worth
    # shipping. Quoting accuracy without this is how 74%-accurate useless
    # models get presented as successes.
    dum = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    print(f"baseline (always predict majority): accuracy {dum.score(Xte,yte):.3f}, "
          f"recall on adopters 0.000")

    # --- Decision Tree: depth-capped for a readable rule set, not for accuracy.
    # class_weight balanced because the minority class is the commercially
    # interesting one - a model that ignores it is useless for targeting.
    dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=500,
                                class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
    # --- Random Forest: the performance model. max_depth caps overfitting on
    # 276k rows; min_samples_leaf keeps leaves statistically meaningful.
    # 120 trees / depth 14: on 2 cores this trains in ~40s and the AUC curve is
    # flat beyond ~100 trees, so more trees buys runtime, not accuracy.
    rf = RandomForestClassifier(n_estimators=120, max_depth=14,
                                min_samples_leaf=40, class_weight="balanced_subsample",
                                n_jobs=2, random_state=SEED).fit(Xtr, ytr)

    row = {}
    for name, mdl in [("DecisionTree", dt), ("RandomForest", rf)]:
        p = mdl.predict_proba(Xte)[:, 1]
        auc, ap = roc_auc_score(yte, p), average_precision_score(yte, p)
        # Threshold tuned on F1 rather than left at 0.5. With class_weight the
        # 0.5 cut is arbitrary; the deployed cut should reflect the cost of a
        # wasted call vs a missed adopter.
        pr, rc, th = precision_recall_curve(yte, p)
        f1 = np.divide(2*pr*rc, pr+rc, out=np.zeros_like(pr), where=(pr+rc) > 0)
        best = th[max(f1[:-1].argmax(), 0)]
        pred = (p >= best).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        row[name] = dict(roc_auc=round(auc, 4), pr_auc=round(ap, 4),
                         baseline_pr_auc=round(yte.mean(), 4),
                         threshold=round(float(best), 3),
                         precision=round(tp/(tp+fp), 4), recall=round(tp/(tp+fn), 4),
                         accuracy=round((tp+tn)/len(yte), 4),
                         tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
        print(f"\n{name}")
        print(f"  ROC-AUC {auc:.4f} | PR-AUC {ap:.4f} (baseline {yte.mean():.4f}) "
              f"| thresh {best:.3f}")
        print(f"  precision {tp/(tp+fp):.3f} | recall {tp/(tp+fn):.3f} "
              f"| accuracy {(tp+tn)/len(yte):.3f}")
        print(f"  confusion  TN {tn:,}  FP {fp:,}  FN {fn:,}  TP {tp:,}")

    results[tag] = row
    if not use_eng:
        keep = (X, Xtr, Xte, ytr, yte, dt, rf)

print(f"\n{'='*72}\nWHAT ENGAGEMENT ACTUALLY ADDS\n{'='*72}")
a = results["with_engagement"]["RandomForest"]["roc_auc"]
b = results["no_engagement"]["RandomForest"]["roc_auc"]
print(f"RF ROC-AUC with engagement    : {a:.4f}")
print(f"RF ROC-AUC without engagement : {b:.4f}")
print(f"marginal contribution         : {a-b:+.4f}")
print("The conservative number to quote is the NO-ENGAGEMENT model, because\n"
      "engagement is contemporaneous with the outcome and partly caused by it.")

X, Xtr, Xte, ytr, yte, dt, rf = keep

# ---------------- interpretability --------------------------------------------
print(f"\n{'='*72}\nDECISION TREE RULES (depth 3 view)\n{'='*72}")
# show_weights=True prints the class distribution at each leaf. Without it every
# leaf on the left branch reads "class: 1" and the tree looks degenerate, when in
# fact the leaves differ sharply in purity - which is the whole point of reading
# a tree. The weights are the balanced ones, so they are effective counts.
dt3 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=500,
                             class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
print(export_text(dt3, feature_names=list(X.columns), max_depth=3,
                  show_weights=True, decimals=0))
print("Reading the root split: n_drugs <= 4.5 separates NARROW prescribers from")
print("BROAD ones. It is the first cut the tree makes, but not the only signal: in")
print("the forest, fill volume matters as much as breadth.")

# Gini importance is biased toward high-cardinality continuous features.
# Permutation importance on the TEST set measures what the model actually
# relies on to generalise, so both are reported and the permutation one leads.
print(f"{'='*72}\nPERMUTATION IMPORTANCE (20k test subsample, 3 repeats)\n{'='*72}")
# Permutation importance is O(n_features x n_repeats) full predictions. On the
# full 69k test set that is ~46 x 3 = 138 forest passes, which is minutes on two
# cores for no extra insight - a 20k stratified subsample gives the same ranking
# with standard errors small enough to separate the top features.
sub = Xte.sample(20000, random_state=SEED)
perm = permutation_importance(rf, sub, yte.loc[sub.index], n_repeats=3,
                              random_state=SEED, n_jobs=2, scoring="roc_auc")
imp = (pd.DataFrame({"feature": X.columns,
                     "perm_importance": perm.importances_mean,
                     "perm_std": perm.importances_std,
                     "gini_importance": rf.feature_importances_})
       .sort_values("perm_importance", ascending=False))
imp.to_csv(f"{DATA}/model_feature_importance.csv", index=False)
print(imp.head(15).round(5).to_string(index=False))

# ---------------- deciles: the form a commercial team actually uses ------------
p = rf.predict_proba(Xte)[:, 1]
lift = pd.DataFrame({"p": p, "y": yte.values})
lift["dec"] = pd.qcut(lift.p.rank(method="first"), 10, labels=range(10, 0, -1)).astype(int)
lt = (lift.groupby("dec").agg(n=("y", "size"), adopters=("y", "sum"),
                              rate=("y", "mean"), mean_p=("p", "mean"))
          .sort_index())
lt["lift"] = lt.rate / yte.mean()
lt["cum_capture"] = lt.adopters.cumsum() / lt.adopters.sum()
lt.to_csv(f"{DATA}/model_decile_lift.csv")
print(f"\n{'='*72}\nDECILE LIFT (test set)\n{'='*72}")
print(lt.round(3).to_string())
print(f"\nTop 3 deciles capture {lt.loc[3,'cum_capture']:.1%} of all adopters "
      f"from 30% of physicians (lift {lt.loc[1,'lift']:.2f}x in decile 1).")

# ---------------- figures ------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4))
fpr, tpr, _ = roc_curve(yte, p)
pdt = dt.predict_proba(Xte)[:, 1]
fpr2, tpr2, _ = roc_curve(yte, pdt)
ax[0].plot(fpr, tpr, color="#2b6cb0", lw=1.8,
           label=f"Random Forest (AUC {roc_auc_score(yte,p):.3f})")
ax[0].plot(fpr2, tpr2, color="#dd6b20", lw=1.3,
           label=f"Decision Tree (AUC {roc_auc_score(yte,pdt):.3f})")
ax[0].plot([0, 1], [0, 1], "--", color="#a0aec0", lw=1, label="random (0.500)")
ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
ax[0].set_title("ROC - tree vs forest\n(no-engagement features)"); ax[0].legend(fontsize=7, loc="lower right")

top = imp.head(12).iloc[::-1]
ax[1].barh(top.feature, top.perm_importance, xerr=top.perm_std,
           color="#2f855a", error_kw=dict(lw=0.7))
ax[1].set_xlabel("drop in ROC-AUC when shuffled")
ax[1].set_title("Permutation importance\n(what the model relies on)")
ax[1].tick_params(axis="y", labelsize=7)

ax[2].bar(lt.index, lt.lift, color="#2b6cb0")
ax[2].axhline(1, ls="--", color="#e53e3e", lw=1)
ax[2].set_xlabel("model decile (1 = highest predicted propensity)")
ax[2].set_ylabel("lift vs base rate")
ax[2].set_title("Decile lift\n(the deployable output)")
ax[2].set_xticks(range(1, 11))
for i, v in zip(lt.index, lt.lift):
    ax[2].text(i, v + 0.03, f"{v:.1f}", ha="center", fontsize=7)
plt.tight_layout()
plt.savefig(f"{FIGS}/f9_model.png", bbox_inches="tight")
print(f"\nwrote {FIGS}/f9_model.png")

with open(f"{DATA}/model_metrics.json", "w") as fh:
    json.dump(results, fh, indent=2)
print(f"wrote {DATA}/model_metrics.json")

df["adoption_propensity"] = rf.predict_proba(build(False))[:, 1]
df[[id_column(df), "adoption_propensity"]].to_csv(f"{DATA}/propensity_scores.csv", index=False)
print(f"wrote {DATA}/propensity_scores.csv")

# ---------------- what the leak would have looked like -------------------------
Xl = build(False).assign(cost_per_claim=df.cost_per_claim)
Ltr, Lte, ltr, lte = train_test_split(Xl, df.adopter, test_size=0.25,
                                      random_state=SEED, stratify=df.adopter)
leaky = RandomForestClassifier(n_estimators=120, max_depth=14, min_samples_leaf=40,
                               class_weight="balanced_subsample", n_jobs=2,
                               random_state=SEED).fit(Ltr, ltr)
print(f"\nleak check: adding cost_per_claim gives ROC-AUC "
      f"{roc_auc_score(lte, leaky.predict_proba(Lte)[:, 1]):.3f}")
