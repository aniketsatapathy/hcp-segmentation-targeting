"""
Checks behind the judgement calls in the README. Runs on the data in this repo,
in under a minute.

  1. What does k=5 give that k=4 does not?
  2. Does Ward clustering agree with K-Means?
  3. Does the targeting score change the list, compared with simpler scores?
  4. Does industry spend follow opportunity?
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from load_data import load_prescribers

df = load_prescribers()
FEATS = ["log_tot_claims", "newclass_share", "insulin_share", "biguanide_share",
         "cost_per_claim", "n_drugs", "claims_per_bene"]
X = StandardScaler().fit_transform(df[FEATS])

print("1. WHERE EACH k=5 SEGMENT SITS WHEN k=4")
k4 = KMeans(4, random_state=42, n_init=10).fit_predict(X)
print(pd.crosstab(df.segment_name, k4).to_string())

print("\n2. WARD vs K-MEANS, 4,000 sample, 5 groups each (1.0 = identical, 0 = chance)")
pick = np.random.default_rng(1).choice(len(X), 4000, replace=False)
ward = fcluster(linkage(X[pick], "ward"), 5, "maxclust")
print(f"   adjusted Rand index: {adjusted_rand_score(df.segment.values[pick], ward):.2f}")

print("\n3. TOP 20% OF PRESCRIBERS UNDER THREE SCORES")
n = int((df.tier == "A").sum())
tier_a = df.index[df.tier == "A"]
scores = {"potential x gap (used)": df.target_score,
          "potential + gap": df.potential + df.gap,
          "volume only": df.potential}
rows = []
for name, score in scores.items():
    top = df.loc[tier_a] if "used" in name else df.loc[score.nlargest(n).index]
    rows.append({"score": name,
                 "same as Tier A": top.index.isin(tier_a).mean(),
                 "new-class share >= 50%": (top.newclass_share >= .5).mean(),
                 "specialist segment": (top.segment_name == "Specialist New-Class Adopters").sum(),
                 "opportunity $bn": top.opportunity_usd.sum() / 1e9})
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n4. SPEND AND OPPORTUNITY PER PAID PRESCRIBER")
t = df[df.engaged].groupby("tier").agg(paid=("tier", "size"), spend=("op_total_usd", "sum"),
                                       opportunity=("opportunity_usd", "sum"))
t["spend each"] = t.spend / t.paid
t["opportunity each"] = t.opportunity / t.paid
t["% paid"] = df.groupby("tier").engaged.mean() * 100
print(t.round(1).to_string())
