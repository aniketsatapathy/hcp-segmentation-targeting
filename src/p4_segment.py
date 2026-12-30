import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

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

plt.rcParams.update({'figure.dpi':130,'font.size':9})
T='#0B6E7F'; A='#E8833A'; D='#102A43'; G='#9AA7AD'
rng=np.random.default_rng(42)

df=pd.read_csv(f"{DATA}/prescriber_features.csv")
# behavioural ratios + ONE log volume measure (avoid feeding raw counts AND their ratios)
FEATS=['log_tot_claims','newclass_share','insulin_share','biguanide_share','cost_per_claim','n_drugs','claims_per_bene']
X=StandardScaler().fit_transform(df[FEATS])
print("modelling matrix:",X.shape)

# ---- choose k ----
samp=rng.choice(len(X),25000,replace=False)
rows=[]
for k in range(2,9):
    km=KMeans(k,random_state=42,n_init=10).fit(X)
    sil=silhouette_score(X[samp],km.labels_[samp])
    rows.append({'k':k,'wcss':km.inertia_,'silhouette':round(sil,4)})
    print(f"  k={k}  wcss={km.inertia_:12,.0f}  silhouette={sil:.4f}")
sel=pd.DataFrame(rows); sel.to_csv(f"{DATA}/k_selection.csv",index=False)

fig,ax=plt.subplots(1,2,figsize=(10,3.4))
ax[0].plot(sel.k,sel.wcss,marker='o',color=T); ax[0].set_title('Elbow (WCSS)',color=D,weight='bold'); ax[0].set_xlabel('k'); ax[0].grid(alpha=.3)
ax[1].plot(sel.k,sel.silhouette,marker='o',color=A); ax[1].set_title('Silhouette',color=D,weight='bold'); ax[1].set_xlabel('k'); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIGS}/f4_k_selection.png",bbox_inches='tight'); plt.close()

# ---- hierarchical comparison on a sample (agreement is measured in checks.py) ----
hs=rng.choice(len(X),4000,replace=False)
Z=linkage(X[hs],method='ward')
fig,ax=plt.subplots(figsize=(7,3.4))
dendrogram(Z,truncate_mode='lastp',p=25,no_labels=True,ax=ax,color_threshold=None)
ax.set_title('Hierarchical (Ward) structure — 4,000 prescriber sample',color=D,weight='bold')
plt.tight_layout(); plt.savefig(f"{FIGS}/f5_dendrogram.png",bbox_inches='tight'); plt.close()
for k in [4,5,6]:
    print(f"  ward k={k} sizes:", np.bincount(fcluster(Z,k,criterion='maxclust'))[1:])

# ---- final model ----
K=5
km=KMeans(K,random_state=42,n_init=10).fit(X)
df['segment']=km.labels_
prof=df.groupby('segment').agg(
    prescribers=('npi','size'), med_claims=('tot_claims','median'), tot_claims=('tot_claims','sum'),
    newclass=('newclass_share','mean'), insulin=('insulin_share','mean'), biguanide=('biguanide_share','mean'),
    cpc=('cost_per_claim','mean'), n_drugs=('n_drugs','mean'), cost=('tot_cost','sum')).round(3)
prof['pct_claims']=(100*prof.tot_claims/prof.tot_claims.sum()).round(1)
prof['top_specialty']=df.groupby('segment').specialty.agg(lambda s:s.value_counts().index[0])
print("\n=== SEGMENT PROFILE (k=5) ===")
print(prof.to_string())
df.to_csv(f"{DATA}/prescriber_segmented.csv",index=False)
prof.to_csv(f"{DATA}/segment_profile.csv")
