import pandas as pd, numpy as np, matplotlib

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

matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi':130,'font.size':9})
T='#0B6E7F'; A='#E8833A'; D='#102A43'; G='#9AA7AD'

df=pd.read_csv(f"{DATA}/prescriber_raw.csv")
print("loaded:", df.shape)

# ---------- class mix ----------
cls_cols=['glp1_clms','sglt2_clms','dpp4_clms','insulin_clms','biguanide_clms','su_clms','other_clms']
mix=df[cls_cols].sum().sort_values(ascending=False)
print("\n=== CLASS MIX (claims) ===")
for k,v in mix.items(): print(f"  {k:16} {v:14,.0f}  {100*v/mix.sum():5.1f}%")

# ---------- feature engineering ----------
df['tot_benes']=df['tot_benes'].fillna(0)
df['newclass_clms']=df.glp1_clms+df.sglt2_clms
df['branded_clms']=df.glp1_clms+df.sglt2_clms+df.dpp4_clms
for c,n in [('newclass','newclass_clms'),('branded','branded_clms'),('insulin','insulin_clms'),
            ('glp1','glp1_clms'),('sglt2','sglt2_clms'),('biguanide','biguanide_clms')]:
    df[f'{c}_share']=np.where(df.tot_claims>0, df[n]/df.tot_claims, 0)
df['cost_per_claim']=np.where(df.tot_claims>0, df.tot_cost/df.tot_claims, 0)
df['claims_per_bene']=np.where(df.tot_benes>0, df.tot_claims/df.tot_benes, np.nan)

# ---------- volume threshold ----------
MIN=20
before=len(df); mdl=df[df.tot_claims>=MIN].copy(); after=len(mdl)
print(f"\n=== VOLUME THRESHOLD (>= {MIN} claims) ===")
print(f"  prescribers: {before:,} -> {after:,} ({100*after/before:.1f}% kept)")
print(f"  claims retained: {mdl.tot_claims.sum():,.0f} of {df.tot_claims.sum():,.0f} ({100*mdl.tot_claims.sum()/df.tot_claims.sum():.1f}%)")
mdl['claims_per_bene']=mdl['claims_per_bene'].fillna(mdl['claims_per_bene'].median())

# log transforms (skew fix)
print("\n=== SKEW BEFORE/AFTER LOG ===")
for c in ['tot_claims','tot_cost','cost_per_claim']:
    mdl['log_'+c]=np.log1p(mdl[c])
    print(f"  {c:15} raw skew {mdl[c].skew():7.2f} -> log {mdl['log_'+c].skew():6.2f}")

# ---------- EDA ----------
print("\n=== PARETO ===")
s=mdl.sort_values('tot_claims',ascending=False)
cum=s.tot_claims.cumsum()/s.tot_claims.sum()
for p in [0.1,0.2,0.3,0.5]:
    k=int(p*len(s)); print(f"  top {p*100:4.0f}% of prescribers -> {100*cum.iloc[k-1]:.1f}% of claims")

print("\n=== TOP SPECIALTIES ===")
sp=mdl.groupby('specialty').agg(n=('npi','size'),clms=('tot_claims','sum'),nc=('newclass_share','mean')).sort_values('clms',ascending=False).head(8)
sp['pct_clms']=100*sp.clms/mdl.tot_claims.sum()
print(sp.round(3).to_string())

# fig 1: class mix
fig,ax=plt.subplots(figsize=(7,3.6))
lbl=[c.replace('_clms','').upper() for c in mix.index]
ax.bar(lbl,mix.values/1e6,color=[A if l in('GLP1','SGLT2') else T for l in lbl])
ax.set_ylabel('Claims (millions)'); ax.set_title('Diabetes market by drug class — Medicare Part D 2024',color=D,weight='bold')
plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(f"{FIGS}/f1_class_mix.png",bbox_inches='tight'); plt.close()

# fig 2: pareto
fig,ax=plt.subplots(figsize=(7,3.6))
x=np.arange(1,len(s)+1)/len(s)*100
ax.plot(x,cum.values*100,color=T,lw=2.2); ax.axvline(20,ls='--',color=G); ax.axhline(cum.iloc[int(.2*len(s))-1]*100,ls='--',color=G)
ax.set_xlabel('% of prescribers (ranked by volume)'); ax.set_ylabel('% of total claims')
ax.set_title('Prescriber concentration',color=D,weight='bold'); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIGS}/f2_pareto.png",bbox_inches='tight'); plt.close()

# fig 3: new-class adoption distribution
fig,ax=plt.subplots(figsize=(7,3.6))
ax.hist(mdl.newclass_share,bins=50,color=T)
ax.set_xlabel('Share of claims in GLP-1 / SGLT2 classes'); ax.set_ylabel('Prescribers')
ax.set_title('Adoption of newer classes varies widely',color=D,weight='bold')
plt.tight_layout(); plt.savefig(f"{FIGS}/f3_adoption.png",bbox_inches='tight'); plt.close()

mdl.to_csv(f"{DATA}/prescriber_features.csv",index=False)
print(f"\nsaved data/prescriber_features.csv  {mdl.shape}")
