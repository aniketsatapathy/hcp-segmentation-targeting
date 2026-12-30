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
df=pd.read_csv(f"{DATA}/prescriber_segmented.csv")

NAMES={3:'Core High-Volume',2:'Mid-Volume Generalists',1:'Specialist New-Class Adopters',
       0:'Insulin-Intensive Managers',4:'Low-Volume Metformin-Only'}
df['segment_name']=df.segment.map(NAMES)

# ---------- TARGETING SCORE: potential x gap ----------
df['potential']=df.tot_claims.rank(pct=True)          # 0-1 volume percentile
df['share']=df.newclass_share                          # current share of target classes
df['gap']=1-df['share']                                # headroom
df['target_score']=df.potential*df.gap                 # multiplicative, not additive
df['decile']=pd.qcut(df.target_score.rank(method='first'),10,labels=range(10,0,-1)).astype(int)
df['tier']=np.select([df.decile<=2,df.decile<=5],['A','B'],default='C')

# ---------- SIZING ----------
nc_cpc = df.newclass_cost.sum()/max(df[['glp1_clms','sglt2_clms']].sum().sum(),1)
df['addressable_claims']=df.tot_claims*df.gap
df['opportunity_usd']=df.addressable_claims*nc_cpc
print(f"avg cost per new-class claim: ${nc_cpc:,.0f}")

tier=df.groupby('tier').agg(prescribers=('npi','size'),claims=('tot_claims','sum'),
     mean_share=('share','mean'),addressable=('addressable_claims','sum'),opp=('opportunity_usd','sum')).round(3)
tier['opp_bn']=(tier.opp/1e9).round(2)
print("\n=== PRIORITY TIERS ===")
print(tier[['prescribers','claims','mean_share','addressable','opp_bn']].to_string())

seg=df.groupby('segment_name').agg(prescribers=('npi','size'),claims=('tot_claims','sum'),
    share=('share','mean'),score=('target_score','mean'),opp=('opportunity_usd','sum'),
    tierA=('tier',lambda s:(s=='A').sum())).round(3)
seg['opp_bn']=(seg.opp/1e9).round(2); seg['pct_claims']=(100*seg.claims/seg.claims.sum()).round(1)
print("\n=== OPPORTUNITY BY SEGMENT ===")
print(seg[['prescribers','pct_claims','share','score','tierA','opp_bn']].sort_values('opp_bn',ascending=False).to_string())

# ---------- SALES FORCE SIZING ----------
CALLS_PER_REP=1600; FREQ={'A':12,'B':6,'C':0}
need=sum(tier.loc[t,'prescribers']*f for t,f in FREQ.items() if t in tier.index)
print(f"\n=== SALES FORCE ===")
print(f"  calls required/yr: {need:,.0f}  | capacity/rep: {CALLS_PER_REP}  | reps needed: {need/CALLS_PER_REP:,.0f}")
for t,f in FREQ.items():
    if t in tier.index: print(f"  Tier {t}: {tier.loc[t,'prescribers']:>7,.0f} prescribers x {f} calls = {tier.loc[t,'prescribers']*f:>10,.0f}")

# ---------- FIGURES ----------
fig,ax=plt.subplots(figsize=(7.2,4))
sm=df.groupby('segment_name').agg(x=('share','mean'),y=('tot_claims','median'),s=('npi','size'),o=('opportunity_usd','sum'))
ax.scatter(sm.x*100,sm.y,s=sm.s/60,c=[A,T,D,G,'#7FB3BD'],alpha=.85,edgecolors='white',linewidths=1.5)
for n,r in sm.iterrows(): ax.annotate(n,(r.x*100,r.y),fontsize=8,ha='center',va='bottom',xytext=(0,9),textcoords='offset points')
ax.set_xlabel('Mean new-class share (%)'); ax.set_ylabel('Median claims per prescriber')
ax.set_title('Five prescriber segments — volume vs new-class adoption',color=D,weight='bold'); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIGS}/f6_segments.png",bbox_inches='tight'); plt.close()

fig,ax=plt.subplots(figsize=(7.2,3.6))
dd=df.groupby('decile').opportunity_usd.sum()/1e9
ax.bar(dd.index.astype(str),dd.values,color=[A if int(i)<=2 else (T if int(i)<=5 else G) for i in dd.index])
ax.set_xlabel('Target decile (1 = highest priority)'); ax.set_ylabel('Addressable opportunity ($bn)')
ax.set_title('Opportunity concentrates in the top deciles',color=D,weight='bold')
plt.tight_layout(); plt.savefig(f"{FIGS}/f7_deciles.png",bbox_inches='tight'); plt.close()

df.to_csv(f"{DATA}/prescriber_targeted.csv",index=False)
tier.to_csv(f"{DATA}/tier_summary.csv"); seg.to_csv(f"{DATA}/segment_opportunity.csv")
df.nlargest(2000,'target_score')[['npi','specialty','state','segment_name','tot_claims','share','gap','target_score','decile','tier','opportunity_usd']].to_csv(f"{DATA}/top_2000_targets.csv",index=False)
print("\nsaved targeting outputs + top_2000_targets.csv")
