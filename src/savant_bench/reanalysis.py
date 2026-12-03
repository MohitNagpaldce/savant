#!/usr/bin/env python3
"""Reanalysis of supplied aggregate corpus. No vector-engine experiments.
Run: savant-bench reanalyze --data-dir /private/path --output /private/results
Original predictor is preserved unchanged; new models are explicitly labelled.
"""
from pathlib import Path
import sys,json,hashlib,platform
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent

from savant_bench import corpus as R,model as M
OUT=Path('results')
METRICS=['p50','qps','build','memory','conc50']

def eligible(metric,engine,train_pairs):
    return [(c,t,o,M._raw_predict(metric,c,t,o),M._observed(metric,t,o)) for c,t in train_pairs for o in R.ENGINES if o!=engine and M._group_of(metric,o)==M._group_of(metric,engine) and M._raw_predict(metric,c,t,o) is not None and M._observed(metric,t,o) is not None]
def kappa(metric,e,train):
    ps=eligible(metric,e,train)
    return float(np.exp(np.mean([np.log(obs/raw) for c,t,o,raw,obs in ps]))) if ps else 1.
def original_transfer(metric,c,t,e,train):
    # Exact original correction placement, but correction trained only on supplied folds.
    k=kappa(metric,e,train)
    if metric in ['p50','qps']:
        lat=M.predict_p50(c,t,e,kappa=k)
        return lat if metric=='p50' else 1000./lat
    if metric=='build':return M.predict_build(c,t,e,kappa=k)
    if metric=='memory':return M.predict_memory(c,t,e,kappa=k)
    return M.predict_conc50(c,t,e,eta=k)
def metric_consistent(metric,c,t,e,train):
    # Sensitivity only: apply correction in its own metric's output space.
    raw=M._raw_predict(metric,c,t,e)
    return None if raw is None else raw*kappa(metric,e,train)
def base(metric,c,e):
    return M._observed(metric,c,e)
def peer_ratio(metric,c,t,e,train):
    b=base(metric,c,e)
    if b is None:return None
    ratios=[]
    for cc,tt,o,raw,obs in eligible(metric,e,train):
        bb=base(metric,cc,o)
        if bb is not None:ratios.append(obs/bb)
    return b*float(np.exp(np.mean(np.log(ratios)))) if ratios else M._raw_predict(metric,c,t,e)
def features(metric,c,t,e):
    b=base(metric,c,e);dc,dt=R.DATASETS[c],R.DATASETS[t]
    return np.array([np.log(b),np.log(dt['n']/dc['n']),np.log(dt['dim']/dc['dim']),np.log(dt['vcpus']/dc['vcpus'])])
def ridge(metric,c,t,e,train):
    b=base(metric,c,e)
    if b is None:return None
    peers=[(cc,tt,o,obs) for cc,tt,o,raw,obs in eligible(metric,e,train) if base(metric,cc,o) is not None]
    if len(peers)<2:return peer_ratio(metric,c,t,e,train)
    X=np.array([features(metric,cc,tt,o) for cc,tt,o,obs in peers]);y=np.array([np.log(obs/base(metric,cc,o)) for cc,tt,o,obs in peers])
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-10]=1.;Z=(X-mu)/sd
    # Fixed ridge penalty 1; no test-set or hyperparameter tuning. Intercept unpenalized.
    coef=np.linalg.solve(Z.T@Z+np.eye(Z.shape[1]),Z.T@(y-y.mean()))
    return b*float(np.exp(y.mean()+((features(metric,c,t,e)-mu)/sd)@coef))
def make():
    rows=[];peers=[]
    for c,t in M.PAIRS:
      for metric in METRICS:
       for e in R.ENGINES:
        obs=M._observed(metric,t,e)
        if obs is None:continue
        other=[x for x in M.PAIRS if x!=(c,t)]
        vals={'SAVANT':M.savant_predict(metric,c,t,e),
          'B1_rank_persist':M.baseline_predict('B1_rank_persist',metric,c,t,e),
          'B2_linear':M.baseline_predict('B2_linear',metric,c,t,e),
          'B3_power_law':M.baseline_predict('B3_power_law',metric,c,t,e),
          'B4_peer_ratio':peer_ratio(metric,c,t,e,M.PAIRS),
          'B5_log_ridge':ridge(metric,c,t,e,M.PAIRS),
          'No_target_peer':M.savant_predict(metric,c,t,e,use_loo=False),
          'Pair_holdout':original_transfer(metric,c,t,e,other),
          'Metric_consistent_S3':metric_consistent(metric,c,t,e,M.PAIRS)}
        for method,pred in vals.items():
         rows.append(dict(method=method,metric=metric,pair=c+'->'+t,engine=e,predicted=pred,observed=obs,abs_log_error=np.nan if pred is None else abs(np.log(pred/obs))))
        for mode,train in [('within_environment',M.PAIRS),('pair_holdout',other)]:
         ps=eligible(metric,e,train)
         peers.append(dict(mode=mode,metric=metric,pair=c+'->'+t,engine=e,group=M._group_of(metric,e),peer_engines=len(set(x[2] for x in ps)),peer_observations=len(ps),fallback=int(not ps),correction=kappa(metric,e,train)))
    return pd.DataFrame(rows),pd.DataFrame(peers)
def support(df,methods):
    valid=df[df.method.isin(methods)&df.predicted.notna()]
    keys=['metric','pair','engine'];n=valid.groupby(keys).method.nunique();ks=n[n==len(methods)].reset_index()[keys]
    return valid.merge(ks,on=keys)
def summarize(df):
    rows=[]
    for dim in ['overall','metric','engine','pair']:
      groups=df.groupby('method') if dim=='overall' else df.groupby(['method',dim])
      for key,x in groups:
       method=key if isinstance(key,str) else key[0];g='all' if dim=='overall' else key[1];f=np.exp(x.abs_log_error.to_numpy())
       rows.append(dict(dimension=dim,group=g,method=method,n=len(x),geomean_factor=np.exp(x.abs_log_error.mean()),median_factor=np.median(f),p90_factor=np.quantile(f,.9),p95_factor=np.quantile(f,.95),max_factor=f.max()))
    return pd.DataFrame(rows)
def ranks(common):
    rows=[]
    for (method,metric,pair),g in common.groupby(['method','metric','pair']):
        d=1 if metric in ['p50','build','memory'] else -1
        ob=g.observed.to_numpy()*d;pr=g.predicted.to_numpy()*d
        ow=set(g.loc[np.isclose(ob,ob.min(),rtol=1e-9,atol=1e-10),'engine']);pw=set(g.loc[np.isclose(pr,pr.min(),rtol=1e-9,atol=1e-10),'engine'])
        rows.append(dict(method=method,metric=metric,pair=pair,engines=len(g),tau_b=kendalltau(ob,pr).statistic,correct=int(bool(ow&pw)),observed_winners=';'.join(sorted(ow)),predicted_winners=';'.join(sorted(pw))))
    return pd.DataFrame(rows)
def bootstrap(common):
    piv=common.pivot(index=['engine','pair','metric'],columns='method',values='abs_log_error');rng=np.random.default_rng(4613790);rows=[]
    engines=sorted(piv.index.get_level_values('engine').unique())
    for m in piv.columns:
      if m=='SAVANT':continue
      d=piv[m]-piv.SAVANT
      # Resample whole engine clusters; preserve all their paired cells, cell-weighted statistic.
      sums=np.array([d.xs(e,level='engine').sum() for e in engines]);ns=np.array([len(d.xs(e,level='engine')) for e in engines]);idx=rng.integers(len(engines),size=(20000,len(engines)))
      samples=sums[idx].sum(1)/ns[idx].sum(1)
      rows.append(dict(baseline=m,n=len(d),clusters=len(engines),mean_log_reduction=d.mean(),ci_low=np.quantile(samples,.025),ci_high=np.quantile(samples,.975),engine_loo_min=min(d.drop(e,level='engine').mean() for e in engines),engine_loo_max=max(d.drop(e,level='engine').mean() for e in engines)))
    return pd.DataFrame(rows)
def main():
    R.require_data()
    OUT.mkdir(exist_ok=True,parents=True)
    df,peers=make();df.to_csv(OUT/'all_predictions.csv',index=False);peers.to_csv(OUT/'peer_audit.csv',index=False)
    primary=['SAVANT','B1_rank_persist','B2_linear','B3_power_law','B4_peer_ratio','B5_log_ridge']
    common=support(df,primary);common.to_csv(OUT/'common_predictions.csv',index=False)
    summaries=summarize(common);summaries.to_csv(OUT/'common_error_summary.csv',index=False)
    summarize(df.dropna(subset=['predicted'])).to_csv(OUT/'all_support_summary.csv',index=False)
    comparisons=support(df,['SAVANT','No_target_peer','Pair_holdout','Metric_consistent_S3']);summarize(comparisons).to_csv(OUT/'transfer_sensitivity.csv',index=False)
    rank=ranks(common);rank.to_csv(OUT/'ranking_detail.csv',index=False)
    rank.groupby('method').agg(rankings=('correct','size'),correct=('correct','sum'),mean_tau=('tau_b','mean')).reset_index().to_csv(OUT/'ranking_summary.csv',index=False)
    boot=bootstrap(common);boot.to_csv(OUT/'cluster_sensitivity.csv',index=False)
    # Fit diagnostics and exact coverage
    fits=[]
    for c,t in M.PAIRS:
      for e in R.ENGINES:
        x=np.array(R.EF_SWEEP);y=np.array([r[1] for r in R.SWEEP[(c,e)]]);raw=np.linalg.lstsq(np.c_[np.ones(len(x)),x],y,rcond=None)[0];a,b=M.decompose_latency(c,e);ss=((y-y.mean())**2).sum();r2=None if ss<1e-15 else 1-((y-(a+b*x))**2).sum()/ss
        fits.append(dict(dataset=c,engine=e,raw_alpha=raw[0],raw_beta=raw[1],clipped_alpha=a,clipped_beta=b,r_squared=r2,flat=int(ss<1e-15)))
    pd.DataFrame(fits).to_csv(OUT/'fit_diagnostics.csv',index=False)
    s=df[(df.method=='SAVANT')&df.predicted.notna()];b=df[(df.method=='B1_rank_persist')&df.predicted.notna()];extra=s.merge(b[['metric','pair','engine']],on=['metric','pair','engine'],how='left',indicator=True);extra=extra[extra._merge=='left_only'].drop(columns='_merge');extra.to_csv(OUT/'extra_coverage.csv',index=False)
    # Read-back replication of the original prediction CSV.
    release_path=R.data_path()/'predictions'/'prediction_cells.csv'
    maxdiff=None; release_rows=None
    if release_path.is_file():
        released=pd.read_csv(release_path)
        keys=['method','metric','pair','engine']
        original=df[df.method.isin(['SAVANT','B1_rank_persist','B2_linear','B3_power_law']) & df.predicted.notna()]
        check=released.merge(original,on=keys,suffixes=('_release','_recomputed'),how='outer',indicator=True,validate='one_to_one')
        if not (check['_merge']=='both').all():raise ValueError('Reference prediction coverage does not match recomputation')
        maxdiff=float(np.max(np.abs(check.predicted_release-check.predicted_recomputed)))
        if maxdiff>5e-6 or not np.allclose(check.observed_release,check.observed_recomputed,rtol=0,atol=5e-6):raise ValueError('Reference prediction values differ from recomputation')
        release_rows=len(released)
    # Diagnostic cost only; recall/SLA not verified for concurrency.
    cc=[]
    for (ds,e),triple in R.CONCURRENCY.items():
      if ds not in ['bigann10m','deep10m']:continue
      cc.append(dict(dataset=ds,engine=e,qps_50=triple[2],usd_per_million_fixed_ef64=1e6*R.DATASETS[ds]['usd_hr']/(3600*triple[2]),recall_sla_verified=False))
    pd.DataFrame(cc).to_csv(OUT/'concurrency_cost_diagnostic.csv',index=False)
    # Reproducible revised figures on common support.
    names={'SAVANT':'SAVANT','B1_rank_persist':'Persistence','B2_linear':'Linear','B3_power_law':'Power law','B4_peer_ratio':'Peer ratio','B5_log_ridge':'Log ridge'}
    fig,ax=plt.subplots(figsize=(8,3.5));q=summaries[summaries.dimension=='overall'].set_index('method').loc[primary];ax.bar([names[x] for x in primary],q.geomean_factor,color=['#176b78']+['#8b9faa']*5);ax.set_ylabel('Geometric-mean error factor');ax.set_ylim(0,max(q.geomean_factor)*1.18)
    for i,v in enumerate(q.geomean_factor):ax.text(i,v+.04,f'{v:.2f}',ha='center')
    fig.tight_layout();fig.savefig(OUT/'revised_comparison.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.4));tmp=boot.set_index('baseline').loc[primary[1:]];ax.errorbar(tmp.mean_log_reduction,np.arange(len(tmp)),xerr=np.vstack([tmp.mean_log_reduction-tmp.ci_low,tmp.ci_high-tmp.mean_log_reduction]),fmt='o',color='#176b78');ax.set_yticks(np.arange(len(tmp)),[names[x] for x in tmp.index]);ax.axvline(0,color='gray',ls='--');ax.set_xlabel('Paired absolute-log-error reduction (positive favors SAVANT)');fig.tight_layout();fig.savefig(OUT/'revised_cluster.pdf');plt.close(fig)
    report={'original_prediction_rows':release_rows,'max_absolute_rounding_difference':maxdiff,'common_cells':len(common[common.method=='SAVANT']),'seed':4613790,'bootstrap_replicates':20000,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'no_new_engine_runs':True}
    (OUT/'run_manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));print(summaries[summaries.dimension=='overall'].to_string(index=False));print(boot.to_string(index=False));print(pd.read_csv(OUT/'ranking_summary.csv').to_string(index=False))
if __name__=='__main__':main()
