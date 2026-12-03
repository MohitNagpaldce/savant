"""Integrity and exclusion tests; not tests of original measurement acquisition."""
import copy,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from savant_bench import reanalysis as A
R,M=A.R,A.M

def mutate_targets(engines,datasets):
 for ds in datasets:
  for e in engines:
   if (ds,e) in R.SWEEP:
    R.SWEEP[(ds,e)]=[(r[0],r[1]*7,r[2]*7,r[3]/7) for r in R.SWEEP[(ds,e)]]
   if e in R.BUILD_S.get(ds,{}):R.BUILD_S[ds][e]*=7
   if e in R.PEAK_RAM_MB.get(ds,{}):R.PEAK_RAM_MB[ds][e]*=7
   if (ds,e) in R.CONCURRENCY:R.CONCURRENCY[(ds,e)]=tuple(x/7 for x in R.CONCURRENCY[(ds,e)])

def restore(snapshot):
 for k,v in snapshot.items():setattr(R,k,copy.deepcopy(v))
def main():
 R.require_data()
 snapshot={k:copy.deepcopy(getattr(R,k)) for k in ['SWEEP','BUILD_S','PEAK_RAM_MB','CONCURRENCY']}
 checks=0
 for c,t in M.PAIRS:
  for metric in A.METRICS:
   for e in R.ENGINES:
    funcs=[lambda:M.savant_predict(metric,c,t,e),lambda:A.peer_ratio(metric,c,t,e,M.PAIRS),lambda:A.ridge(metric,c,t,e,M.PAIRS)]
    expected=[f() for f in funcs]
    mutate_targets([e],[tt for cc,tt in M.PAIRS])
    got=[f() for f in funcs]
    for b,a in zip(expected,got):
     assert (b is None and a is None) or np.isclose(a,b),('self-outcome leakage',metric,c,t,e,b,a)
     checks+=1
    restore(snapshot)
 for c,t in M.PAIRS:
  train=[p for p in M.PAIRS if p!=(c,t)]
  expected={(m,e):A.original_transfer(m,c,t,e,train) for m in A.METRICS for e in R.ENGINES}
  mutate_targets(R.ENGINES,[t])
  for (m,e),b in expected.items():
   a=A.original_transfer(m,c,t,e,train)
   assert (b is None and a is None) or np.isclose(a,b),('pair outcome leakage',m,e)
   checks+=1
  restore(snapshot)
 d=pd.read_csv(A.OUT/'all_predictions.csv');s=d[d.method=='SAVANT'];expected=sum(M.savant_predict(m,c,t,e) is not None and M._observed(m,t,e) is not None for c,t in M.PAIRS for m in A.METRICS for e in R.ENGINES);assert s.predicted.notna().sum()==expected
 common=A.support(d,['SAVANT','B1_rank_persist','B2_linear','B3_power_law','B4_peer_ratio','B5_log_ridge']);assert common.groupby('method').size().nunique()==1
 assert len(common[['metric','pair','engine']].drop_duplicates())*common.method.nunique()==len(common)
 for e in ['pgvector','chroma']:assert M.loo_kappa('conc50',*M.PAIRS[0],e)==1
 assert M.loo_kappa('build',*M.PAIRS[0],'milvus')==1
 accuracy=sum(M.savant_predicts_floor(c,t,e)==M.reaches_floor_observed(t,e) for c,t in M.PAIRS for e in R.ENGINES)
 total=len(M.PAIRS)*len(R.ENGINES);assert 0<=accuracy<=total
 print(f'{checks} exclusion invariance checks passed; balanced common support and singleton fallbacks verified; recall decisions {accuracy}/{total}. No fixed empirical result anchor is bundled.')
if __name__=='__main__':main()
