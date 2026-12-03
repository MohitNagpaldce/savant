import copy
import csv
import json
import math
import subprocess
import sys
import numpy as np
import pytest
from savant_bench import corpus as R,model as M
from savant_bench.cli import main

def test_import_without_data():
    assert M.growth_query('ivf',100,1000)==10
    assert 'SWEEP' not in vars(R)
    with pytest.raises(R.DataUnavailableError,match='reasonable request'):M.decompose_latency('sift1m','qdrant')

def test_help_needs_no_data(capsys):
    with pytest.raises(SystemExit) as exc:main(['--help'])
    assert exc.value.code==0
    assert 'reanalyze' in capsys.readouterr().out

def test_cli_missing_data(capsys):
    with pytest.raises(SystemExit) as exc:main(['validate'])
    assert exc.value.code==2
    assert 'mht.nagpal@gmail.com' in capsys.readouterr().err

def test_loader(loaded):
    assert len(R.SWEEP)==len(R.ENGINES)*len(R.STUDY_DATASETS)
    assert len(R.SWEEP['sift1m','qdrant'])==len(R.EF_SWEEP)
    assert R.data_path()==loaded.resolve()
    assert 'glove' not in R.PEAK_RAM_MB

def test_environment_loader(toy_data,monkeypatch):
    monkeypatch.setenv('SAVANT_DATA_DIR',str(toy_data))
    assert len(R.DATASETS)==len(R.STUDY_DATASETS)

def test_missing_input(tmp_path):
    with pytest.raises(R.DataUnavailableError,match='Missing external input'):R.load_data(tmp_path)

@pytest.mark.parametrize('column,value',[('p50_ms','nan'),('qps','-1'),('recall_at_10','1.2'),('p99_ms','0.001')])
def test_invalid_input(toy_data,column,value):
    path=toy_data/'corpus/ef_sweep.csv'
    rows=list(csv.DictReader(path.open()));rows[0][column]=value
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=R.HEADERS['ef_sweep.csv']);writer.writeheader();writer.writerows(rows)
    with pytest.raises(R.DataValidationError):R.load_data(toy_data)

def test_incomplete_sweep(toy_data):
    path=toy_data/'corpus/ef_sweep.csv';lines=path.read_text().splitlines();path.write_text('\n'.join(lines[:-1])+'\n')
    with pytest.raises(R.DataValidationError,match='Incomplete'):R.load_data(toy_data)

def test_atomic_load(loaded,tmp_path):
    before=copy.deepcopy(R.SWEEP)
    with pytest.raises(R.DataUnavailableError):R.load_data(tmp_path/'missing')
    assert R.SWEEP==before

def test_decomposition(loaded):
    alpha,beta=M.decompose_latency('sift1m','qdrant')
    assert np.isclose(alpha,1.25) and np.isclose(beta,0.04)

def test_clipping_is_independent(loaded):
    R.SWEEP['sift1m','qdrant']=[(0.5,100-e,1100,1) for e in R.EF_SWEEP]
    alpha,beta=M.decompose_latency('sift1m','qdrant')
    assert np.isclose(alpha,100) and beta==1e-5

def test_growth_protocol():
    assert M.growth_query('hnsw',100,10000)==math.log(10000)/math.log(100)
    assert M.growth_memory(8,16,100,1000)==20

@pytest.mark.parametrize('metric',['p50','qps','build','memory','conc50'])
def test_engine_holdout_invariance(loaded,metric):
    from savant_bench import reanalysis as A
    engine='qdrant'
    before=[M.savant_predict(metric,'sift1m','bigann10m',engine),A.peer_ratio(metric,'sift1m','bigann10m',engine,M.PAIRS),A.ridge(metric,'sift1m','bigann10m',engine,M.PAIRS)]
    for cal,target in M.PAIRS:
        R.SWEEP[target,engine]=[(rec,lat*9,tail*9,q/9) for rec,lat,tail,q in R.SWEEP[target,engine]]
        R.BUILD_S[target][engine]*=9
        R.PEAK_RAM_MB[target][engine]*=9
        R.CONCURRENCY[target,engine]=tuple(v/9 for v in R.CONCURRENCY[target,engine])
    after=[M.savant_predict(metric,'sift1m','bigann10m',engine),A.peer_ratio(metric,'sift1m','bigann10m',engine,M.PAIRS),A.ridge(metric,'sift1m','bigann10m',engine,M.PAIRS)]
    assert np.allclose(before,after)

def test_singleton_and_missing_input(loaded):
    for engine in ['pgvector','chroma']:assert M.loo_kappa('conc50','sift1m','bigann10m',engine)==1
    assert M.loo_kappa('build','sift1m','bigann10m','milvus')==1
    assert M.predict_memory('glove','deep10m','qdrant') is None

def test_released_qps_placement(loaded):
    alpha,beta=M.decompose_latency('sift1m','qdrant');g=M.growth_query('hnsw',R.DATASETS['sift1m']['n'],R.DATASETS['bigann10m']['n'])
    assert M.predict_qps('sift1m','bigann10m','qdrant',kappa=2)==1000/(alpha+beta*M.EF_ANCHOR*g*2)

def test_cli_prediction(loaded,capsys):
    main(['predict','--engine','qdrant','--metric','p50','--calibration','sift1m','--target','bigann10m','--no-target-peers'])
    result=json.loads(capsys.readouterr().out)
    assert result['prediction']>0 and result['peer_assisted'] is False

def test_common_support_and_pair_exclusion(loaded):
    from savant_bench import reanalysis as A
    df,_=A.make();methods=['SAVANT','B1_rank_persist','B2_linear','B3_power_law','B4_peer_ratio','B5_log_ridge']
    common=A.support(df,methods)
    assert common.groupby('method').size().nunique()==1
    train=[M.PAIRS[1]];before=A.original_transfer('p50','sift1m','bigann10m','qdrant',train)
    for engine in R.ENGINES:R.SWEEP['bigann10m',engine]=[(r,l*7,t*7,q/7) for r,l,t,q in R.SWEEP['bigann10m',engine]]
    assert np.isclose(A.original_transfer('p50','sift1m','bigann10m','qdrant',train),before)

def test_reanalysis_without_reference(loaded,tmp_path):
    from savant_bench import reanalysis as A
    A.OUT=tmp_path/'results';A.main()
    manifest=json.loads((A.OUT/'run_manifest.json').read_text())
    assert manifest['original_prediction_rows'] is None
    assert manifest['max_absolute_rounding_difference'] is None
    assert (A.OUT/'revised_comparison.pdf').exists()
