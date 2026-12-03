"""Validated external CSV loader. No benchmark observations are embedded."""
from __future__ import annotations
import csv
import json
import math
import os
from pathlib import Path

CONTACT = 'mht.nagpal@gmail.com'
ENGINES = ['qdrant', 'weaviate', 'milvus', 'pgvector', 'chroma', 'lancedb', 'faiss']
ENGINE_LABEL = dict(zip(ENGINES, ['Qdrant', 'Weaviate', 'Milvus', 'pgvector', 'Chroma', 'LanceDB', 'FAISS']))
EF_SWEEP = [16, 32, 64, 128, 256]  # Protocol settings, not observed results.
STUDY_DATASETS = ['sift1m', 'glove', 'bigann10m', 'deep10m']
HEADERS = {
 'datasets.csv': ['dataset','vectors','dim','metric','machine','vcpus','usd_per_hour'],
 'ef_sweep.csv': ['dataset','engine','ef_search','recall_at_10','p50_ms','p99_ms','qps'],
 'build_times.csv': ['dataset','engine','build_seconds'],
 'peak_memory.csv': ['dataset','engine','peak_rss_mb'],
 'concurrency.csv': ['dataset','engine','qps_1_client','qps_10_clients','qps_50_clients'],
 'qps_at_recall.csv': ['dataset','engine','recall_floor','best_qps'],
 'filtered_search.csv': ['dataset','engine','recall_at_10','p50_ms'],
 'disk_size.csv': ['engine','dataset','size_mb'],
}
_FIELDS = {'DATASETS','SWEEP','BUILD_S','PEAK_RAM_MB','CONCURRENCY','QPS_AT_090','QPS_AT_095','FILTERED','DISK_MB','FAILURE_MODES'}
_loaded = None

class DataUnavailableError(RuntimeError):
    """Data were not supplied; request them from the corresponding author."""

class DataValidationError(ValueError):
    """An external file does not match the published aggregate-data schema."""

def reset():
    global _loaded
    for name in _FIELDS:
        globals().pop(name, None)
    _loaded = None

def data_path():
    if _loaded is None:
        require_data()
    return _loaded

def require_data():
    if _loaded is None:
        value = os.environ.get('SAVANT_DATA_DIR')
        if not value:
            raise DataUnavailableError('No data are bundled. Data are available from the corresponding author upon reasonable request: '+CONTACT+'. Set SAVANT_DATA_DIR or pass --data-dir after receiving the aggregate files.')
        load_data(value)
    return _loaded

def __getattr__(name):
    if name in _FIELDS:
        require_data()
        return globals()[name]
    raise AttributeError(name)

def _number(value, label, *, integer=False, zero=False, recall=False):
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f'{label}: expected a number') from exc
    if not math.isfinite(out) or (out < 0 if zero else out <= 0):
        raise DataValidationError(f'{label}: invalid finite nonnegative/positive value')
    if integer and out != int(out):
        raise DataValidationError(f'{label}: expected an integer')
    if recall and not 0 <= out <= 1:
        raise DataValidationError(f'{label}: recall must be in [0,1]')
    return int(out) if integer else out

def load_data(directory):
    """Validate then atomically install an externally supplied study corpus.

    `directory` contains corpus/*.csv and optional predictions/*.csv.
    No pickle, Python data module, remote URL, or executable input is loaded.
    Failed validation leaves a previously loaded corpus unchanged.
    """
    global _loaded
    root = Path(directory).expanduser().resolve()
    tables = {}
    for filename, header in HEADERS.items():
        path = root/'corpus'/filename
        if not path.is_file():
            raise DataUnavailableError(f'Missing external input {path}. Request aggregate data from {CONTACT}; do not substitute invented study results.')
        with path.open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != header:
                raise DataValidationError(f'{filename}: expected columns {header}')
            tables[filename] = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in tables[filename]):
            raise DataValidationError(f'{filename}: ragged row')
    state = {name:{} for name in _FIELDS}
    for row in tables['datasets.csv']:
        ds = row['dataset']
        if ds in state['DATASETS'] or ds not in STUDY_DATASETS:
            raise DataValidationError('Unknown/duplicate study dataset ID')
        if row['metric'] not in ['L2','cosine']:
            raise DataValidationError('Unsupported metric')
        state['DATASETS'][ds] = dict(n=_number(row['vectors'],'vectors',integer=True),dim=_number(row['dim'],'dim',integer=True),metric=row['metric'],machine=row['machine'],vcpus=_number(row['vcpus'],'vcpus',integer=True),usd_hr=_number(row['usd_per_hour'],'usd_per_hour',zero=True))
    if any(meta['n']<=1 for meta in state['DATASETS'].values()):raise DataValidationError('Corpus sizes must exceed one for logarithmic growth')
    if set(state['DATASETS']) != set(STUDY_DATASETS):
        raise DataValidationError('The study analysis requires all four dataset metadata records')
    def key(row):
        if row['dataset'] not in state['DATASETS'] or row['engine'] not in ENGINES:
            raise DataValidationError('Unknown dataset/engine identifier')
        return row['dataset'],row['engine']
    sweeps = {}
    for row in tables['ef_sweep.csv']:
        k = key(row); ef = _number(row['ef_search'],'ef_search',integer=True)
        if ef not in EF_SWEEP or (k,ef) in sweeps:
            raise DataValidationError('Invalid/duplicate search-effort cell')
        vals = (_number(row['recall_at_10'],'recall',zero=True,recall=True),_number(row['p50_ms'],'p50'),_number(row['p99_ms'],'p99'),_number(row['qps'],'qps'))
        if vals[1] > vals[2]:raise DataValidationError('p99 must not be smaller than p50')
        sweeps[k,ef] = vals
    for ds in STUDY_DATASETS:
        for eng in ENGINES:
            if any(((ds,eng),ef) not in sweeps for ef in EF_SWEEP):
                raise DataValidationError('Incomplete study sweep coverage')
            state['SWEEP'][ds,eng] = [sweeps[(ds,eng),ef] for ef in EF_SWEEP]
    for filename,name,column in [('build_times.csv','BUILD_S','build_seconds'),('peak_memory.csv','PEAK_RAM_MB','peak_rss_mb')]:
        seen = set()
        for row in tables[filename]:
            ds,eng = key(row)
            if (ds,eng) in seen:raise DataValidationError('Duplicate metric cell')
            seen.add((ds,eng));state[name].setdefault(ds,{})[eng] = _number(row[column],column)
    if any(eng not in state['BUILD_S'].get(ds,{}) for ds in STUDY_DATASETS for eng in ENGINES):
        raise DataValidationError('Build-time coverage is incomplete')
    for row in tables['concurrency.csv']:
        k = key(row)
        if k in state['CONCURRENCY']:raise DataValidationError('Duplicate concurrency cell')
        state['CONCURRENCY'][k] = tuple(_number(row[c],c) for c in HEADERS['concurrency.csv'][2:])
    seen = set()
    for row in tables['qps_at_recall.csv']:
        ds,eng = key(row); floor = row['recall_floor']
        if floor not in ['0.90','0.95'] or (ds,eng,floor) in seen:raise DataValidationError('Invalid/duplicate recall-floor cell')
        seen.add((ds,eng,floor));name = 'QPS_AT_090' if floor=='0.90' else 'QPS_AT_095'
        value = None if row['best_qps']=='never_reached' else _number(row['best_qps'],'best_qps')
        state[name].setdefault(ds,{})[eng] = value
    for row in tables['filtered_search.csv']:
        k = key(row)
        if k in state['FILTERED']:raise DataValidationError('Duplicate filtered cell')
        state['FILTERED'][k] = (_number(row['recall_at_10'],'filtered recall',zero=True,recall=True),_number(row['p50_ms'],'filtered p50'))
    for row in tables['disk_size.csv']:
        ds,eng = key(row)
        if ds in state['DISK_MB'].get(eng,{}):raise DataValidationError('Duplicate disk cell')
        state['DISK_MB'].setdefault(eng,{})[ds] = _number(row['size_mb'],'size_mb')
    failure_file = root/'corpus/failure_modes.json'
    if failure_file.exists():
        try:state['FAILURE_MODES'] = json.loads(failure_file.read_text())
        except json.JSONDecodeError as exc:raise DataValidationError('Invalid failure_modes.json') from exc
        if not isinstance(state['FAILURE_MODES'],dict):raise DataValidationError('failure_modes.json must contain an object')
    globals().update(state)
    _loaded = root
    return root
