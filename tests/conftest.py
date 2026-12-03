"""Generate toy inputs at runtime; no study measurements or CSVs are shipped."""
import csv
from pathlib import Path
import pytest
from savant_bench import corpus as R

@pytest.fixture(autouse=True)
def reset_external_data(monkeypatch):
    monkeypatch.delenv('SAVANT_DATA_DIR',raising=False)
    R.reset()
    yield
    R.reset()

@pytest.fixture
def toy_data(tmp_path):
    root=tmp_path/'toy-data';folder=root/'corpus';folder.mkdir(parents=True)
    rows={name:[] for name in R.HEADERS}
    for j,ds in enumerate(R.STUDY_DATASETS):
        n=1000*(j+1)
        rows['datasets.csv'].append([ds,n,8,'L2' if ds in ['sift1m','bigann10m'] else 'cosine','synthetic-host',2,0.2])
        for i,eng in enumerate(R.ENGINES):
            for effort in R.EF_SWEEP:
                p50=1.25+0.04*effort+0.15*i+0.1*j
                rows['ef_sweep.csv'].append([ds,eng,effort,min(0.99,0.7+effort/2000),p50,p50*1.4,1000/p50])
            rows['build_times.csv'].append([ds,eng,40*(i+1)*(j+1)])
            if ds!='glove':rows['peak_memory.csv'].append([ds,eng,500*(i+1)*(j+1)])
            if ds!='glove':rows['concurrency.csv'].append([ds,eng,100*(i+1),150*(i+1),175*(i+1)])
            for floor in ['0.90','0.95']:rows['qps_at_recall.csv'].append([ds,eng,floor,100*(i+1)])
            rows['filtered_search.csv'].append([ds,eng,0.8,15*(i+1)])
            rows['disk_size.csv'].append([eng,ds,250*(i+1)])
    for name,header in R.HEADERS.items():
        with (folder/name).open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows[name])
    return root

@pytest.fixture
def loaded(toy_data):
    R.load_data(toy_data)
    return toy_data
