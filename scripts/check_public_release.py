"""Fail if distribution sources contain data-bearing files or legacy embedded corpus."""
from pathlib import Path
import ast
import sys
ROOT=Path(__file__).resolve().parent.parent
FORBIDDEN={'.csv','.tsv','.parquet','.feather','.npy','.npz','.fvecs','.ivecs','.bvecs','.pkl','.pickle','.h5','.hdf5','.pdf','.docx','.zip'}
def check(root):
    problems=[]
    for path in root.rglob('*'):
        rel=path.relative_to(root)
        if any(x in rel.parts for x in ['.git','.venv','venv','__pycache__','.pytest_cache','build','dist']):continue
        if not path.is_file():continue
        if path.suffix.lower() in FORBIDDEN:problems.append(str(rel))
        if any(x in rel.parts for x in ['data','private_data','results','outputs']):problems.append(str(rel))
        if path.name=='.env' or path.suffix.lower() in ['.pem','.key']:problems.append(str(rel))
    source=root/'src/savant_bench/corpus.py'
    tree=ast.parse(source.read_text())
    restricted={'SWEEP','DATASETS','BUILD_S','PEAK_RAM_MB','CONCURRENCY','QPS_AT_090','QPS_AT_095','FILTERED','DISK_MB','FAILURE_MODES','P50_AT50_DEEP'}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in restricted:problems.append('embedded data assignment: '+target.id)
    return sorted(set(problems))
if __name__=='__main__':
    found=check(ROOT)
    if found:
        print('\n'.join(found));sys.exit(1)
    print('PASS: no data files, result exports, PDFs, archives, private keys, or legacy embedded observation tables in the checked source tree.')
