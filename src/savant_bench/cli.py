"""Explicit local-data CLI. No network or automatic download."""
import argparse
import json
import os
from pathlib import Path
from . import corpus, model

def main(argv=None):
    parser = argparse.ArgumentParser(prog='savant-bench',description='SAVANT aggregate-analysis code; data available upon reasonable request.')
    parser.add_argument('--version',action='version',version='1.1.0')
    sub = parser.add_subparsers(dest='command',required=True)
    for name in ['validate','predict','reanalyze','check-exclusion']:
        item=sub.add_parser(name)
        item.add_argument('--data-dir',type=Path,help='External directory containing corpus/*.csv; otherwise SAVANT_DATA_DIR is used')
        if name in ['reanalyze','check-exclusion']:item.add_argument('--output',type=Path,default=Path('results'))
        if name=='predict':
            item.add_argument('--engine',required=True,choices=corpus.ENGINES)
            item.add_argument('--metric',required=True,choices=['p50','qps','build','memory','conc50'])
            item.add_argument('--calibration',required=True,choices=corpus.STUDY_DATASETS)
            item.add_argument('--target',required=True,choices=corpus.STUDY_DATASETS)
            item.add_argument('--no-target-peers',action='store_true')
    args=parser.parse_args(argv)
    try:
        if args.data_dir is not None:corpus.load_data(args.data_dir)
        else:corpus.require_data()
        if args.command=='validate':
            print(json.dumps({'validation':'passed','data_dir':str(corpus.data_path()),'datasets':len(corpus.DATASETS),'engine_dataset_sweeps':len(corpus.SWEEP),'bundled_data':False},indent=2))
        elif args.command=='predict':
            if (args.calibration,args.target) not in model.PAIRS:parser.error('Use one of the two study transitions: sift1m -> bigann10m or glove -> deep10m')
            value=model.savant_predict(args.metric,args.calibration,args.target,args.engine,use_loo=not args.no_target_peers)
            print(json.dumps({'engine':args.engine,'metric':args.metric,'prediction':value,'peer_assisted':not args.no_target_peers},allow_nan=False,indent=2))
        else:
            from . import reanalysis
            reanalysis.OUT=args.output.resolve()
            if args.command=='reanalyze':reanalysis.main()
            else:
                if not (reanalysis.OUT/'all_predictions.csv').exists():parser.error('Run reanalyze with this --output first')
                from . import exclusion_checks
                exclusion_checks.main()
    except (corpus.DataUnavailableError,corpus.DataValidationError,OSError) as exc:
        parser.exit(2,f'{exc}\n')

if __name__=='__main__':main()
