import argparse
from _validation_bootstrap import ROOT
from baseline.sensitivity import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Frozen hybrid sensitivity on matched observed-catalog cohort; no holdout.')
    p.add_argument('--fold',choices=['dev_early','dev_late'],default='dev_early')
    a=p.parse_args();run(ROOT,a.fold)
