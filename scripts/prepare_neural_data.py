import argparse
from _validation_bootstrap import ROOT
from retrieval.training_data import prepare

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dev',action='store_true');a=p.parse_args();prepare(ROOT,a.dev)
