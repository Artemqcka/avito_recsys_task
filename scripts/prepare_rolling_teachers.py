import argparse
from _validation_bootstrap import ROOT
from retrieval.rolling import prepare

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['B','C','both'],default='both');a=p.parse_args()
    for family in (['B','C'] if a.family=='both' else [a.family]):prepare(ROOT,family)
