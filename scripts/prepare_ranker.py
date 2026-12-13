import argparse
from _validation_bootstrap import ROOT
from ranker.prepare import prepare

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Earlier temporal snapshots and identical E04 retrieval only.')
    p.add_argument('--offset-days',type=int,action='append')
    a=p.parse_args();prepare(ROOT,a.offset_days)
