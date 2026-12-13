import argparse
from _validation_bootstrap import ROOT
from delivery.report import build
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',action='store_true');a=p.parse_args();build(ROOT,a.package)
