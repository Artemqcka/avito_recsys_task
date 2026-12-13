import argparse
from _validation_bootstrap import ROOT
from retrieval.train import fit

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--encoder',choices=['pooling','causal','bidirectional'],default='pooling')
    p.add_argument('--epochs',type=int);p.add_argument('--warm');p.add_argument('--datasets');p.add_argument('--prepare-data',action='store_true');a=p.parse_args()
    if a.prepare_data:
        from retrieval.training_data import prepare
        prepare(ROOT)
    print(fit(ROOT,a.encoder,a.epochs,a.warm,a.datasets))
