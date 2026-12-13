"""Small, read-only summary of the completed research artifacts."""
import json,importlib.metadata as metadata
from _validation_bootstrap import ROOT

if __name__=='__main__':
    report=ROOT/'reports/neural_retrieval'
    for name in ['training_data.json','corpus_diagnostic.json']:
        print(name,json.dumps(json.loads((report/name).read_text()),ensure_ascii=False)[:7500])
    for name in ['pooling_training.json','bidirectional_training.json']:
        value=json.loads((report/name).read_text());value.pop('trace',None)
        print(name,json.dumps(value,ensure_ascii=False))
    print({n:metadata.version(n) for n in ['torch','faiss-cpu','numpy','pandas','pyarrow','psutil']})
