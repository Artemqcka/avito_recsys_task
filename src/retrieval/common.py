import json
from pathlib import Path
from validation import FoldContext
from validation.io import DAY_US,digest,file_hash,write_json

PAD=0
OOV=1
MASK=2


def config(root):
    return json.loads((Path(root)/'configs/neural_retrieval.json').read_text())


def development(root):
    entries=json.loads((Path(root)/'reports/baseline/results.json').read_text())
    return [r for r in entries if r['experiment']=='E04_hybrid']


def checkpoint_guard(metadata,cutoff_us):
    available=max(metadata['max_training_label_end_us'],metadata['selection_label_end_us'],metadata['vocabulary_behavior_cutoff_us'])
    if available>cutoff_us:
        raise ValueError('Checkpoint is later than this feature/query cutoff; rolling earlier checkpoint required')
    if metadata.get('used_development_labels',False):
        raise ValueError('Development labels cannot fit/select retrieval checkpoints')


def cache_key(ctx,stage,settings,code,extra=None):
    return digest({'snapshot':ctx.fingerprint,'stage':stage,'config':settings,'code':file_hash(code),'extra':extra})
