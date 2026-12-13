import json,time
from pathlib import Path
from validation import FoldContext
from validation.io import write_json
from retrieval.catalog import Catalog
from retrieval.common import config,checkpoint_guard
from retrieval.statistics import build as build_stats
from retrieval.sequences import build as build_sequences
from retrieval.generate import generate


def prepare(root):
    root=Path(root);source=json.loads((root/'reports/neural_retrieval/selection.json').read_text());checkpoint=source['selected_neural_checkpoint']
    meta=json.loads((Path(checkpoint)/'checkpoint.json').read_text());catalog=Catalog(meta['catalog'])
    ctx=FoldContext.load(root/'data/final_official/model/context.json');checkpoint_guard(meta,ctx.cutoff_us);c=config(root);c.update(memory='1100MB',threads=1)
    entry={'fold':'official','context':str(ctx.model_dir/'context.json'),'cutoff_us':ctx.cutoff_us,
      'statistics':build_stats(ctx,root,catalog,c),'sequence':build_sequences(ctx,root,catalog,c)}
    write_json(root/'reports/final/official_neural_data.json',entry)
    result=generate(root,checkpoint,entry);write_json(root/'reports/final/official_neural_source.json',result);print('OFFICIAL NEURAL READY',result['encoding_search_write_seconds'],flush=True)
    return result
