"""Bounded delivery audit. Reads artifacts; never builds/opens the holdout."""
import json,zipfile
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from validation.io import digest,file_hash,write_json
from .common import checkpoint_guard


def run(root):
    root=Path(root);report=root/'reports/neural_retrieval';checks=[]
    def check(name,value,**extra):
        checks.append(dict(check=name,passed=bool(value),**extra))
    selected=json.loads((report/'selection.json').read_text())
    checkpoint=Path(selected['selected_neural_checkpoint']);meta=json.loads((checkpoint/'checkpoint.json').read_text())
    check('selected_checkpoint_dense_hash',file_hash(checkpoint/'dense.pt')==meta['dense_sha256'])
    check('selected_checkpoint_embedding_hashes',all(file_hash(checkpoint/s['path'])==s['sha256'] for s in meta['embedding_shards']),shards=len(meta['embedding_shards']))
    entries=json.loads((report/'task06_feature_artifacts.json').read_text());feature_results=[]
    check('two_ranker_training_snapshots',len(entries)==2)
    for entry in entries:
        checkpoint_guard(meta,entry['cutoff_us']);features=entry['schema']['features'];n=0;error=0.;bad=0;requests=set();max_count=0
        check(entry['context']+'_same_frozen_teacher',entry['checkpoint']==str(checkpoint))
        check(entry['context']+'_feature_label_isolation',not ({'item_id','user_id','request_id','label','target_item_id','relevance'}&set(features)))
        for path in sorted((Path(entry['root'])/'features').glob('*.parquet')):
            schema=pq.read_schema(path)
            check(path.name+'_numeric_schema_'+entry['key'][:8],all(schema.field(f).type==pa.float32() for f in features))
            frame=pq.read_table(path,columns=['request_id','item_id','neural_raw_similarity','neural_candidate_similarity']).to_pandas()
            n+=len(frame);requests.update(frame.request_id);bad+=int((~np.isfinite(frame.neural_candidate_similarity)).sum())
            if len(frame):max_count=max(max_count,int(frame.groupby('request_id').size().max()))
            valid=frame.neural_raw_similarity.notna()
            if valid.any():error=max(error,float(np.max(np.abs(frame.loc[valid,'neural_raw_similarity']-frame.loc[valid,'neural_candidate_similarity']))))
            check(path.name+'_unique_pairs_'+entry['key'][:8],not frame.duplicated(['request_id','item_id']).any())
        check(entry['key']+'_candidate_counts',n==entry['candidate_rows'] and max_count<=300,rows=n,max_candidates=max_count)
        check(entry['key']+'_all_similarity_finite',bad==0)
        # Item vectors are stored in fp16 and scored with different GEMM shapes.
        # Use the same declared 1e-4 tolerance as batch/single encoder auditing.
        check(entry['key']+'_native_all_candidate_consistency',error<1e-4,max_abs_error=error,tolerance=1e-4)
        check(entry['key']+'_time_boundaries',entry['history_max_us']<=entry['cutoff_us'] and entry['item_statistics_cutoff_us']==entry['cutoff_us'] and entry['checkpoint_available_after_us']<entry['cutoff_us'])
        feature_results.append({'root':entry['root'],'rows':n,'queries_with_candidates':len(requests),'features':len(features),'max_candidates':max_count,'max_similarity_difference':error})
    # The user-supplied pre-Task05 archive is a useful independent preservation check.
    archive=root/'src.zip';compared=0;mismatches=[]
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                normalized=name.replace('\\','/');parts=normalized.split('/')
                start=next((i for i,p in enumerate(parts) if p in ['validation','baseline','ranker']),None)
                if start is None or not normalized.endswith('.py'):continue
                path=root/'src'/Path(*parts[start:])
                if path.exists():
                    compared+=1
                    if z.read(name)!=path.read_bytes():mismatches.append(str(path.relative_to(root)))
    check('original_validation_baseline_ranker_preserved',compared>0 and not mismatches,files_compared=compared,mismatches=mismatches)
    benchmark=json.loads((report/'causal_dev_early_benchmark.json').read_text())
    source=next(s for s in json.loads((report/'causal_sources_mod1.json').read_text()) if s['fold']=='dev_early')
    check('selected_teacher_benchmark',benchmark['source_key']==source['key'] and benchmark['requests']>=1000)
    check('online_baseline_membership',benchmark['baseline_E04_membership_overlap']==1.)
    check('ann_recall300',benchmark['ann_recall']['300']>=.98)
    result={'success':all(c['passed'] for c in checks),'checks':checks,'training_features':feature_results,
      'source_code_hash':digest({str(p.relative_to(root)):file_hash(p) for p in sorted((root/'src/retrieval').glob('*.py'))}),
      'scope':'Saved artifacts/schema/provenance/preservation audit, plus separately executed automated tests. No new full raw-data hash or deployed-service audit.'}
    write_json(report/'artifact_audit.json',result)
    if not result['success']:raise AssertionError([c for c in checks if not c['passed']])
    return result
