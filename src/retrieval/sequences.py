"""Identical label-free prefix construction for every neural query encoder."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from validation.io import Recorder,copy_parquet,digest,file_hash,parquet,view,write_json
from .common import cache_key


def encode_sequence(items,types,times,locations,query,catalog,length):
    items=np.asarray(items,np.int64);types=np.asarray(types,np.uint8);times=np.asarray(times,np.int64)
    locations=np.asarray(locations,np.int64)
    anchor=(items==query.anchor_item_id)&(types==1)&(times==query.anchor_view_offset_us)
    if not anchor.any():
        items=np.r_[items,query.anchor_item_id];types=np.r_[types,1];times=np.r_[times,query.anchor_view_offset_us]
        locations=np.r_[locations,query.event_location_id if pd.notna(query.event_location_id) else -9_223_372_036_854_775_807]
        anchor=np.r_[anchor,True]
    # Anchor is retained even when >50 newer interactions exist.
    order=np.lexsort((locations,items,types,times))
    if len(order)>length:
        selected=order[-length:]
        if not anchor[selected].any():selected[0]=np.flatnonzero(anchor)[-1]
        order=selected[np.lexsort((locations[selected],items[selected],types[selected],times[selected]))]
    if np.any(times[order]>query.cutoff_us):raise AssertionError('Future sequence event')
    result={name:np.zeros(length,dtype=dtype) for name,dtype in [('items',np.int32),('types',np.uint8),('age',np.uint8),('recency',np.float16),('anchor',np.uint8),('location',np.int32),('context',np.uint8)]}
    n=len(order);rows=catalog.rows(items[order]);age_hours=(query.cutoff_us-times[order])/3_600_000_000
    result['items'][:n]=rows;result['types'][:n]=types[order]
    result['age'][:n]=np.clip(np.floor(np.log2(1+age_hours)*8)+1,1,63).astype(np.uint8)
    result['recency'][:n]=np.exp(-np.log(2)*age_hours/72).astype(np.float16)
    result['anchor'][:n]=anchor[order];result['location'][:n]=catalog.codes(2,locations[order])
    qm=catalog.meta[catalog.rows([query.anchor_item_id])[0]]
    cm=catalog.meta[rows]
    result['context'][:n]=((cm[:,0]==qm[0])&(cm[:,1]==qm[1]) | (rows==1)).astype(np.uint8)
    return result


def build(ctx,root,catalog,c,scope=None):
    root=Path(root)
    scope_hash=digest(sorted(scope)) if scope is not None else 'full-query-cohort'
    key=cache_key(ctx,'prefix-sequences',{'length':c['sequence_length'],'scope':scope_hash},__file__,catalog.manifest['key'])
    out=root/'data/neural_sequences'/key[:16];out.mkdir(parents=True,exist_ok=True)
    marker=out/'manifest.json'
    if marker.exists():return json.loads(marker.read_text())
    rec=Recorder(root/f'reports/neural_retrieval/{ctx.fold}_sequences_{scope_hash[:6]}_log.json');start=time.perf_counter()
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        con.execute('SET preserve_insertion_order=true')
        if scope is not None:
            con.register('scope_ids',pd.DataFrame({'request_id':sorted(scope)}))
            sql='SELECT q.* FROM query_features q SEMI JOIN scope_ids s USING(request_id)'
        else:sql='SELECT * FROM query_features'
        copy_parquet(con,sql+' ORDER BY request_id',out/'queries.parquet')
        view(con,'scope',out/'queries.parquet')
        queries=con.execute(f'SELECT *,{ctx.cutoff_us}::BIGINT cutoff_us FROM scope ORDER BY request_id').fetchdf()
        con.execute('CREATE TEMP TABLE context_keys AS SELECT DISTINCT user_id,microcat_id,region_id FROM scope')
        sql=f'''WITH unique_events AS(SELECT DISTINCT h.user_id,h.item_id,h.event_type,h.event_time_offset_us,
          h.microcat_id,h.region_id,h.location_id FROM history h SEMI JOIN context_keys k USING(user_id,microcat_id,region_id)
          WHERE h.item_id IS NOT NULL AND h.event_time_offset_us<={ctx.cutoff_us})
          SELECT *,CASE event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 2 ELSE 3 END event_code
          FROM unique_events QUALIFY row_number() OVER(PARTITION BY user_id,microcat_id,region_id
            ORDER BY event_time_offset_us DESC,event_type,item_id,location_id NULLS LAST)<={c['sequence_length']}'''
        rec.step('recent_unique_prefix_events',lambda:copy_parquet(con,sql,out/'events.parquet'))
        view(con,'events',out/'events.parquet')
        sql='''SELECT q.request_id,list(e.item_id ORDER BY e.event_time_offset_us,e.event_code,e.item_id,e.location_id) items,
          list(e.event_code ORDER BY e.event_time_offset_us,e.event_code,e.item_id,e.location_id) types,
          list(e.event_time_offset_us ORDER BY e.event_time_offset_us,e.event_code,e.item_id,e.location_id) times,
          list(coalesce(e.location_id::BIGINT,-9223372036854775807) ORDER BY e.event_time_offset_us,e.event_code,e.item_id,e.location_id) locations
          FROM scope q JOIN events e USING(user_id,microcat_id,region_id) GROUP BY q.request_id ORDER BY q.request_id'''
        n=len(queries);length=c['sequence_length']
        arrays={name:np.lib.format.open_memmap(out/f'{name}.npy',mode='w+',dtype=dtype,shape=(n,length))
          for name,dtype in [('items',np.int32),('types',np.uint8),('age',np.uint8),('recency',np.float16),('anchor',np.uint8),('location',np.int32),('context',np.uint8)]}
        def stream():
            con.execute('SET threads=1')
            positions={request:i for i,request in enumerate(queries.request_id)}
            seen=np.zeros(n,bool);reader=con.sql(sql).to_arrow_reader(1024)
            for batch in reader:
                values=batch.to_pydict()
                for j in range(batch.num_rows):
                    offset=positions[values['request_id'][j]]
                    query=queries.iloc[offset]
                    if seen[offset]:raise AssertionError('Duplicate prefix query')
                    encoded=encode_sequence(values['items'][j],values['types'][j],values['times'][j],values['locations'][j],query,catalog,length)
                    for name in arrays:arrays[name][offset]=encoded[name]
                    seen[offset]=True
            # Official request anchors can have no matching event-context prefix
            # after current-catalog metadata changes. Retain the supplied anchor,
            # with no invented history, and keep every request in the arrays.
            for offset in np.flatnonzero(~seen):
                query=queries.iloc[offset]
                encoded=encode_sequence([],[],[],[],query,catalog,length)
                for name in arrays:arrays[name][offset]=encoded[name]
            if seen.sum()>n:raise AssertionError('Prefix coverage exceeded queries')
            for array in arrays.values():array.flush()
        rec.step('compact_sequence_arrays',stream)
        anchors=catalog.rows(queries.anchor_item_id.to_numpy())
        np.save(out/'anchor_rows.npy',anchors)
        context=np.column_stack([catalog.codes(0,queries.microcat_id.to_numpy()),catalog.codes(1,queries.region_id.to_numpy()),catalog.codes(2,queries.catalog_location_id.fillna(-9223372036854775807).to_numpy())]).astype(np.int32)
        np.save(out/'query_context.npy',context)
    result={'key':key,'root':str(out),'context':str(ctx.model_dir/'context.json'),'cutoff_us':ctx.cutoff_us,
      'queries':n,'length':length,'label_free':True,'scope':scope_hash,'sequence_policy':'last 50 exact-deduplicated events in event context; chronological ties deterministic; anchor retained explicitly',
      'seconds':time.perf_counter()-start}
    write_json(marker,result)
    return result
