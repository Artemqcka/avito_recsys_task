"""Point-in-time item features. No label reader, no fitted future normalization."""
import json
from pathlib import Path
import time
import numpy as np
from validation.io import Recorder,copy_parquet,parquet,write_json
from .common import cache_key


def build(ctx,root,catalog,c):
    root=Path(root)
    key=cache_key(ctx,'neural-item-statistics',{},__file__,catalog.manifest['key'])
    out=root/'data/neural_statistics'/key[:16];out.mkdir(parents=True,exist_ok=True)
    marker=out/'manifest.json'
    if marker.exists():return json.loads(marker.read_text())
    rec=Recorder(root/f'reports/neural_retrieval/{ctx.fold}_statistics_log.json');start=time.perf_counter()
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        bounds=con.execute('SELECT min(event_time_offset_us),max(event_time_offset_us) FROM history').fetchone()
        if bounds[1]>ctx.cutoff_us:raise AssertionError('Future history in item statistics')
        rec.step('cutoff_item_event_counts',lambda:copy_parquet(con,'''SELECT item_id,
          count(*) FILTER(WHERE event_type='view') views,count(*) FILTER(WHERE event_type='favorite') favorites,
          count(*) FILTER(WHERE event_type='first_text_message') messages,
          min(event_time_offset_us) first_us,max(event_time_offset_us) last_us
          FROM history WHERE item_id IS NOT NULL GROUP BY 1''',out/'counts.parquet'))
        n=len(catalog.ids)+3
        stats=np.lib.format.open_memmap(out/'features.npy',mode='w+',dtype=np.float16,shape=(n,6));stats[:]=0
        first=np.lib.format.open_memmap(out/'first_seen.npy',mode='w+',dtype=np.int64,shape=(n,));first[:]=np.iinfo(np.int64).max
        reader=con.sql(f'SELECT * FROM {parquet(out/"counts.parquet")}').to_arrow_reader(131072)
        for batch in reader:
            cols=[col.to_numpy(zero_copy_only=False) for col in batch.columns]
            rows=catalog.rows(cols[0]);valid=rows>=3;r=rows[valid]
            values=np.column_stack([np.log1p(cols[1][valid])/8,np.log1p(cols[2][valid])/6,np.log1p(cols[3][valid])/6,
              np.log1p((ctx.cutoff_us-cols[4][valid])/86_400_000_000)/4,
              np.log1p((ctx.cutoff_us-cols[5][valid])/3_600_000_000)/4,np.ones(len(r))])
            stats[r]=values.astype(np.float16);first[r]=cols[4][valid]
        stats.flush();first.flush()
    result={'key':key,'root':str(out),'cutoff_us':ctx.cutoff_us,'history_max_us':bounds[1],
      'label_free':True,'event_counts_are_raw_not_distinct_users':True,'features':['log_views_8','log_favorites_6','log_messages_6','log_observed_age_days_4','log_last_age_hours_4','observed'],
      'fixed_normalization':True,'seconds':time.perf_counter()-start}
    write_json(marker,result)
    return result
