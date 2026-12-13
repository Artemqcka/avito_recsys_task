"""Bounded in-memory history/graph/popularity lookups for latency measurement.

Stores are prepared offline, then requests use user/context keys and graph
neighbors. No request-time event-log/catalog scan or cached predictions.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.io import parquet,view


def unique_pool(base,multi,neural,e07_quota=50):
    seen=set();result=[]
    for items,limit in [(base,100),(multi,e07_quota),(neural,150)]:
        for item in items[:limit]:
            item=int(item)
            if item not in seen:seen.add(item);result.append(item)
            if len(result)==300:return result
    return result


class BaselineStore:
    def __init__(self,entry,queries):
        self.ctx=FoldContext.load(entry['context']);self.ui=defaultdict(list);self.pop=defaultdict(list);self.edges=defaultdict(list)
        with self.ctx.open(memory='1200MB',threads=2) as con:
            keys=queries[['user_id','microcat_id','region_id']].drop_duplicates();con.register('needed',keys)
            view(con,'ui_source',Path(entry['features'])/'ui/*.parquet')
            rows=con.execute('SELECT u.* FROM ui_source u SEMI JOIN needed k USING(user_id,microcat_id,region_id)').fetchdf()
            for row in rows.itertuples(index=False):self.ui[(int(row.user_id),int(row.microcat_id),int(row.region_id))].append(row)
            seeds=set(int(x) for x in queries.anchor_item_id)
            for records in self.ui.values():
                candidates=[r for r in records if r.views>0 or r.favorite>0]
                candidates.sort(key=lambda r:(-self.intent(r),r.item_id));seeds.update(int(r.item_id) for r in candidates[:5])
            con.register('seed_ids',pd.DataFrame({'anchor_item_id':sorted(seeds)}))
            view(con,'edge_source',Path(entry['index'])/'edges/*.parquet')
            edges=con.execute('SELECT e.anchor_item_id,e.item_id,e.directional_score,e.target_location_id FROM edge_source e SEMI JOIN seed_ids s USING(anchor_item_id)').fetchdf()
            for r in edges.itertuples(index=False):self.edges[int(r.anchor_item_id)].append((int(r.item_id),float(r.directional_score),r.target_location_id))
            con.register('contexts',keys[['microcat_id','region_id']].drop_duplicates())
            pools=con.execute(f'''SELECT p.* FROM {parquet(Path(entry['features'])/'pool_target.parquet')} p
              SEMI JOIN contexts c USING(microcat_id,region_id) ORDER BY p.microcat_id,p.region_id,p.pop_score DESC,p.item_id''').fetchdf()
            for p in pools.itertuples(index=False):self.pop[(int(p.microcat_id),int(p.region_id))].append(int(p.item_id))

    @staticmethod
    def intent(row):
        values=[v for v in [row.view_us,row.favorite_us] if pd.notna(v)]
        return max(values) if values else -1e30

    def retrieve(self,q,banned):
        excluded=set(int(x) for x in banned);excluded.add(int(q.anchor_item_id))
        records=self.ui.get((int(q.user_id),int(q.microcat_id),int(q.region_id)),[])
        personal=[]
        for r in records:
            if int(r.item_id) in excluded or not (r.views>0 or r.favorite>0):continue
            match=pd.notna(r.location_id) and pd.notna(q.catalog_location_id) and r.location_id==q.catalog_location_id
            score=(1+2*r.favorite+.3*np.log1p(min(r.views,10)))*np.exp(-np.log(2)*(self.ctx.cutoff_us-self.intent(r))/(3*86_400_000_000))*(1+.15*match)
            personal.append((int(r.item_id),float(score)))
        personal.sort(key=lambda r:(-r[1],r[0]));personal=[r[0] for r in personal[:100]]
        directed=[]
        for item,score,location in self.edges.get(int(q.anchor_item_id),[]):
            if item in excluded:continue
            match=pd.notna(location) and pd.notna(q.catalog_location_id) and location==q.catalog_location_id
            directed.append((item,score*(1+.15*match)))
        directed.sort(key=lambda r:(-r[1],r[0]));directed=[r[0] for r in directed[:100]]
        pop=[item for item in self.pop.get((int(q.microcat_id),int(q.region_id)),[]) if item not in excluded][:100]
        scores=defaultdict(float)
        for ids,weight in [(personal,3.),(directed,2.),(pop,.5)]:
            for rank,item in enumerate(ids,1):scores[item]+=weight/(20+rank)
        base=sorted(scores,key=lambda i:(-scores[i],i))[:100]
        # Same E07 formula, including normalization before buyer exclusions.
        seeds=[r for r in records if r.views>0 or r.favorite>0]
        seeds.sort(key=lambda r:(-(int(r.item_id)==int(q.anchor_item_id)),-self.intent(r),r.item_id));seeds=seeds[:5]
        weights=np.array([(1+2*r.favorite)*np.exp(-np.log(2)*(self.ctx.cutoff_us-self.intent(r))/(3*86_400_000_000)) for r in seeds])
        weights=weights/weights.sum() if len(weights) else weights
        multi=defaultdict(float)
        for seed,weight in zip(seeds,weights):
            edges=self.edges.get(int(seed.item_id),[]);total=sum(e[1] for e in edges)
            if not total:continue
            for item,score,_ in edges:
                if item not in excluded:multi[item]+=float(weight)*score/total
        multi=sorted(multi,key=lambda i:(-multi[i],i))[:300]
        return base,multi
