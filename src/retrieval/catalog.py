"""Compact current-catalog lookup; IDs are keys, never numerical features.

Universal catalog ID mapping avoids behavioral frequency/vocabulary selection.
The learned-ID path is separately restricted to items observed by checkpoint fit.
Current metadata carries the same disclosed snapshot dependency as validation.
"""
import json
from pathlib import Path
import numpy as np
from validation.io import Recorder,digest,file_hash,parquet,write_json,connect,copy_parquet


def build(root):
    root=Path(root);old=json.loads((root/'reports/validation/latest.json').read_text())
    key=digest({'catalog':old['data']['catalog']['sha256'],'code':file_hash(__file__)})
    out=root/'data/neural_catalog'/key[:16];out.mkdir(parents=True,exist_ok=True)
    marker=out/'manifest.json'
    if marker.exists():return json.loads(marker.read_text())
    rec=Recorder(root/'reports/neural_retrieval/catalog_log.json')
    with connect('1600MB',2,out/'tmp') as con:
        con.execute('SET preserve_insertion_order=true')
        con.execute('SET threads=1')
        src=parquet(old['data']['catalog']['path'])
        n=con.execute(f'SELECT count(*) FROM {src}').fetchone()[0]
        maps={}
        for name in ['microcat_id','region_id','location_id']:
            values=con.execute(f'SELECT DISTINCT {name} FROM {src} WHERE {name} IS NOT NULL ORDER BY 1').fetchnumpy()[name]
            np.save(out/f'{name}.npy',values.astype(np.int64));maps[name]=values
        ids=np.lib.format.open_memmap(out/'ids.npy',mode='w+',dtype=np.int64,shape=(n,))
        meta=np.lib.format.open_memmap(out/'meta.npy',mode='w+',dtype=np.int32,shape=(n+3,3));meta[:3]=np.array([[0]*3,[1]*3,[2]*3])
        def stream():
            offset=0
            reader=con.sql(f'SELECT item_id,microcat_id,region_id,location_id FROM {src} ORDER BY item_id').to_arrow_reader(131072)
            for batch in reader:
                count=batch.num_rows;ids[offset:offset+count]=batch.column(0).to_numpy(zero_copy_only=False)
                for j,name in enumerate(['microcat_id','region_id','location_id']):
                    col=batch.column(j+1).to_numpy(zero_copy_only=False)
                    valid=~np.isnan(col) if col.dtype.kind=='f' else np.ones(len(col),bool)
                    result=np.ones(len(col),np.int32);result[valid]=np.searchsorted(maps[name],col[valid])+3
                    meta[offset+3:offset+3+count,j]=result
                offset+=count
            assert offset==n
            if not np.all(ids[1:]>ids[:-1]):raise AssertionError('Catalog ID stream lost ORDER BY or uniqueness')
            ids.flush();meta.flush()
        rec.step('catalog_compact_arrays',stream)
    result={'key':key,'root':str(out),'items':n,'vocabulary_size':n+3,
      'metadata_sizes':[len(maps[k])+3 for k in ['microcat_id','region_id','location_id']],
      'policy':'fixed current-catalog ID dictionary; no behavioral frequency selection; ID availability restricted per checkpoint',
      'catalog_snapshot_bias':True,'raw_ids_are_lookup_keys':True}
    write_json(marker,result);write_json(root/'reports/neural_retrieval/catalog.json',result)
    return result


class Catalog:
    def __init__(self,manifest):
        self.manifest=manifest;self.root=Path(manifest['root'])
        self.ids=np.load(self.root/'ids.npy',mmap_mode='r');self.meta=np.load(self.root/'meta.npy',mmap_mode='r')
        self.values=[np.load(self.root/f'{name}.npy') for name in ['microcat_id','region_id','location_id']]

    def rows(self,ids):
        ids=np.asarray(ids,dtype=np.int64);pos=np.searchsorted(self.ids,ids);valid=pos<len(self.ids)
        safe=np.minimum(pos,len(self.ids)-1);valid &= self.ids[safe]==ids
        return np.where(valid,pos+3,1).astype(np.int32)

    def codes(self,column,values):
        values=np.asarray(values);vocab=self.values[column];pos=np.searchsorted(vocab,values)
        valid=pos<len(vocab);safe=np.minimum(pos,len(vocab)-1);valid &= vocab[safe]==values
        return np.where(valid,pos+3,1).astype(np.int32)
