import json,time
from pathlib import Path
from _validation_bootstrap import ROOT
from validation import FoldContext
from validation.evaluate import load_predictions
from validation.io import copy_parquet,parquet,write_json,file_hash,literal

if __name__=='__main__':
    start=time.perf_counter();ctx=FoldContext.load(ROOT/'data/final_official/model/context.json');report=ROOT/'reports/final';checks=[]
    for suffix,request in [('',ROOT/'data/raw/requests.parquet'),('_extra',ROOT/'data/raw/requests_extra.parquet')]:
        path=ROOT/f'answer{suffix}.csv';assert path.exists()
        with path.open(encoding='utf-8',newline='') as f:assert f.readline().rstrip('\r\n')=='request_id,item_ids'
        with ctx.open(memory='1200MB',threads=2) as con:
            con.execute('CREATE TEMP TABLE original_queries AS SELECT * FROM queries')
            con.execute(f'CREATE TEMP VIEW request_scope AS SELECT request_id::VARCHAR request_id FROM {parquet(request)}')
            con.execute('CREATE OR REPLACE TEMP VIEW queries AS SELECT q.* FROM original_queries q SEMI JOIN request_scope s USING(request_id)')
            con.execute(f'CREATE TEMP TABLE csv AS SELECT * FROM read_csv({literal(path.as_posix())},header=true,all_varchar=true,nullstr=\'\',quote={literal(chr(34))},escape={literal(chr(34))})')
            n,nu=con.execute('SELECT count(*),count(DISTINCT request_id) FROM csv').fetchone();expected=con.execute('SELECT count(*) FROM request_scope').fetchone()[0]
            assert n==nu==expected
            assert con.execute('SELECT count(*) FROM csv c ANTI JOIN request_scope r USING(request_id)').fetchone()[0]==0
            assert con.execute('SELECT count(*) FROM request_scope r ANTI JOIN csv c USING(request_id)').fetchone()[0]==0
            con.execute("CREATE TEMP VIEW parsed AS SELECT request_id,try_cast(u.value AS BIGINT) item_id,u.ordinality rank FROM csv,unnest(string_split(coalesce(item_ids,''),' ')) WITH ORDINALITY u(value,ordinality) WHERE u.value<>''")
            assert con.execute('SELECT count(*) FROM parsed WHERE item_id IS NULL OR rank>10').fetchone()[0]==0
            temp=ROOT/f'data/final_official/audit_csv{suffix}.parquet'
            copy_parquet(con,'SELECT c.request_id,p.item_id,p.rank FROM csv c LEFT JOIN parsed p USING(request_id)',temp)
            validation=load_predictions(con,temp,'pred',10);assert validation['missing_requests']==0
            shortfalls=con.execute('''SELECT count(*) FROM query_features q SEMI JOIN request_scope r USING(request_id)
              LEFT JOIN(SELECT request_id,count(*) n FROM parsed GROUP BY 1) p USING(request_id) WHERE coalesce(p.n,0)<>least(10,q.eligible_pool_size)''').fetchone()[0]
            assert shortfalls==0
            short=con.execute('SELECT count(*) FROM csv c LEFT JOIN(SELECT request_id,count(*) n FROM parsed GROUP BY 1)p USING(request_id) WHERE coalesce(n,0)<10').fetchone()[0]
            checks.append({'file':str(path),'rows':n,'bytes':path.stat().st_size,'sha256':file_hash(path),'strict_eligibility':validation,'undersized_lists':short,'avoidable_shortfalls':shortfalls,'unique_requests':True,'valid_header_utf8':True})
    assert (ROOT/'answer.csv').stat().st_size<=5_000_000
    result={'success':True,'files':checks,'seconds':time.perf_counter()-start,'external_publication':False}
    write_json(report/'final_csv_audit.json',result);print(json.dumps(result),flush=True)
