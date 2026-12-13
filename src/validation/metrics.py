"""Binary query-macro metrics; empty relevance sets remain undefined (None)."""
import math

DISCOUNTS = [1/math.log2(i+1) for i in range(1,101)]
IDCG = [sum(DISCOUNTS[:i]) for i in range(11)]
METRICS = ['ndcg10','recall10','recall100','hitrate10','hitrate100','candidate_oracle_ndcg10']


def query_metrics(targets, final, candidates=None):
    """Small reference implementation, independent of the relational evaluator."""
    targets=set(targets)
    if len(final)!=len(set(final)) or (candidates is not None and len(candidates)!=len(set(candidates))):
        raise ValueError('Duplicate predictions')
    if not targets:
        return dict.fromkeys(METRICS)
    hits10=sum(x in targets for x in final[:10])
    dcg=sum(DISCOUNTS[i] for i,x in enumerate(final[:10]) if x in targets)
    result=dict(ndcg10=dcg/IDCG[min(10,len(targets))],recall10=hits10/len(targets),hitrate10=float(hits10>0),
                recall100=None,hitrate100=None,candidate_oracle_ndcg10=None)
    if candidates is not None:
        hits100=len(set(candidates[:100]) & targets)
        result.update(recall100=hits100/len(targets),hitrate100=float(hits100>0),
                      candidate_oracle_ndcg10=IDCG[min(10,hits100)]/IDCG[min(10,len(targets))])
    return result
