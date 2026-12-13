"""The single eligibility definition shared by labels, models and evaluation.

Requires views queries, catalog, exclusions. pairs must contain request_id,item_id.
Reasons are mutually exclusive, in the documented order below. Location is not a
hard constraint. Views/favorites never enter the exclusion set.
"""
from .io import identifier


def classification_sql(pairs='pairs'):
    pairs = identifier(pairs)
    return f"""
    SELECT p.*, CASE
      WHEN q.request_id IS NULL THEN 'unknown_request'
      WHEN p.item_id=q.anchor_item_id THEN 'anchor'
      WHEN c.item_id IS NULL THEN 'outside_universe'
      WHEN c.microcat_id IS NULL OR c.region_id IS NULL
        OR q.microcat_id IS NULL OR q.region_id IS NULL THEN 'unknown_metadata'
      WHEN c.microcat_id<>q.microcat_id THEN 'wrong_microcat'
      WHEN c.region_id<>q.region_id THEN 'wrong_region'
      WHEN e.item_id IS NOT NULL THEN 'prior_message'
      ELSE 'eligible' END AS eligibility_reason
    FROM {pairs} p
    LEFT JOIN queries q USING(request_id)
    LEFT JOIN catalog c ON c.item_id=p.item_id
    LEFT JOIN exclusions e ON e.user_id=q.user_id AND e.item_id=p.item_id
    """


def classify(con, pairs='pairs', output='classified'):
    con.execute(f'CREATE OR REPLACE TEMP VIEW {identifier(output)} AS {classification_sql(pairs)}')
    return output


def eligible_sql(pairs='pairs'):
    return f"SELECT * EXCLUDE(eligibility_reason) FROM ({classification_sql(pairs)}) WHERE eligibility_reason='eligible'"
