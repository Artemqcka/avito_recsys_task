"""Versioned decisions: unknown official rules remain explicitly provisional."""


def manifest(config):
    return {
        'version': config['protocol_version'],
        'official': {
            'relevance': 'binary eligible first-message item in (T,T+24h]',
            'hard_filters': ['same microcat', 'same region', 'exclude anchor', 'exclude prior messaged items'],
            'previous_views_allowed': True, 'location_is_hard_filter': False,
            'main_metric': 'NDCG@10', 'retrieval_metric': 'Recall@100',
        },
        'provisional': {
            'cutoff': 'H=max(history), T=H-{3,2,1} days; official numeric cutoff unknown',
            'feature_interval': 'all supplied events <= T, including after anchor',
            'query_interval': '(T-6h,T]',
            'queries': config['query_policy'], 'ties': config['anchor_ties'],
            'nulls': config['null_policy'], 'anchor_resolution': config['anchor_policy'],
            'empty_labels': config['empty_labels'],
            'list_length': 'allow short lists; never pad; PDF says 10, archive README up to 10',
            'active': 'not observed; current snapshot or latest pre-cutoff observed universe are proxies',
            'current_snapshot_bias': 'membership and metadata are future relative to historical T',
            'observed_catalog': 'latest pre-T event; ties by time,event_type,microcat,region,location DESC NULLS LAST',
            'duplicates': config['duplicates'],
            'label_metadata': 'selected candidate catalog metadata; future event attributes are diagnostics only',
            'primary_cohort': 'all eligible pseudoqueries, never conditioned on labels or real request users',
            'holdout': 'locked; explicit allow_holdout required to build/load/evaluate',
        },
        'segments': {
            'anchor_support': '<=5,6-20,>20 distinct pre-cutoff users',
            'user_activity': '<20,20-99,>=100 pre-cutoff events',
            'anchor_age': '<=1h,1-3h,3-6h',
            'pool_size': '<=100,101-10000,>10000',
            'microcat_frequency': '<=100000,100001-1000000,>1000000 catalog items',
            'region_frequency': '<=10000,10001-100000,>100000 catalog items',
            'label_count': '0,1,2-5,6+; evaluation diagnostic only',
        },
        'archive_extras': {'answer_extra_csv': True, 'stepik_max_bytes': '5 MB'},
    }
