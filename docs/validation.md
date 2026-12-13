# Validation API and frozen protocol

Task 02 builds evaluation infrastructure. No recommender is trained. The versioned policy is in `configs/validation.json` and each build's `protocol.json`; labels and full query manifests are evaluator-side artifacts. Current-catalog metrics are historical proxies, not a reconstruction of the leaderboard.

## Build once, reuse across models

From the repository root, in the Python environment used for EDA:

```powershell
python -m pip install -r requirements-validation.txt
python scripts/build_validation.py
python -m unittest discover -s tests -v
```

This builds `dev_early` and `dev_late`, both catalog policies, and reference-cohort diagnostics. `reports/validation/latest.json` contains the resolved artifact paths. No holdout data or model scores are built by default: only its locked schedule/manifest. `--fold dev_early` builds one development fold; `--skip-diagnostics` omits representativeness diagnostics. The internal `build_fold(..., cutoff, ...)` accepts any int64 cutoff, so later supervised training snapshots can use the same implementation; only earlier completed label windows may be used for training a fold's ranker.

Build cache keys include the complete input content SHA256s, configuration, builder/eligibility/context/protocol source hashes, cutoff schedule and DuckDB version. Artifacts become reusable only after a complete manifest is written. Different folds/policies have separate manifests; there is no connection to the EDA database. Changing only a model or evaluator does not rebuild data. A valid cache rebuild command reuses fold artifacts; input hashing and optional diagnostics still take time. Do not edit cached parquet files. Missing required files cause reconstruction. Cache identity detects changed inputs/code, not intentional tampering with an already generated artifact.

Large inputs are projected and processed in DuckDB with 2 GB / 4 threads. History is physically materialized through each cutoff. Historical observed metadata is aggregated over 32 disjoint item buckets to bound state while retaining the full universe. Shared parquet files use local hard links (copy fallback); generated files remain read-only inputs to models. Raw data is never changed. Prefix and work data live under ignored `data/validation/`.

## Adding a candidate generator or ranker

An editable install makes the API importable from any model directory:

```powershell
python -m pip install -e . --no-deps
```

The only interfaces a future solution needs are conceptually:

```python
def retrieve(context: FoldContext, top_k: int = 100):
    # Return a long table with request_id, item_id, rank; optional score/source.
    ...

def rerank(context: FoldContext, candidates, top_k: int = 10):
    # Return a ranked subset of each request's actual candidate list.
    ...
```

Model code can inspect pre-cutoff data and filter candidates without seeing labels:

```python
from validation import FoldContext

ctx = FoldContext.load(context_path)
with ctx.open(memory="2GB", threads=4) as con:
    # DuckDB views: history, catalog, queries, exclusions, query_features, pool_counts.
    # Use SQL or Arrow batches rather than loading all history into pandas.
    batches = con.execute("SELECT user_id,item_id,event_type FROM history").fetch_record_batch(100_000)
    for batch in batches:
        pass  # model-specific processing

# Keeps optional score/source columns. Does not deduplicate, rank or pad.
eligible_pairs = ctx.filter_candidates(raw_pairs)
# Your generator must rank after filtering, deduplicate items and truncate to 100.
model_cache_key = ctx.artifact_key({"model": "your_model", "dimensions": 64})
```

`FoldContext` has cutoff, fold, policy and a fingerprint unique to that snapshot, but no label reader. `artifact_key(model_config)` includes the snapshot, preventing model-cache reuse across folds/policies. Its connection has only bounded physical inputs. This separates APIs, not operating-system permissions: local code could deliberately open private files and must not do so. All events through T may be used, including events after the anchor. Future message windows enter only `build_labels` and `evaluate`; future event attributes are never model features.

Queries: `request_id,user_id,anchor_item_id,anchor_view_offset_us,microcat_id,region_id`; extra location audit fields are retained. `query_features` adds pre-T user events/unique items, anchor distinct-user support, catalog frequencies and eligible pool size. All features except the explicitly disclosed catalog snapshot are pre-cutoff. Label-count segments exist only in evaluator outputs.

## Prediction format and evaluation

Parquet or long UTF-8 CSV:

| request_id | item_id | rank | score (optional) | source (optional) |
|---|---:|---:|---:|---|
| v1_… | -203 | 1 | 0.9 | graph |
| v1_… | 718 | 2 | 0.7 | metadata |

Ranks are explicit and contiguous from 1, independent of file row order. IDs/ranks must be integers, IDs stay signed. No repeated item/rank within a request, no unknown request or ineligible item. Candidate files contain at most 100 items/request; final files at most 10, all from the actual candidate list when both are supplied. For scores, descending order is required, with signed item_id ascending for ties. A merged list's source column is provenance, not another independent ranking.

Short lists are allowed and reported. An explicitly empty list is one row containing request_id with **both** item_id and rank null (and score null if present). This distinguishes a declared empty result from a missing request. Strict mode fails on missing/extra requests, malformed data and invalid items. `--diagnostic-missing` treats missing requests as empty and records the count; malformed/invalid rows still fail. Missing predictions stay in metric denominators. Never pad scarce pools with invalid IDs.

```powershell
python scripts/evaluate.py --context <model/context.json> --candidates candidates.parquet --final final.parquet --experiment-id graph_v1 --model-config model.json --output data/experiments/graph_v1/dev_early
```

Run the same command on `dev_late`. The evaluator takes labels privately from that fold/policy. Its outputs are `experiment.json`, `summary.csv`, `per_query.parquet`, and `segments.csv`. Reusing an experiment output directory fails, protecting comparisons. Tracking includes model config, seed, source/input hashes, fold/data key, protocol, measured wall time, process peak RAM and GPU memory information when available. Peak RAM is process lifetime high-water memory, not incremental allocation. Per-query results can later be paired or bootstrapped by user.

If only candidates are supplied, NDCG@10 is explicitly a preview of candidate order. If only final lists are supplied, Recall@100 and candidate oracle are unmeasured, not inferred from final top-10. Empty relevance sets have undefined metrics: positive-query macro and zero-filled all-query macro are both saved, with counts. The provisional development objective is **positive-query macro NDCG@10 on all eligible pseudoqueries**, with all-query macro, Recall@100 and segment results alongside it. Official aggregation is unknown; no leaderboard equivalence is claimed.

For per-source diagnostics, additionally pass `--sources source_candidates.parquet` with source labels and separate ranks 1–100 within request/source. Sources may overlap. Source recall and oracle use the entire positive cohort, including requests a source missed. Incremental unique target/query coverage uses lexical source order. Union items deduplicate, then rank by minimum source rank, lexical first source, signed item_id. `union_top100_recall` caps this deterministic diagnostic union at 100; `union_all_positive_target_fraction` is explicitly unbounded-union coverage and is not Recall@100. The actual merged candidate file still controls the primary evaluator and final-ranking oracle.

## Protocol details and sensitivity

Feature boundary `<=T`, label boundary `(T,T+24h]`, anchors `(T-6h,T]`. Null user/item/microcat/region keys are rejected, never grouped together. Latest view per event user/microcat/region uses time DESC, signed item ASC, location ASC NULLS LAST. The selected anchor must exist with known matching category/region in the chosen catalog; changed location is allowed. Losses by reason are reported. Future labels never influence queries.

The one eligibility function rejects, in priority order: unknown request, anchor, outside universe, unknown category/region, wrong category, wrong region, pre-T messaged item. Views/favorites alone remain eligible. Pool diagnostics aggregate category/region counts and subtract distinct exclusions plus the anchor, counting a messaged anchor only once; no query × full-catalog expansion occurs.

Current catalog uses its fixed supplied metadata (future-snapshot bias). Observed catalog takes the full latest pre-T event metadata per item, preserving latest nulls; deterministic ties use time, event_type, signed microcat, region, location descending, NULL after known values. Neither proves active status. Labels use candidate catalog metadata consistently; disagreeing future event metadata is counted separately, not imposed as another filter. `catalog_sensitivity.csv` compares label sets on the intersection of query IDs; do not compare scores across different tasks as if universes were equal.

Main and extra request profiles are separate references using all available test history through H. Primary historical cohorts do not filter to real users or label-positive requests. Differences in main-set selection remain unknown. Any later test-like weighting must use only pre-cutoff activity/support and be reported alongside the unchanged primary cohort.

## Smoke and holdout

```powershell
python scripts/smoke_validation.py --context <dev model/context.json> --output data/validation_runs/smoke_dev
```

This evaluates deterministic dummy lists of up to 3 items from a 4-item ID-sorted pool shortlist, over every query. It checks plumbing and oracle upper bounds; its scores are **not a baseline**. Missing pool capacity and deliberately short generator output are distinguished.

`--max-candidates 100` runs the same synthetic check at full retrieval size and writes separate top-100 and final top-10 files; it is a performance/plumbing check, not a trained model.

The latest fold is not routine development data. Both build and evaluate require `--allow-holdout`; `FoldContext.load` independently requires `allow_holdout=True`. No holdout scores were inspected in Task 02. Keep it locked until model choices are finalized.
