# Task 03: target-aware sources and fixed hybrid

The baseline predicts future first messages, evaluated with the frozen Task 02 protocol. It is a diagnostic stage. It does not open holdout, train an advanced model, generate final submissions, or publish anything.

```powershell
python scripts/run_baseline.py
python scripts/diagnose_baseline.py
python scripts/test_baseline.py
```

Use the Python 3.13 interpreter documented in README if Windows `python` resolves to the Store alias. `--fold dev_early` / `--fold dev_late` runs one fold; `--config configs/baseline.json` selects fixed source and fusion settings. Only the two development folds are accepted. No dependency beyond the existing environment is added. The source modules consume `FoldContext` and never read labels. Diagnostics use private labels after predictions are frozen.

The main runner also exports hybrid features and diagnostics. `--skip-feature-export` / `--skip-diagnostics` skips those optional follow-up stages; `python scripts/export_baseline_features.py` and `python scripts/diagnose_baseline.py` can run them separately on saved results. No source/refit is needed for feature export or diagnostics.

## Inputs, duplicates, weights and cache

Feature fitting reads only the physically bounded `context.history`. Rows are deduplicated exactly on all seven event fields, in deterministic user buckets; legitimate repeated views at distinct times remain. Per-user/item aggregates contain view count v, favorite/message flags f/m, latest view/favorite/message times and first message time. Features map item IDs to the chosen catalog policy; unknown candidate category/region is excluded consistently. Raw history is never changed.

For T in microseconds and event ages in days, the weighted user-item support is:

```text
w_ui = ln(1 + min(v,10)) * 2^(-age_latest_view / 7)
       + 3*f * 2^(-age_latest_favorite / 14)
       + 6*m * 2^(-age_latest_message / 14)
S_i = sum_u w_ui
```

The coefficient 1 for views is implicit. Missing event terms contribute zero; no CTR or conversion probability is claimed. All times are <=T. Item statistics also retain distinct view/favorite/message users. The catalog's membership/metadata remains the explicit current-snapshot proxy from validation.

Feature caches use a snapshot-aware `FoldContext.artifact_key`, source-file hash and fixed configuration. Generated source lists and graph edges are reused across experiments. A stage is cached only after its completion marker; incomplete outputs are regenerated. Do not edit artifacts. To change source code or configuration, rerun the runner: affected keys differ. Native and graph artifacts for E03/E04 share the same keys within a run; fusion does not rebuild an index.

## Sources and experiments

| Experiment | Native ordering | Fallback |
|---|---|---|
| E01_reference | Distinct view-user count; weighted support breaks ties | Target support for no-view ties, then deterministic catalog-only order |
| E01_target | S_i descending | Catalog-only zero-support items |
| E02_history | Personal score below | E01_target, native items always first |
| E03_directional | Directed score below | E01_target, native items always first |
| E04_hybrid | Fixed weighted RRF of the three native sources | Popularity is one explicit source, including catalog-only fallback |

The reference is not advertised as a pure ID-tie view baseline: target-aware support is its documented secondary ordering. Item IDs have no numeric feature meaning; their signed order only resolves remaining ties and catalog-only fallback.

Popularity pools overfetch `101 + max_prior_message_exclusions_in_group`. After anchor and distinct user-message exclusions, enough items remain to fill 100 whenever the true eligible pool permits. Zero-score catalog items are retained to distinguish pool exhaustion from retrieval failure. Location is not an extra hard filter.

Personal candidates are the query buyer's previously viewed/favorited items in the eligible pool. All pre-T events are included, including after-anchor events. Let a be days since the latest view/favorite and L indicate location match:

```text
personal_score = (1 + 2*f + 0.3*ln(1+min(v,10))) * 2^(-a/3) * (1+0.15*L)
```

The exact duplicate rule applies to v. Favorite and event-type flags, counts, ages, location match and native score/rank are retained. Prior-message items are excluded by the same validation eligibility implementation.

Directed retrieval uses needed query anchors only, not a complete item-item matrix. For each user/catalog microcat/region, keep at most 60 anchor items ordered by latest view and at most 50 messaged target items ordered by first message (most recent first; signed ID ties). A valid pair uses the **latest pre-T view** of A and the **first pre-T message** of B, with `0 < message_time - view_time <= 24h`. This is a bounded approximation: a later view of A can hide an earlier valid transition. Timestamp ties are excluded, never interpreted as known order.

Each input has one row per user/item, so pair support c counts independent users. With d equal to the uncapped number of needed anchor items in that user/context:

```text
C_AB = sum_users sqrt(w_uA * w_uB) / sqrt(d) * exp(-gap_hours/6)
directional_score = C_AB / sqrt(S_A*S_B) * c/(c+3)
query_directional_score = directional_score * (1+0.15*location_match)
```

Both endpoint events and every support/normalization statistic are pre-cutoff. Historical messages of other buyers are valid evidence. Pair expansion is estimated before aggregation, split by anchor hash, and only top-400 edges/anchor are retained. Native top-100 is selected **after** buyer-specific eligibility. Missing/short native graph lists use the common popularity fallback; this is reported separately. A missing retained edge can reflect the time approximation, caps or top-L, not proof of no relationship. Per the user's priority clarification, symmetric co-occurrence is deferred rather than optimized in this stage.

Hybrid fusion is fixed, with no weight search:

```text
RRF = 3/(20 + personal_rank) + 2/(20 + directional_rank) + 0.5/(20 + popularity_rank)
```

Missing sources contribute zero. The union deduplicates by request/item; final ties use signed item ID. Top-10 is always a subset of the actual top-100. Both standalone sources and fusion use the same eligibility and candidate budget. Native coverage/fallback are measured separately so filled lists are not mistaken for native source quality.

## Artifacts and reuse for learned ranking

`reports/baseline/results.json` records model keys, configs via evaluator metadata, source/feature/index/output paths and metrics. `experiments.csv` contains the compact comparison. Each experiment retains the existing evaluator's per-query parquet and fixed segment CSV. Native source files retain raw source score/rank and source-specific features, not merely the fused ranking.

- `data/baseline_cache/<fold>/.../ui/*.parquet`: reusable user-item features.
- `.../item_support.parquet`: weighted and event-specific item support.
- `.../edges/*.parquet`: directional support, score, normalization, gap, edge rank.
- `data/baseline_sources/<fold>/.../{popularity,personal,directional}/*.parquet`: eligible native source lists; personal/directional lists have no silent fallback.
- `data/baseline_experiments/.../{candidates,final}.parquet`: compatible long predictions.
- `.../candidate_features/*.parquet` for the hybrid: per-source rank/score, membership via nullness, support, recency, repeat views, favorite and location flags plus fixed query features and fusion score. These files contain **no labels**.

Any later supervised ranker must train on earlier completed snapshots, then evaluate on untouched development labels. Do not train on the labels of the fold being scored. Future source implementations can keep the same context and output schema; no validation rewrite is needed.

Source diagnostics distinguish native coverage, standalone-with-fallback metrics, source union before truncation, actual top-100 recall, leave-one-source-out target coverage and oracle. Missed-target taxonomy includes prior buyer interaction, global cold/rare targets, retained directed edges, fusion loss and ranking loss. These are evaluator-side outputs. The user-cluster bootstrap is paired, seeded, and applies to the fixed historical cohorts; it does not remove catalog bias or prove leaderboard generalization.

## Optional observed-catalog sensitivity

```powershell
python scripts/sensitivity_baseline.py --fold dev_early
python scripts/sensitivity_baseline.py --fold dev_late
```

This matches query IDs using pre-cutoff policy outputs, then filters the **frozen current-trained** top-100 through observed eligibility and evaluates the separate observed labels. Original ordering is retained and top-10 is selected from the filtered candidates. There is no refit, new retrieval or target injection; some lists shorten despite sufficient pool capacity. Current-snapshot feature bias remains. The resulting scores describe a different label universe and must not be advertised as gains over primary metrics. Outputs and metadata are kept separately from the original validation artifacts.
