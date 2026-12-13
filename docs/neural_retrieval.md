# Task05: воспроизведение и передача в Task06

Результаты и решение: [отчёт](../reports/neural_retrieval_report.md), [summary](../reports/neural_retrieval/summary.json). Это retrieval stage: новый CatBoost, holdout и финальные CSV здесь не запускаются. Прежние `run_baseline.py` и `run_ranker.py` доступны без изменений.

## Окружение

Windows, Python3.13, RTX5060Ti16GiB. Зафиксированные версии — `requirements-neural.txt`. CUDA wheel устанавливается отдельно:

```powershell
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-neural.txt
```

Фактически использованный executable: `C:\Users\Artem\AppData\Local\Programs\Python\Python313\python.exe -X utf8`. В командах ниже `python` означает этот executable либо настроенный venv; Windows Store alias в этой машине не работает. DuckDB2.0.1 загружается из `.vendor` существующим bootstrap.

## Общие этапы

Нужны raw data и ранее построенные validation/baseline/ranker artifacts. `data/` исключён из Git. Каталог, checkpoints, vectors и indexes здесь сохраняются отдельно от raw. Seed2027. Точность GPU retraining и параллельного HNSW build не объявляется побитовой; сохранённые weights/shards и явное разрешение score ties воспроизводимы.

```powershell
python scripts/run_multi_anchor.py
python scripts/evaluate_neural_sources.py --sources reports/neural_retrieval/multi_anchor.json
python scripts/prepare_neural_snapshots.py
python scripts/prepare_neural_catalog.py
python scripts/probe_neural_retrieval.py
python scripts/prepare_neural_data.py
python scripts/prepare_neural_data.py --dev
python scripts/run_neural_retrieval.py --stage train --epochs 12
python scripts/run_neural_retrieval.py --stage sources
python scripts/run_neural_retrieval.py --stage evaluate
python scripts/evaluate_expanded_control.py
```

`run_neural_retrieval.py --stage all` объединяет prepare/train/sources/evaluate для трёх ранних encoders. E07, rolling sensitivity, serving benchmark и feature export — отдельные команды выше/ниже; `all` их не подразумевает. CLI12 epochs переопределяет стартовые3 в config и записывает реальный бюджет в checkpoint metadata. До масштабирования выполнялись probe и internal-only `diagnose_neural_corpus.py`: full catalog создавал слишком много одинаковых cold/OOV рекомендаций. Итоговый config использует observed-as-of corpus; все cold labels остаются в evaluation denominator. Начальные full-catalog probe artifacts сохранены, в полные dev сравнения не смешаны.

Структура: `snapshots/training_data/sequences/statistics` → общий `models.MessageRetriever` с `pooling`, `causal` или `bidirectional` encoder → `train/checkpoint` → `search/generate` → `evaluation`. `ann/online/benchmark` обслуживают тот же item tower, eligibility, normalization и fusion. Идентификаторы int64 signed; dictionary rows — внутренние lookup keys, не числовые predictors. Метки доступны только trainer/evaluator; `SequenceData.batch` передаёт encoder только prefix/context, признаки не зависят от labels.

Cache keys включают snapshot, config, dictionary/checkpoint/statistics provenance и producer hashes; manifests перечисляют зависимости. Изменяя общий helper, инвалидируйте зависимые artifacts, даже если wrapper не изменился. Accepted outputs перечислены в `source_registry.json`/`evaluation_registry.json`; `selection.json` — авторитетное решение. Не выбирайте checkpoint по самому свежему mtime.

## Временная стратегия

Teacher A: train H−14/12/10, internal validation H−9, completed selection labels H−8. Его разрешено использовать на H−7/H−5 и dev H−3/H−2. Teacher B: train H−12/10/8, validation H−7, использовать не раньше H−5. Teacher C: train H−10/8/6, validation H−5, использовать не раньше H−3. `checkpoint_guard` проверяет max(training label end, selection label end, vocabulary behavioral cutoff)≤query cutoff. При feature export дополнительно сверяются cutoff статистик и hash checkpoint native scores.

Поздние B/C уже обучены, C прошёл full dev и отвергнут. Их воспроизведение необязательно для применения выбранного A:

```powershell
python scripts/prepare_rolling_teachers.py --family both
python scripts/train_rolling_teachers.py --family both
```

Все teacher paths и traces сохранены в `teacher_registry.json`, включая A до обучения поздних вариантов. Чтобы вернуть выбранные pointers после sensitivity runs:

```powershell
python scripts/freeze_neural_selection.py
```

Это восстанавливает active causal training/source/result pointers A, сохраняет C и заново собирает фиксированный fusion-summary из target-pair evaluation artifacts. Никакого переобучения и holdout.

## Search и serving benchmark

Offline exact search: query batches128, item chunks8192, cosine после fp16 item-vector storage и float32 renormalization, score округляется6 знаков, tie — signed item ID. Query×полный каталог не создаётся. Корпус шардирован по microcategory/region, anchor и prior messages исключены до final topK. Малые pools≤2048 ищутся exact; большие — HNSW M16. Serving override1024/1GiB LRU задан в `configs/neural_serving.json`. Первая выдача overfetch, refill ограничен4096; недостаток не заполняется невалидными IDs.

```powershell
python scripts/build_neural_indexes.py --encoder causal --fold dev_early
python scripts/benchmark_neural_retrieval.py --encoder causal --fold dev_early --requests 1000 --ef-search 1024
```

Benchmark отклоняет index другого source/checkpoint. CSV requests содержит component timings, history/context sizes, cache misses, число кандидатов и refill. Есть exact-reference ANN audit и отдельный same-query CPU exact audit32. Sample label-independent, concurrency1, GPU synchronization; startup и cold encoding отдельно. Это реальный локальный candidate path с offline prefix/UI/edge/popularity stores и compute similarities всех fusion candidates. Новый CatBoost и его полный production feature provider отсутствуют, что записано в JSON; service/deletion ingestion не развёрнуты.

Production предполагает ежедневный versioned statistics/vector/index refresh и обновление user history/messages по событиям; новые объявления — OOV metadata + cutoff-safe popularity/freshness, до index refresh. Live listing deletions/context и message tombstones должны применяться перед выдачей. При недоступности neural — E04+E05. Нет online обучения, per-request event-log scan или полного каталога.

## Task06 feature artifacts

```powershell
python scripts/export_neural_ranker_features.py --frozen
```

Экспортирует H−7/H−5 с **A/A**, а не A/B. Все positive training query groups включены **до** отбора найденных positives. Фиксированный пул E04(100)+E07(50)+neural(150), dedup, ≤300; не применяется target injection и не теряются E04 candidates. `ranker_features.export` также принимает full dev `entry` и строит features по32 buckets; для больших dev Task06 должен обрабатывать их потоково, не загружать общий matrix в RAM. Full dev native sources и prefix/statistic artifacts уже сохранены.

Файлы: `task06_feature_artifacts.json` → `root/features/bucket_N.parquet`, `root/pool/parts/`, `root/similarities/`. Metadata keys `request_id,item_id,user_id` находятся вне77 float32 predictors. Сохраняются61 прежний feature и16 новых: E04/E07 ranks, E07 score/best-edge/support/seed count/availability; native neural rank/score/raw cosine; neural cosine **для каждого** fusion candidate; OOV, source availability, checkpoint age, history length/OOV fraction. Отсутствие native score/rank=NaN, не0. Никаких labels в feature files. Labels Task06 подсоединяет evaluator/trainer из соответствующего historical private context.

Новая candidate distribution требует нового ranker; E05 обучен на E04 top100. Для решения сравнить actual NDCG обоих dev для нового pool и расширенного E04-control с прежним E05. Сегменты по target-defined seen/cold не являются features. Current catalog исторически смещён; matched observed-universe rerun для neural не выполнен.

## Проверки и пересборка отчёта

```powershell
python scripts/test_neural_retrieval.py
python scripts/audit_neural_retrieval.py
python scripts/report_neural_retrieval.py
```

Тесты включают прежние validation/baseline/ranker regressions. Audit проверяет hashes выбранного checkpoint, schema/dtypes/finite similarities/уникальность candidate pairs и timestamp provenance реальных training exports, соответствие native/all-candidate similarity с явным допуском1e−4 для fp16/GEMM и неизменность прежнего кода относительно `src.zip`. Native outputs отдельно проверены штатным prediction validator bounded query-complete batches. Summary и отчёт строятся из сохранённых метрик; не запускают обучение или evaluation holdout.

Expanded-control metrics вычислены точно на всех positive queries с полным исходным all-zero denominator, но полный candidate файл control не сохранён из-за DuckDB OOM. Используйте `evaluate_expanded_control.py`; старый `run_expanded_control.py` — неуспешная full-materialization попытка и не рекомендуемая production команда. Не запускайте её перед дедлайном.
