# Avito: рекомендации для будущего первого сообщения

**Финальная модель — E04 retrieval + E05 CatBoostRanker.** Оба файла готовы и независимо проверены:

- [answer.csv](answer.csv): **31 038 запросов, 4 153 225 bytes**, файл для Stepik, меньше 5 МБ.
- [answer_extra.csv](answer_extra.csv): **539 098 запросов, 72 127 097 bytes**, полный набор для репозитория.
- [Финальный отчёт](reports/final_delivery_report.md), [проверка CSV](reports/final/final_csv_audit.json), [решение и метрики](reports/final/delivery_decision.json).

CSV: UTF-8, заголовок `request_id,item_ids`, до 10 уникальных IDs через пробел, релевантные первыми. Проверены точное покрытие запросов, отсутствие дублей, eligibility и количество рекомендаций. Коротких списков 1 / 13; все вызваны действительно недостаточными допустимыми pools, лишних недостач нет. Невалидного padding нет. Внешней публикации не было.

## Задача и временная валидация

Цель — NDCG@10 будущих первых сообщений. Рекомендации находятся в той же микрокатегории и регионе; anchor и объявления с прежними сообщениями исключаются. Прежние просмотры и избранное допустимы, локация — мягкий признак.

H = max supplied history = −1 000 000 мкс. Development cutoffs: H−3d и H−2d; targets — eligible first messages в (T, T+24h]. Истории и статистики ограничены событиями ≤T, включая доступные события после anchor. Финальные предсказания используют доступную историю ≤H и официальный текущий каталог.

CatBoost обучается на ранних H−7d / H−5d: число деревьев выбирается на позднем из этих срезов, затем выполняется refit на обоих. Dev labels используются evaluator и документированным выбором решений, но не training, normalization, negatives, checkpoint selection или feature values. Holdout пропущен ради hard deadline; его labels не использовались для выбора и tuning.

## Эксперименты и выбор модели

| Решение | dev_early actual NDCG@10 | dev_late actual NDCG@10 |
|---|---:|---:|
| **Финальный E04 + E05**, 100 кандидатов | **0.152946** | **0.151963** |
| E04(100)+E07(50)+SASRec A(150) + Hybrid77 | 0.153468 | 0.152787 |

Это фактический macro NDCG по positive queries. Прирост Hybrid77 мал: +0.000522 / +0.000823; пользовательские bootstrap 95% CI: [−0.000695, +0.001700] / [−0.000060, +0.001857]. Интервалы включают ноль, статистическая значимость не заявляется. Development selection не является независимым финальным тестом.

Hybrid77 обучен и проверен на обоих dev: GPU CatBoost YetiRank, depth 7, learning rate 0.08, 489 деревьев, 77 float32 predictors. Использованы 2.96 млн подготовленных candidate rows и teacher A, обученный/выбранный до всех ranker label windows. Оценены точно все positive dev query groups с полными кандидатами; исходные zero-label запросы входят в отдельный all-zero denominator. Огромная feature matrix отрицательных dev запросов не материализовалась: их NDCG всегда ноль. Labels не влияют на feature values и scores.

**Почему финальный файл использует E05:** полный hybrid-инференс не укладывался в оставшееся время: первые feature blocks требовали 15–18 секунд каждый, большинство блоков ещё оставалось. Вычисление остановлено до замены проверенных CSV. Выбрано полностью завершённое, воспроизводимое решение E04+E05; обученный Hybrid77, dev predictions и neural artifacts сохранены для дальнейшей работы. [Измеренное ограничение времени](reports/final/hybrid_inference_budget.json).

Проверены multi-anchor directed retrieval, message-trained Two-Tower, causal SASRec-style и message-aware BERT4Rec-style в общем pipeline. Pooling близок к Transformer; поздний teacher C ухудшил обе оценки. Item2Vec не потребовался: shared neural pipeline работал. [Task05 report](reports/neural_retrieval_report.md), [Task04 report](reports/ranker_report.md).

E04 Recall@100 = 0.30894 / 0.29688. Hybrid pool ≤300: Recall = 0.37124 / 0.36509 и **oracle** NDCG = 0.38742 / 0.38112. Oracle — верхняя граница при идеальном ранжировании найденных целей, а не достигнутый NDCG. Same-budget expanded E04-control даёт Recall@300 = 0.37483 / 0.36164: большая часть прироста coverage объясняется бюджетом кандидатов. Превосходство neural retrieval на обоих folds не установлено. Expanded E04 ranker-control не обучался ради финальной поставки.

## Leakage prevention и ограничения

Teacher A: train H−14/12/10, internal validation H−9, selection labels завершены к H−8. Он допустим для обоих ranker-срезов. Labels присоединяются отдельно от predictors; raw IDs — ключи, а не числовые признаки. Ranking groups сохраняются целиком, targets не добавляются в retrieval. Проверяются schema, checkpoint hashes и возраст, signed-ID ties, PAD/OOV/MASK и shared eligibility.

Текущий каталог не является восстановленным историческим active-listing snapshot: historical catalog bias остаётся ограничением. Observed-only neural corpus не находит globally cold targets. OOV/metadata не различают объявления с одинаковыми metadata, ID embeddings не решают cold start. Behavioural statistics и нормировки cutoff-safe.

## Production: что измерено и что спроектировано

Offline: prefix/UI/statistics, directed graph, обучение, item vectors и context indexes. Online design: bounded history/message/listing lookup → query encoder → context exact/HNSW → eligibility/refill → feature lookup → CatBoost. Нет online training, полного event-log scan или query×catalog matrix на запрос.

Предполагаются versioned daily refresh и live message/deletion tombstones; ingestion и сервис здесь не развёрнуты. Новые listings до refresh требуют OOV/metadata + popularity/freshness fallback. При недоступности neural остаётся E04+E05.

RTX 5060 Ti 16 GiB, Windows/Python 3.13. Task05 candidate-path benchmark на 1000 label-independent single requests: p50/p95/p99 ≈ 25.8/39.0/59.1 ms; ANN Recall@300 против exact ≈ 0.9882; index build ≈ 52.5 s, disk ≈ 2.36 GB, LRU 1 GiB. Включены lookup, encoding/search/filter/fusion и candidate similarities. **Новый ranker и полный production feature provider не включены:** это компонентный benchmark, не full-service SLA. Offline batch throughput не является online latency. Полные времена финальной выдачи — в отчёте и manifests.

## Воспроизведение

Данные исходного задания разместить в `data/raw/{history,catalog,requests,requests_extra}.parquet`. Raw datasets, credentials, venv и большие caches не входят в Git/package. При переносе используйте новый workspace и пересоздайте manifests: архивные отчёты содержат локальные абсолютные пути.

```powershell
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-neural.txt
python scripts/build_validation.py
python scripts/run_baseline.py
python scripts/run_ranker.py
python scripts/generate_fallback_submission.py
python scripts/audit_final_submissions.py
```

В `models/fallback/` и `models/hybrid77/` сохранены CatBoost binaries и schema. Большие neural weights/item caches остаются локально в `data/` и воспроизводятся [Task05 командами](docs/neural_retrieval.md). Финальная стадия не повторяет neural training или retrieval research. Для полного исследования Hybrid77 при достаточном времени:

```powershell
python scripts/run_final_delivery.py
```

Resumable stages: `--stage fallback`, `train`, `dev`, `neural-inference`, `final`, `report`. Fallback создаётся первым. Не меняйте raw/config внутри частичного final cache; при смене данных используйте новый workspace. Official wide feature shards потребляются по bucket и удаляются как временные файлы; historical training artifacts сохранены.

```powershell
python scripts/test_neural_retrieval.py
python scripts/audit_final_submissions.py
python scripts/report_final_delivery.py --package
```

Прошли 47 тестов: temporal/future mutation, negatives/masks, provenance, OOV, search/ties/fusion, anchor-only prefix, checkpoint reload и прежние regressions. Независимый audit читает сами CSV и применяет общую eligibility; результат — `reports/final/final_csv_audit.json`.

Использованный executable: `C:\Users\Artem\AppData\Local\Programs\Python\Python313\python.exe -X utf8` (Windows Store alias там не работает). Seed 2027; GPU training и parallel HNSW build не гарантируют bitwise determinism. Saved weights, CPU scoring и signed-ID ties воспроизводимы.

`avito_delivery.zip` — clean source/docs/tests/configs/models/reports и оба CSV, без datasets/credentials/venv/cache. `answer_extra.csv` настроен на Git LFS в `.gitattributes`: перед первым `git add` выполните `git lfs install`; реальные CSV также есть в ZIP. Ничего не публикуется без отдельного разрешения пользователя.
