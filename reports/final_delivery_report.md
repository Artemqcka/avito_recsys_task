# Финальная поставка — Tasks06–08

Выбрана и сохранена модель **E04_E05_fallback**. CSV готовы, независимо проверены; внешней публикации не было. Завершение: 2026-12-13T23:46:42.944711+03:00. Hard deadline:23:49 МСК.

Полный official inference Hybrid77 остановлен по измеренному времени: первые feature blocks занимали15–18с каждый, большинство блоков оставалось, завершение до deadline было неосуществимо. Проверенные fallback CSV сохранены. Прирост Hybrid77 мал и статистически не подтверждён; готовый E04+E05 выбран по качеству, eligibility и вычислительной осуществимости. Сохранены обученный Hybrid77 и все прежние артефакты. См. [решение по времени](final/hybrid_inference_budget.json).

| Fold | E05 actual NDCG@10 | Hybrid77 actual NDCG@10 | Δ | User bootstrap95% |
|---|---:|---:|---:|---:|
| dev_early | 0.152946 | 0.153468 | +0.000522 | -0.000695…+0.001700 |
| dev_late | 0.151963 | 0.152787 | +0.000823 | -0.000060…+0.001857 |

Прирост мал; доверительные интервалы нужно читать вместе с point estimates. Это development selection, не независимый holdout результат и не доказательство нейросетевого превосходства. Expanded E04 retrieval-control R@300=0.37483/0.36164, подготовленный hybrid pool≤300=0.37124/0.36509. Oracle для него0.38742/0.38112 — верхняя граница, не фактический NDCG. Expanded E04 ranker-control не обучался ради времени финальной выдачи. Holdout пропущен ради deadline; конфигурация frozen до возможного открытия, holdout labels не использовались.

Hybrid: E04(100)+E07(50)+SASRec A(150), dedup≤300,77 float32 predictors, GPU CatBoost YetiRank depth7/lr0.08, **489** деревьев. Число выбрано H−7 train →H−5 validation, затем refit на обоих ранних окнах; fit занял112.6с. Teacher A завершил training/selection к H−8; временная provenance и schema проверены. Labels присоединены отдельно; целые retrieved-positive ranking groups сохранены, target injection отсутствует. Dev scoring выполнен точно на всех positive groups с полными кандидатами; zero-label запросы сохранены в all-zero знаменателе. Признаки/score не зависят от dev labels; полный отрицательный dev matrix не материализовался ради deadline.

Финальная история≤H=−1000000 мкс, официальные requests_extra:539098 запросов, все anchors разрешились по текущему каталогу. Для query без event-context history используется только явно переданный anchor, без придуманного prefix. Сначала построен валидный fallback E04+E05; он сохранён локально в `submissions/fallback/` при замене на hybrid. Замеренный builder/export/scoring/CSV stage:822.1с; отдельный neural encode/search/write:336.1826250000013с (его prefix/statistics preparation измеряется отдельно в manifests). Это отдельные перекрывающиеся стадии, не сумма общего wall time. Полные журналы и timestamps в `reports/final/`. Все47 автоматических тестов прошли.

- `C:\Users\Artem\avito_recsys\avito_recsys_task\answer.csv`: 31,038 строк, 4,153,225 bytes, avoidable shortfalls=0, коротких допустимых списков=1.
- `C:\Users\Artem\avito_recsys\avito_recsys_task\answer_extra.csv`: 539,098 строк, 72,127,097 bytes, avoidable shortfalls=0, коротких допустимых списков=13.

Проверены UTF-8/header/CSV, точное множество request IDs, отсутствие дублей requests/items,≤10 IDs, непрерывные ranks, общая eligibility (catalog/context, anchor/prior messages), pool-size shortfalls. Stepik answer.csv≤5000000 bytes. Подписи SHA256: [final_csv_audit.json](final/final_csv_audit.json). Оба файла воспроизводимы командой из README.

Ограничения: current-catalog historical bias, globally cold neural items не находятся observed-only корпусом; metadata/OOV не различают одинаковые metadata. Новые модели не решают cold start. Компонентный benchmark Task05:p50/p95/p99≈25.8/39.0/59.1ms на1000 single requests с prepared stores, без нового ranker/full feature provider; это не full-service latency. Batch offline inference не является online SLA. Полный сервис, live ingestion/tombstones и обновления индексов не развёрнуты. Сохранённые CatBoost модели доступны в `models/`; большие data caches/raw/venv не входят в clean package. Публикация требует отдельного разрешения пользователя.
