# Task 05 — нейросетевой retrieval

Решение: сохранить E04+E05 как готовый fallback; для следующего ранжировщика подготовлен E04(100)+E07(50)+SASRec A(150), после удаления повторов ≤300 кандидатов. Это исследовательский вариант, его преимущество по фактическому NDCG пока не доказано. Простой расширенный E04 тоже нужно оставить в сравнении: R@300 **0.3748 / 0.3616**, нейросетевой пул **0.3712 / 0.3651**. Дополнительный размер пула объясняет значительную часть прироста относительно top100.

Все пары чисел ниже: dev_early / dev_late; текущий каталог, одинаковые полные когорты 504740 / 557859 запросов, из них 7689 / 8441 с целями. Основные числа — macro по положительным запросам. Метрики с нулём для пустых labels сохранены отдельно. Архитектура и источник выбраны с просмотром dev: эти оценки не являются независимым финальным тестом. Holdout закрыт; submissions не создавались.

## Измеренное качество и стоимость

E04 R@100 **0.3089 / 0.2969**, oracle **0.3236 / 0.3106**. Существующий E05 даёт фактический NDCG@10 **0.15295 / 0.15196** на неизменном E04. Oracle далее — верхняя граница при идеальном ранжировании; это не достигнутый NDCG.

| Источник | Native R@100 | E04∪source, ≤200 | E04∪source, ≤300 | Oracle NDCG ≤300 | Генерация, с |
|---|---:|---:|---:|---:|---:|
| E07 | 0.0656 / 0.0629 | 0.3220 / 0.3104 | 0.3241 / 0.3128 | 0.3389 / 0.3270 | 18 / 19 |
| E08 | 0.1097 / 0.1039 | 0.3518 / 0.3428 | 0.3723 / 0.3664 | 0.3887 / 0.3823 | 180 / 206 |
| E09 A | 0.1139 / 0.1125 | 0.3499 / 0.3452 | 0.3731 / 0.3670 | 0.3894 / 0.3830 | 236 / 265 |
| E10 | 0.1082 / 0.1075 | 0.3475 / 0.3426 | 0.3707 / 0.3640 | 0.3868 / 0.3798 | 238 / 255 |
| E09 C | 0.1053 / 0.0924 | 0.3424 / 0.3302 | 0.3636 / 0.3575 | 0.3795 / 0.3731 | 227 / 224 |

Union ≤200 = E04(100)∪source(100); ≤300 = E04(100)∪source(200), без refill после дедупликации. Native R@200/300 и все остальные метрики: [CSV](neural_retrieval/experiment_metrics.csv). E09 C — отдельный поздний teacher, отвергнут на обоих dev. Выгода SASRec A относительно pooling мала; убедительного доказательства пользы сложности Transformer нет. E10 с вспомогательным восстановлением уступает A, дальнейший tuning прекращён. Item2Vec не запускался: общий neural pipeline работает, измеренного вычислительного блокера нет.

При фиксированных 100 кандидатах: E07: 0.3161 / 0.3040; E08: 0.3173 / 0.3061; E09 A: 0.3182 / 0.3060; E10: 0.3166 / 0.3045. Правило сохраняет personal, затем до40 новых, затем оставшийся E04. Для SASRec A добавлено247/289 target-pairs, потеряно197/186; потерь ранее виденных целей нет. Поэтому для Task06 выбран расширенный пул с сохранением всех E04, а не замена его top100.

Расширенный E04-control: R@200 **0.3473 / 0.3323**, R@300 **0.3748 / 0.3616**, средний размер около300. Подготовленный пул с E07 и A: R **0.3712 / 0.3651**, oracle **0.3874 / 0.3811**, новых target-pairs **817 / 948**, потерь E04 — **0 / 0**. Пользовательский bootstrap, ΔR против control и 95% CI: dev_early: -0.0036 [-0.0096, 0.0033]; dev_late: +0.0035 [-0.002, 0.0093]. Нейросетевой пул после дедупликации обычно меньше бюджета; превосходство на обоих folds не установлено. Нельзя приписывать весь прирост нейросети. Индивидуальные метрики и уникальные item IDs — [same_budget_comparison.json](neural_retrieval/same_budget_comparison.json).

## Где появился сигнал

Для запросов, где все цели ранее не видены, R повышается с **0.1083 / 0.1041** у E04 до **0.1876 / 0.1911** у выбранного пула ≤300; расширенный E04-control даёт **0.1937 / 0.1865**. У SASRec native100 относительно E04 появляется508/639 новых пар и488/606 уникальных item IDs; native300 —1092/1191 новых пар. Это pair-counts, не macro-recall. Сегменты cold/rare/warm, anchor support, активность и seen/unseen лежат в `segments.csv` и `pair_segments.csv` соответствующих evaluation artifacts; пути собраны в [experiment_costs.csv](neural_retrieval/experiment_costs.csv).

Глобально холодных целей **3335 / 4109**: observed-only neural retrieval их не находит. На внутренней валидации полный каталог забивал выдачу одинаковыми metadata/OOV векторами:79.4% рекомендаций globally cold, R@100=0.0251. Ограничение корпуса observed-as-of при тех же весах дало0.1094. Это решение принято до dev; холодные цели остались в знаменателях. Холодный старт остаётся нерешённым. E07 ограничен старым anchor-restricted индексом: доступно только около27% выбранных seeds; перестройки графа не было.

## Данные, модель и временная корректность

H=−1000000 мкс. Teacher A обучен на H−14d/H−12d/H−10d, selection на H−9d с полным завершением labels к H−8d (−691201000000 мкс). Он допустим для ranker H−7d/H−5d и обоих dev. Epoch выбран только на фиксированных512 внутренних positive queries, retrieval по всему допустимому context; это шумная оценка. В dev обучающие labels не использованы. Планы B/C с более поздними окнами сохранены; C проиграл, для всех следующих срезов зафиксирован A, без refit на dev.

| Срез | Positive queries | Target pairs | Цели unseen | Цели globally cold |
|---|---:|---:|---:|---:|
| neural_d14 | 4,081 | 5,968 | 77.3% | 18.2% |
| neural_d12 | 4,370 | 6,346 | 76.3% | 18.3% |
| neural_d10 | 4,938 | 7,305 | 77.6% | 18.3% |
| neural_d9 | 5,119 | 7,628 | 77.7% | 18.9% |

Все eligible positives включены до какого-либо отбора E04, targets не добавляются в retrieval. Последние50 событий внутри контекста, chronological ties, anchor сохранён. PAD/OOV/MASK разделены. Общий item tower: ID32 + metadata microcategory/region/location +6 cutoff-safe статистик →64; ID dropout0.2 обучает OOV. Dictionary содержит18.7млн текущих catalog IDs без frequency-drop, поведенческий learned-ID путь только для697207 ранее обучавшихся IDs. Потерь targets из-за dictionary=0. Для не обученных IDs — OOV/metadata, без обещания различать одинаковые metadata.

Общий sampled contrastive loss: все positives/query против максимум64 уникальных negatives того же контекста (половина uniform observed, половина popularity по log event counts), без anchor/прежних messages/всех positives. In-batch negatives не используются. Коррекции sampling нет; это не unbiased full softmax. Pooling и causal обучены с одним бюджетом12 epochs; лучшие ранние checkpoints, у A epoch2. BF16 autocast, ID SparseAdam и отдельный AdamW: sparse gradients **не** означают sparse states —2.394GB weights +4.788GB optimizer states. Реальный peak около8GiB VRAM. GPU probe всех encoders:11–17тыс.query/s на малом словаре; реальные training traces дают примерно7–15тыс./s. Fit с внутренней проверкой и сохранением занимает35–65с, полная генерация по fold —3–4.5мин.

SASRec-style —2 causal layers,4 heads, final query token; это message-targeted адаптация [SASRec](https://arxiv.org/abs/1808.09781). E10 использует только доступный prefix, bidirectional attention и masked-history loss weight0.2, одна реконструируемая цель/query. Маскируются identity metadata/statistics/location/context и все вхождения masked target; anchor не маскируется. Заданная вероятность0.15 применяется к допустимым позициям, фактически около9% всех50 slots включая padding. Это message-aware адаптация [BERT4Rec](https://arxiv.org/abs/1904.06690).

Текущий каталог сохраняет известный historical snapshot bias; active-listing status в прошлом неизвестен. Behavioral statistics строго ≤T, нормировки фиксированы. Полный matched observed-universe rerun не выполнен в оставшееся время; observed-only корпус neural не является такой sensitivity-проверкой.

## Производительность и Task06

RTX5060Ti16GiB, system RAM≈16GiB, Windows/Python3.13, PyTorch2.13+cu130. По выбранному A: **1000** одиночных запросов, concurrency1, label-independent sample по размерам контекста и длине истории. Реальны lookup prefix/UI/graph/popularity, encode, context index load/search, eligibility, fusion и similarities всех кандидатов. GPU синхронизирован. Полный новый feature provider и новый CatBoost в benchmark **не включены**; их проверка остаётся Task06.

Candidate path p50/p95/p99 **25.8/39.0/59.1ms**; cold first encoding **820ms**, startup **6.5s**. RAM процесса **3.45GiB**, allocated GPU **2.70GiB**. Полный exact batch encode+search+filter+write около2100–2500query/s; это не online latency. Индексы: exact для≤2048, HNSW M16 для остальных, efConstruction80, efSearch1024; build **52.5s**, disk **2.36GB**, LRU1GiB, cache hits **43.6%**, misses входят в latency. ANN recall против exact: @100 **0.98325**, @300 **0.98822**; отдельная same-query CPU-exact проверка32 запросов —0.99656. EfSearch повышен один раз после плохого smoke-test при128. E04 online membership совпал1.0; batch/single embedding error=7.5e-08. Это локальный компонентный benchmark с подготовленными prefix/index stores, не SLA deployed сервиса.

Для Task06 сохранены два набора: **1,348,236 / 1,614,142** строк, **77 float32** predictors. ID ключи вне feature list, отсутствующие native scores/ranks=NaN, availability отдельно; cosine посчитан для **всех** кандидатов, включая E04-only. Labels в feature files отсутствуют; scope — все positive training queries, включая группы без найденных targets. Checkpoint hashes, cutoffs, source scores/ranks, E07 support, OOV и feature schema — [manifest registry](neural_retrieval/task06_feature_artifacts.json). Dev native source files и cutoff-safe encoder доступны, большие dev feature matrices следует строить по bucket/stream в Task06. Старый E05 на новом распределении не объявляется валидным.

Обновления production: offline statistics/vectors/indexes версионируются по model+catalog+cutoff; предполагается ежедневный полный refresh, prefix и messages обновляются по событиям. Новые IDs идут в OOV/metadata + popularity/freshness fallback до refresh; incremental listing index и deletion/message tombstones должны накладываться до выдачи. Online hard eligibility должен использовать актуальные context/deletion/message stores; bounded refill≤4096, при недостатке — прежний E04, при сбое neural — E04+E05. Daily refresh и live stores здесь спроектированы, ingestion/service не развёрнуты. Нет online training или полного event-log scan на запрос.

## Проверки, ограничения и следующий выбор

Автотесты: **45 passed**, ошибок/падений0; temporal/future mutation, provenance, masks/negative eligibility, label isolation, OOV, attention, checkpoint reload, search/ties/fusion и прежние regressions. Каждый full native output прошёл неизменный eligibility validator bounded batches с полным query coverage; sha256 в metrics manifests. [Artifact audit](neural_retrieval/artifact_audit.json) проверил selected checkpoint hashes, все77 feature dtypes, отсутствие duplicate pairs, finite similarities, timestamp guards, совпадение native/all-candidate cosine и неизменность прежних validation/baseline/ranker файлов относительно исходного src.zip. Новое raw-data хеширование не заявляется.

Зафиксированные сбои: unordered Arrow streaming нарушил исходную catalog mapping — исправлен ordered single-thread reader, старые caches не используются; full-population expanded control не уложился в1.5GB DuckDB — заменён точным query-local расчётом всех positive groups с исходным all-zero знаменателем. Ошибка SQL alias в control обнаружена и исправлена, метрики пересчитаны; ранние неверные числа не используются. Полная control candidate materialization отсутствует. GPU free-memory accounting между teachers исправлен освобождением allocator cache. Артефакты отвергнутых моделей сохранены; дополнительный hyperparameter search не выполнялся.

Рекомендация: в Task06 сравнить новый pool+CatBoost с expanded E04-control и неизменным E05; решение принимать по фактическому NDCG обоих dev, а не oracle. При жёстком deadline готовым решением остаётся прежний E04+E05. В23:06 МСК до уточнённого дедлайна23:49 оставалось43мин; новые research runs остановлены. Приготовленные train features снимают основной повторный preprocessing; новые dev features/ranker и финальный inference ещё требуют измерения, поэтому их время не выдаётся за установленный факт. Команды и контракты — [docs](../docs/neural_retrieval.md). Task05 завершён; holdout/финальные файлы остаются следующим разрешённым этапом.
