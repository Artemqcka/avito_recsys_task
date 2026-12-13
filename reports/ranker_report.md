# Task 04 — supervised prediction первых сообщений

E05 устойчиво улучшает E02 и E04 на обоих полных dev-срезах: все четыре 95% bootstrap-интервала прироста выше нуля. Сохраняем E05 как текущий ranker, E04 — как retrieval, E02 — как fallback. NDCG@10 E05: 0.152946 / 0.151963. Ориентир 0.18 не достигнут на обоих срезах; остаток ranking gap показан ниже.

## Протокол и обучение

H = −1 000 000 µs. Dev early: H−3d, dev late: H−2d. Метки — первые допустимые сообщения в (T, T+24h]. Текущий каталог, eligibility, query cohorts и evaluator прежние. Holdout не открывался; submission и публикация отсутствуют.

| срез | cutoff, µs | конец labels, µs | positive queries | retrieved positive groups | train groups | строк | positive rows | Recall@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H−7d | -604801000000 | -518401000000 | 5593 | 2142 | 2142 | 214119 | 2574 | 0.325151 |
| H−5d | -432001000000 | -345601000000 | 6714 | 2645 | 2645 | 264342 | 3260 | 0.330514 |

Вместо трёх предложенных срезов взяты два, чтобы завершить полную оценку. Для early stopping обучение только H−7d, validation H−5d. После выбора **496 деревьев** модель переобучена на обоих ранних срезах: **4,787 групп, 478,461 строк**. Максимальный конец train labels -345601000000 строго раньше dev early -259201000000. Ни один dev не участвовал в fit, early stopping или выборе числа деревьев.

E04 полностью строится без меток на каждом cutoff отдельно. Затем выбираются целые группы с ≥1 retrieved positive и ≥1 negative; сохраняются все их E04 кандидаты до 100. Targets не добавляются. Исключено: -604801000000: 424,271 all-negative, 0 без negatives; -432001000000: 461,762 all-negative, 0 без negatives. Positive-query groups и группы с retrieved positives различаются: первая величина включает retrieval misses. Вес каждой группы 1; request IDs не пересекаются между срезами, CatBoost group IDs последовательны и уникальны.

Распределение целевых множеств и числа кандидатов в обучаемых группах:

| cutoff_us | statistic | median | p90 | p99 | maximum |
| --- | --- | --- | --- | --- | --- |
| -604801000000 | candidates | 100.000000 | 100.000000 | 100.000000 | 100 |
| -604801000000 | retrieved_positives | 1.000000 | 2.000000 | 4.000000 | 10 |
| -604801000000 | full_targets | 1.000000 | 3.000000 | 10.000000 | 36 |
| -432001000000 | candidates | 100.000000 | 100.000000 | 100.000000 | 100 |
| -432001000000 | retrieved_positives | 1.000000 | 2.000000 | 4.000000 | 10 |
| -432001000000 | full_targets | 1.000000 | 4.000000 | 11.000000 | 31 |

Параметры: `YetiRank`, task_type `GPU`, depth 7, learning_rate 0.08, seed 2027, L2 3. Исходный лимит 500 деревьев, patience 60; внутренний NDCG@10 только для хронологического selector. Он считается на trainable candidate groups и не равен основной метрике полной популяции. GPU probe успешен; ошибки GPU/fallback: `[]`. Bitwise повторение GPU обучения не гарантировано; сохранённая модель и CPU scoring воспроизводимы.

## Полная внешняя оценка

`+` — macro по запросам с ≥1 eligible label; `all0` — по всем запросам с нулями для пустых labels. Все остальные метрики таблицы — positive-query macro. Цель 0.18–0.22 была ориентиром, а не критерием отбора модели.

| fold | модель | NDCG@10 + | NDCG@10 all0 | Recall@10 | Recall@100 | Hit@10 | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev_early | E02_history | 0.143627 | 0.002188 | 0.195271 | 0.299667 | 0.239823 | 0.313857 |
| dev_early | E04_hybrid | 0.142258 | 0.002167 | 0.198029 | 0.308942 | 0.242684 | 0.323604 |
| dev_early | E05_CatBoostRanker | 0.152946 | 0.002330 | 0.209727 | 0.308942 | 0.256991 | 0.323604 |
| dev_late | E02_history | 0.142090 | 0.002150 | 0.189262 | 0.287718 | 0.231015 | 0.301044 |
| dev_late | E04_hybrid | 0.141018 | 0.002134 | 0.193682 | 0.296879 | 0.236583 | 0.310573 |
| dev_late | E05_CatBoostRanker | 0.151963 | 0.002299 | 0.204608 | 0.296879 | 0.249141 | 0.310573 |

| fold | сравнение | Δ NDCG | отн. прирост, % | 95% CI |
| --- | --- | --- | --- | --- |
| dev_early | E05 − E02_history | 0.009320 | 6.488849 | [0.007637; 0.011175] |
| dev_early | E05 − E04_hybrid | 0.010688 | 7.513345 | [0.009008; 0.012459] |
| dev_late | E05 − E02_history | 0.009873 | 6.948416 | [0.008120; 0.011634] |
| dev_late | E05 − E04_hybrid | 0.010945 | 7.761403 | [0.009182; 0.012654] |

Парный bootstrap: 500 повторений, seed 2027, ресемплируется пользователь целиком внутри fold. Измеряется разность query-macro NDCG. Dev folds и исторические окна пересекаются; это две проверки устойчивости во времени, не независимые выборки. Сегментные CI не оценивались.

| fold | все queries | positive queries | кандидатов | extra/missing | остаток oracle−E05 | доля закрытого ranking gap |
| --- | --- | --- | --- | --- | --- | --- |
| dev_early | 504740 | 7689 | 50451005 | 0/0 | 0.170657 | 0.058939 |
| dev_late | 557859 | 8441 | 55759545 | 0/0 | 0.158610 | 0.064551 |

Membership проверен двумя anti joins и числом строк против исходного E04; top-10 прошёл прежний strict evaluator. Recall@100 и oracle совпадают с E04 с допуском 1e−12. `доля закрытого ranking gap` = (E05−E04)/(oracle−E04). Oracle ограничивает эту конкретную выдачу; это не потолок всей задачи.

## Единственная фиксированная альтернатива

После первой полной оценки E05 (0.15295 на dev early) до оценки альтернативы задан один вариант: среднее рангов E05 и E02 с весами 0.5/0.5; если E04-кандидат отсутствует в E02 top-100, его E02 rank = 101. Только перестановка E04 top-100, без добавления targets и без перебора весов. Обе полные оценки E05 завершены перед запуском альтернативы. Это диагностический выбор по dev, не новая независимая оценка.

| fold | NDCG@10 + | NDCG@10 all0 | Recall@10 | Recall@100 | Hit@10 | Δ vs E05 | 95% CI vs E05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev_early | 0.149211 | 0.002273 | 0.205035 | 0.308942 | 0.251398 | -0.003736 | [-0.005089; -0.002322] |
| dev_late | 0.147020 | 0.002225 | 0.196476 | 0.296879 | 0.239071 | -0.004943 | [-0.006349; -0.003582] |

Blend не подтверждает устойчивое улучшение относительно E05 на обоих folds; сохраняем E05. Остальные парные CI, oracle, runtime и peak RAM: `reports/ranker/alternatives.json`. Recall@100 и oracle сверены с E04 с допуском 1e−12.


## Что использует модель

61 числовой float32-признак; source scores/ranks отсутствующего источника и ненаблюдаемые времена — NaN. Нулевые счётчики и явные флаги отделяют отсутствие события от отсутствия источника. Raw user/item/request IDs, категории как идентификаторы и метки не входят в матрицу. Одинаковый label-free SQL используется в train и inference.

Приоритетные группы: сохранённые source ranks/scores/support/RRF, история просмотров и избранного пользователя для каждого кандидата, recency и события после anchor до cutoff, активность в категории/регионе, location affinity, cutoff-safe глобальная и суточная популярность, сглаженные отношения message/view и favorite/view, время первого/последнего наблюдаемого события. Отдельный first-interaction timestamp пользователя и несколько дополнительных окон не добавлялись ради времени; observed item age не является возрастом объявления. Новые pair expansions не строились.

Полный список признаков: `hybrid_rank, anchor_support, user_events, user_items, eligible_pool_size, anchor_age_seconds, popularity_rank, popularity_score, view_users, favorite_users, message_users, personal_rank, personal_score, repeat_views, favorite, age_seconds, event_types, personal_location_match, directional_rank, directional_score, support, mean_gap_seconds, numerator, edge_rank, anchor_weighted_support, target_weighted_support, target_message_users, directional_location_match, fusion_score, has_personal, has_directional, has_popularity, source_count, only_popularity, global_view_users, global_favorite_users, global_message_users, global_weighted_support, globally_cold, message_view_ratio, favorite_view_ratio, candidate_location_match, prior_views, prior_favorite, prior_seen, view_age_hours, favorite_age_hours, last_intent_age_hours, intent_relative_to_anchor_seconds, history_score_all, context_items, context_views, context_favorites, context_recent_view_items, location_view_share, location_recent_view_share, item_observed_age_days, item_last_event_age_hours, item_recent_view_users, item_recent_favorite_users, item_recent_message_users`.

Top-12 importance (PredictionValuesChange, **не причинные эффекты**, признаки коррелируют):

| feature | importance |
| --- | --- |
| fusion_score | 21.207664 |
| hybrid_rank | 13.298926 |
| item_last_event_age_hours | 10.429847 |
| message_view_ratio | 9.827336 |
| personal_rank | 5.911867 |
| item_recent_message_users | 5.777420 |
| context_favorites | 3.456053 |
| item_recent_view_users | 3.286313 |
| repeat_views | 2.552485 |
| eligible_pool_size | 2.342365 |
| prior_views | 1.853518 |
| personal_score | 1.841922 |

Наибольшие значения у `fusion_score` и `hybrid_rank`: вместе 34.5% importance. В top-6 также присутствуют свежесть последнего события, сглаженный message/view proxy, personal rank и недавние сообщения. Это описывает использование информации моделью; отдельные источники и новые признаки не проверялись абляциями, поэтому их причинный вклад не установлен.

Примеры missingness и train/dev distributions:

| population | feature | sample_rows | missing_fraction | median | p90 |
| --- | --- | --- | --- | --- | --- |
| train_cutoff_-604801000000 | support | 214119 | 0.929044 | 1.000000 | 2.000000 |
| train_cutoff_-604801000000 | has_personal | 214119 | 0.000000 | 0.000000 | 1.000000 |
| train_cutoff_-604801000000 | has_directional | 214119 | 0.000000 | 0.000000 | 0.000000 |
| train_cutoff_-604801000000 | prior_seen | 214119 | 0.000000 | 0.000000 | 1.000000 |
| train_cutoff_-604801000000 | favorite_age_hours | 214119 | 0.968237 | 76.980278 | 336.330000 |
| train_cutoff_-604801000000 | item_recent_message_users | 214119 | 0.000000 | 0.000000 | 1.000000 |
| train_cutoff_-432001000000 | support | 264342 | 0.907226 | 1.000000 | 3.000000 |
| train_cutoff_-432001000000 | has_personal | 264342 | 0.000000 | 0.000000 | 1.000000 |
| train_cutoff_-432001000000 | has_directional | 264342 | 0.000000 | 0.000000 | 0.000000 |
| train_cutoff_-432001000000 | prior_seen | 264342 | 0.000000 | 0.000000 | 1.000000 |
| train_cutoff_-432001000000 | favorite_age_hours | 264342 | 0.968934 | 85.430694 | 378.058139 |
| train_cutoff_-432001000000 | item_recent_message_users | 264342 | 0.000000 | 0.000000 | 2.000000 |
| dev_early_hash_bucket_0 | support | 1626766 | 0.954771 | 1.000000 | 2.000000 |
| dev_early_hash_bucket_0 | has_personal | 1626766 | 0.000000 | 0.000000 | 0.000000 |
| dev_early_hash_bucket_0 | has_directional | 1626766 | 0.000000 | 0.000000 | 0.000000 |
| dev_early_hash_bucket_0 | prior_seen | 1626766 | 0.000000 | 0.000000 | 0.000000 |
| dev_early_hash_bucket_0 | favorite_age_hours | 1626766 | 0.992780 | 148.854721 | 475.080261 |
| dev_early_hash_bucket_0 | item_recent_message_users | 1626766 | 0.000000 | 0.000000 | 1.000000 |
| dev_late_hash_bucket_0 | support | 1719780 | 0.957818 | 1.000000 | 2.000000 |
| dev_late_hash_bucket_0 | has_personal | 1719780 | 0.000000 | 0.000000 | 0.000000 |
| dev_late_hash_bucket_0 | has_directional | 1719780 | 0.000000 | 0.000000 | 0.000000 |
| dev_late_hash_bucket_0 | prior_seen | 1719780 | 0.000000 | 0.000000 | 0.000000 |
| dev_late_hash_bucket_0 | favorite_age_hours | 1719780 | 0.992129 | 147.698761 | 474.601257 |
| dev_late_hash_bucket_0 | item_recent_message_users | 1719780 | 0.000000 | 0.000000 | 1.000000 |

Train distribution посчитана на всех строках выбранных supervised groups; dev — на неизменной hash(user_id)%32=0 партии без отбора по labels. Разница отражает и временной сдвиг, и selection bias обучаемых групп. Полные distributions всех признаков сохранены в CSV; это не доказательство отсутствия covariate shift.

## Сегменты и ошибки

| fold | dimension | segment | positive_queries | ndcg_model | ndcg_e04 | delta | recall100 | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev_early | prior_personal | all targets unseen | 5520 | 0.015090 | 0.009703 | 0.005387 | 0.108301 | 0.113683 |
| dev_early | prior_personal | any previously seen target | 2169 | 0.503783 | 0.479604 | 0.024179 | 0.819565 | 0.857841 |
| dev_early | target_support | all targets >5 viewers | 3508 | 0.231304 | 0.212711 | 0.018593 | 0.483959 | 0.493216 |
| dev_early | target_support | any globally cold target | 2444 | 0.024787 | 0.023123 | 0.001664 | 0.058346 | 0.079629 |
| dev_early | target_support | any target <=5 viewers | 1737 | 0.175020 | 0.167599 | 0.007421 | 0.308076 | 0.324338 |
| dev_early | target_source | directional target evidence | 251 | 0.226318 | 0.146501 | 0.079817 | 0.764267 | 0.818989 |
| dev_early | target_source | no retrieved target | 4816 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| dev_early | target_source | personal + directional target evidence | 160 | 0.551800 | 0.613125 | -0.061325 | 0.815332 | 0.869455 |
| dev_early | target_source | personal target evidence | 1980 | 0.507281 | 0.475839 | 0.031443 | 0.831658 | 0.869157 |
| dev_early | target_source | popularity only target evidence | 482 | 0.054966 | 0.034834 | 0.020133 | 0.843339 | 0.876717 |
| dev_early | candidate_count | 10-99 | 5 | 0.614624 | 0.702407 | -0.087784 | 1.000000 | 1.000000 |
| dev_early | candidate_count | 100 | 7684 | 0.152646 | 0.141894 | 0.010752 | 0.308493 | 0.323163 |
| dev_early | candidate_count | <10 | 0 | nan | nan | nan | nan | nan |
| dev_early | anchor_support | 6-20 | 2498 | 0.148557 | 0.139981 | 0.008576 | 0.287641 | 0.301471 |
| dev_early | anchor_support | <=5 | 2176 | 0.154279 | 0.147734 | 0.006545 | 0.286381 | 0.298441 |
| dev_early | anchor_support | >20 | 3015 | 0.155621 | 0.140192 | 0.015429 | 0.342874 | 0.360101 |
| dev_early | user_activity | 100+ | 5643 | 0.140329 | 0.130302 | 0.010027 | 0.286577 | 0.300197 |
| dev_early | user_activity | 20-99 | 1691 | 0.188928 | 0.175355 | 0.013572 | 0.369879 | 0.387722 |
| dev_early | user_activity | <20 | 355 | 0.182120 | 0.174657 | 0.007464 | 0.374195 | 0.390250 |
| dev_late | prior_personal | all targets unseen | 6155 | 0.016963 | 0.011092 | 0.005871 | 0.104083 | 0.108219 |
| dev_late | prior_personal | any previously seen target | 2286 | 0.515448 | 0.490841 | 0.024606 | 0.815978 | 0.855406 |
| dev_late | target_support | all targets >5 viewers | 3768 | 0.239727 | 0.220794 | 0.018934 | 0.485994 | 0.494286 |
| dev_late | target_support | any globally cold target | 2864 | 0.025885 | 0.023662 | 0.002224 | 0.055597 | 0.075597 |
| dev_late | target_support | any target <=5 viewers | 1809 | 0.168763 | 0.160650 | 0.008113 | 0.284965 | 0.299926 |
| dev_late | target_source | directional target evidence | 256 | 0.293885 | 0.192095 | 0.101790 | 0.803229 | 0.846282 |
| dev_late | target_source | no retrieved target | 5427 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| dev_late | target_source | personal + directional target evidence | 147 | 0.511735 | 0.566880 | -0.055146 | 0.776711 | 0.846058 |
| dev_late | target_source | personal target evidence | 2106 | 0.523784 | 0.493225 | 0.030559 | 0.831488 | 0.869358 |
| dev_late | target_source | popularity only target evidence | 505 | 0.057766 | 0.037809 | 0.019957 | 0.861469 | 0.890413 |
| dev_late | candidate_count | 10-99 | 0 | nan | nan | nan | nan | nan |
| dev_late | candidate_count | 100 | 8441 | 0.151963 | 0.141018 | 0.010945 | 0.296879 | 0.310573 |
| dev_late | candidate_count | <10 | 0 | nan | nan | nan | nan | nan |
| dev_late | anchor_support | 6-20 | 2733 | 0.150477 | 0.142126 | 0.008351 | 0.284522 | 0.297698 |
| dev_late | anchor_support | <=5 | 2338 | 0.147642 | 0.143282 | 0.004360 | 0.269426 | 0.281611 |
| dev_late | anchor_support | >20 | 3370 | 0.156166 | 0.138549 | 0.017617 | 0.325947 | 0.341107 |
| dev_late | user_activity | 100+ | 6343 | 0.142266 | 0.131194 | 0.011071 | 0.277664 | 0.291080 |
| dev_late | user_activity | 20-99 | 1720 | 0.184425 | 0.174312 | 0.010113 | 0.360246 | 0.375491 |
| dev_late | user_activity | <20 | 378 | 0.166980 | 0.154368 | 0.012611 | 0.330978 | 0.342283 |

У запросов, где все targets новые для пользователя, NDCG остаётся лишь 0.01509 / 0.01696, а Recall@100 — 0.108 / 0.104. Для запросов хотя бы с одним ранее виденным target NDCG около 0.50–0.52. Поэтому одного переупорядочивания текущих кандидатов недостаточно. Улучшение не равномерно: на пересечении personal и directional target evidence Δ NDCG равен -0.06133 / -0.05515; это небольшие сегменты, статистическая значимость отдельно не проверялась.

`prior_personal`, `target_support`, `target_source` определены по будущим targets только для диагностики. Query может содержать несколько типов targets: приоритет холодных/редких применяется к любому target, source evidence агрегируется по targets. Это не inference-признаки. `cold` — нет исторических глобальных событий, `rare` — ≤5 исторических viewers. Anchor support, user activity и candidate count берутся из прежнего контекста/evaluator.

| fold | target_pairs | not_retrieved | retrieved_below_top10 | retrieved_top10 | e04_top10 | promoted_to_top10 | demoted_from_top10 | missed_seen | missed_cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev_early | 12738 | 9196 | 1357 | 2185 | 2053 | 199 | 67 | 47 | 3335 |
| dev_late | 13925 | 10235 | 1335 | 2355 | 2216 | 206 | 67 | 63 | 4108 |

Ошибки разделены на отсутствие target в retrieval и попадание ниже top-10. `reports/ranker/failure_cases.csv` содержит по 10 крупнейших потерь/выигрышей query NDCG на fold с метаданными сегментов; `reports/ranker/<fold>/target_diagnostics.parquet` — каждую целевую пару и позиции E04/E05. Эти локальные диагностические IDs не использовались при обучении. Случаи не отбирались для изменения модели после просмотра dev.

## Ресурсы, воспроизводимость и ограничения

GPU NVIDIA RTX 5060 Ti 16 GB; GPU memory fraction 0.55. RAM машины 15.78 GiB; перед Task 04 было доступно около 5.67 GiB, диск около 101.8 GiB. DuckDB features/scoring 1800MB, 2 потока; source generator 1500 MB/2 потока, CatBoost 6 CPU threads. pandas обрабатывает одну query-complete партию, а не 50M+ строк целиком. Peak RAM — high-water mark отдельного процесса, включая evaluator, не сумма одновременно работающих программ.

| этап | секунд | peak process RAM, GiB |
| --- | --- | --- |
| dev_early features + scoring | 371.504600 | 3.213257 |
| dev_late features + scoring | 228.197415 | 3.213257 |
| selector + refit | 32.983077 | 1.993122 |
| dev_early external evaluation | 36.942763 | включён в peak процесса scoring |
| dev_late external evaluation | 48.425984 | включён в peak процесса scoring |

Подготовка двух полных ранних retrieval snapshots заняла примерно 23 минуты (первичный запуск 18:28–18:51 MSK 13.12.2026). Повторные cache hits перезаписывают stage timing logs; приведённые времена fit/scoring относятся к фактическому fit/scoring, а не полному cold run. Модель, schema, параметры, seed, snapshot manifests и predictions сохранены. Проверки: **32 тестов, errors 0, failures 0**, включая прежние regression tests; дополнительно production saved-model проверки label/ID isolation и равенства batch/whole-frame scoring в `saved_model_checks.json`.

Команда полного воспроизведения: `python scripts/run_ranker.py`; отдельные стадии и контракты — [docs/ranker.md](../docs/ranker.md). Модель: `C:\Users\Artem\avito_recsys\avito_recsys_task\data\ranker_models\d96a9435ee7d5d3a/model.cbm`; schema/provenance — `model.json` рядом. Метрики и сравнения — `reports/ranker/results.json`, `comparisons.csv`, `paired_bootstrap.json`. Проверка исходных данных и кода — `reports/ranker/integrity.json`.

Сохраняются current-catalog historical bias, неизвестность официальной агрегации empty-label queries, перекрытие пользователей между временными срезами, небольшой объём обучаемых positive groups и selection bias от retrieved positives. Отсутствующая directed edge не доказывает отсутствие связи: действуют прежние caps/latest-view/top-L. Срезы не являются независимыми пользователями. Изменение retrieval distribution потребует свежих train candidates, обучения и полной оценки; текущую модель нельзя автоматически считать валидной на другом пуле.

E06 classifier не запускался. Выполнена только одна заранее фиксированная rank-blend диагностика, без ручной настройки весов. Нейросети в Task 04 не обучались. Holdout остаётся закрытым. Итоговый выбор: **E05_CatBoostRanker**.

## Решение для Task 05

Принимаем E05_CatBoostRanker, поскольку улучшение подтверждено на обоих dev относительно E02 и E04. Следующая гипотеза — retrieval новых для пользователя targets по его недавней истории, с обучением на первых сообщениях. Простой рост personal cap имеет небольшой измеренный резерв: вне E04 осталось лишь 47/63 ранее просмотренных или избранных target pairs (Task 03, те же кандидаты).

Для ближайшего ограниченного запуска рекомендуем более дешёвый **multi-anchor view→message retrieval**: применить уже готовый направленный индекс к последним 5 views/favorites пользователя в допустимом контексте и объединить кандидатов. Один заранее заданный способ агрегации, лимит 15–20 минут, без расширения pair graph и перебора fusion weights. Сначала измерить новые target hits, Recall@100/200 и oracle на обоих dev, затем обучать ranker на новом пуле.

Если этого недостаточно, следующий отдельный эксперимент — небольшой message-trained two-tower/contrastive retrieval на тех же ранних окнах: недавние views/favorites как user context, negatives внутри категории/региона, бюджет одного запуска 20–30 минут. Для globally cold items нужен отдельный путь: ID-only item embeddings их не решат. Эти варианты не реализованы в Task 04; оставшийся oracle gap также показывает, что ranking ещё не исчерпан.
