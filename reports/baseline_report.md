# Task 03 — baseline для будущего первого сообщения

**Вывод: E02 personal history — лучший baseline по точечному NDCG на обоих folds. E04 следует сохранить как candidate pool для learned ranking.** Перебирать веса RRF или симметричный ItemKNN сейчас менее обоснованно, чем проверить обучаемый ranker и затем условный message-trained retriever. Это решение о следующих экспериментах, не выбор классической финальной архитектуры.

Выполнены все пять конфигураций на полных current development cohorts: 504 740 / 557 859 запросов, 7689 / 8441 положительных. Query IDs, labels, cutoff, eligibility и evaluator Task 02 не менялись. Holdout закрыт. Сравнение — локальное proxy, не оценка Stepik: неизвестны точные active-status и empty-label aggregation, current snapshot содержит исторический bias.

## Измеренные результаты

N+ — provisional positive-query macro NDCG@10; Nall — zero-filled macro по всем queries. R10 относится к final top-10, R100 — к фактическим eligible candidates, O10 — candidate oracle. Все E02/E03 используют одинаковый E01_target fallback.

| Fold | Эксперимент | N+ | Nall | R10 | R100 | Hit@10 | O10 | Eval, с |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| early | E01 view-users reference | 0,013748 | 0,000209 | 0,02544 | 0,10207 | 0,03538 | 0,10819 | 36 |
| early | E01 target-aware popularity | 0,018861 | 0,000287 | 0,03458 | 0,12272 | 0,04656 | 0,12984 | 55 |
| early | E02 personal history | **0,143627** | **0,002188** | 0,19527 | 0,29967 | 0,23982 | 0,31386 | 45 |
| early | E03 directed + fallback | 0,021691 | 0,000330 | 0,03805 | 0,13711 | 0,05280 | 0,14525 | 47 |
| early | E04 fixed hybrid | 0,142258 | 0,002167 | 0,19803 | **0,30894** | 0,24268 | **0,32360** | 86 |
| late | E01 view-users reference | 0,010646 | 0,000161 | 0,02034 | 0,09384 | 0,02630 | 0,09898 | 79 |
| late | E01 target-aware popularity | 0,015911 | 0,000241 | 0,02953 | 0,11968 | 0,03827 | 0,12645 | 74 |
| late | E02 personal history | **0,142090** | **0,002150** | 0,18926 | 0,28772 | 0,23102 | 0,30104 | 89 |
| late | E03 directed + fallback | 0,022898 | 0,000346 | 0,03779 | 0,13166 | 0,04999 | 0,13939 | 49 |
| late | E04 fixed hybrid | 0,141018 | 0,002134 | 0,19368 | **0,29688** | 0,23658 | **0,31057** | 50 |

E02 превосходит target popularity на +0,12477 / +0,12618 NDCG: +662% / +793%. E04 уступает лучшему standalone на −0,00137 / −0,00107, одновременно добавляя около 0,0092 Recall@100. Парный user-cluster bootstrap, 500 повторов, seed=2027: интервалы E04−E02 равны [−0,00306; 0,00036] / [−0,00287; 0,00063]. Ноль внутри обоих: статистического превосходства одного над другим не заявляем. Веса после этого не подбирались. [Полная таблица и gains](baseline/experiments.csv).

## Что дают источники

| Native source | Coverage queries early/late | Native Recall@100 early/late | Target pairs только этого источника early/late |
|---|---:|---:|---:|
| Popularity | ≈100% / 100% | 0,12272 / 0,11956 | 759 / 744 |
| Personal | 61,93% / 62,42% | 0,22663 / 0,21720 | **1954 / 2126** |
| Directional | 38,68% / 39,08% | 0,03914 / 0,03529 | **193 / 205** |

Personal даёт 2019 / 2183 новых target/query пар сверх popularity, directional — 258 / 262. Последний столбец — leave-one-source-out потеря относительно полного union, а не отдельного E01. Personal имеет в среднем 7,01 / 7,16 native items, directional — 4,38 / 4,34. Около 99% запросов требуют **частичного** fallback до 100, что не означает отсутствия native signal.

Union содержит 3659 / 3847 target/query пар. Только одним/двумя/тремя источниками покрыто 2906/670/83 и 3075/700/72 пар. Неограниченный union target-fraction macro — 0,31633 / 0,30591; это **не Recall@100**. После fusion остаётся 3542 / 3690 пар, то есть потеря 117 / 157. Candidate membership после top-100 также сохранён. [Sources early](baseline/dev_early/sources.json), [late](baseline/dev_late/sources.json).

## Bottlenecks и сегменты

Для E04 ranking headroom `oracle−NDCG` = **0,18135 / 0,16955**, retrieval headroom `1−oracle` = 0,67640 / 0,68943. Unbounded union oracle — 0,33134 / 0,32016: потери top-100 truncation лишь 0,00773 / 0,00959. Внутри candidates 1489 / 1474 релевантных пар не дошли до top-10. Это аргумент за learned ranking, а не долгое ручное улучшение fusion.

Из 12 738 / 13 925 label-пар покупатель уже видел/избирал 2565 / 2769. Personal достаёт 2519 / 2713 из них; **большинство remaining targets ранее покупателем не наблюдались**. Глобально cold — 3335 / 4109, или 26,2% / 29,5% labels; ≤5 view-users имеют 5982 / 6848 targets. Cold-долю нельзя напрямую вычитать из query-macro NDCG headroom. Нейросеть не получит различающих признаков для полностью новых анонимных items автоматически.

Retained directed edge существует у 584 / 560 target-пар; отсутствие остальных рёбер не доказывает отсутствия поведенческой связи. Индекс использует latest-view approximation, caps и top-L. Для test-like запросов медиана истории — 128/131 событий, не глобальные девять: user-conditioned/sequence representation заслуживает отдельного эксперимента.

Выигрыш personal есть и на слабых anchors: early support≤5, 2176 positive queries, NDCG 0,14952 против popularity 0,00727. При <20 событиях у пользователя, 355 positive queries, — 0,17072 против 0,05661; у 100+ событий, 5643 positive queries, — 0,13177 против 0,01278. Для anchor age≤1h/1–3h/3–6h E02 даёт 0,14777/0,14281/0,14001. [Сегменты early](baseline/dev_early/segment_comparison.csv), [late](baseline/dev_late/segment_comparison.csv).

## Реализация, границы и ресурсы

Одна фиксированная конфигурация: веса view/favorite/message 1/3/6, decay half-life 7/14 дней; personal — recency 3 дня, favorite/repeat evidence и soft location boost. Exact duplicates убраны только из производных repeat features. Направление строго `latest view(A) < first message(B)`, gap≤24h; оба события≤T, ties не задают порядок. Caps 60 anchors/50 messages на user/context, 400 edges/anchor; RRF веса 3:2:0,5, k=20. Полные формулы и documented reference tie-break — [здесь](../docs/baseline.md), [config](../configs/baseline.json).

До temporal фильтра ограниченное расширение — 4,17 / 4,72 млн пар вместо полного quadratic join. Построение directed index заняло 27,5 / 30,5 с; сохранено 610 377 / 682 836 edges, около 94% с support=1. Caps сохранили >99,96% anchor UI и >99,5% message UI. Симметричный co-occurrence намеренно отложен по уточнённому приоритету; слабый результат этого bounded directed источника не исключает более сильный learned retrieval.

Cold core для двух folds — **37,8 минуты**; evaluation одного full top-100 — 36–89 с. Source DuckDB: 1500 MB/2 threads, evaluator: 2 GB/4 threads; измеренный process peak 2,10 GiB, GPU не использовался. Повтор полного CLI с cache — 5,96 с, model keys, метрики и mtime candidates совпали. Удалены 3,98 GB дублирующих staging-файлов; source scores, UI, edges, predictions и label-free candidate features сохранены.

**26/26 тестов пройдены**, включая прежние 19. Новые проверки: exact duplicates, scores, chronological isolation, independent-user support, overfetch при 130 exclusions, fallback, determinism и top-10 subset. Исправлен JOIN в диагностике нескольких targets/query; добавлен regression test и инварианты знаменателей. Основные predictions и evaluator этим не затронуты. [Tests](baseline/tests.json), [cold run](baseline/cold_run.json), [cache proof](baseline/cache_check.json).

Дополнительная matched observed sensitivity **замороженного current-trained E04**, без refit/допоиска: positive queries 6409 / 6746, NDCG 0,17144 / 0,17993, R100 0,37766 / 0,38588. Это другая label/universe задача, не улучшение модели; all-query NDCG почти прежний — 0,002177 / 0,002176. Полноценный исторический refit не выполнен. [Early](baseline/dev_early/observed_sensitivity.json), [late](baseline/dev_late/observed_sensitivity.json).

## Следующие два эксперимента

1. **CatBoost ranker на E04 candidates**, обученный на более ранних завершённых snapshots. Проверить nonlinear calibration personal score, intent/recency, source support и location; сравнивать NDCG на обоих current dev folds с E02, при неизменном Recall. Оценка памяти: 1 млн строк ×30 float32 ≈120 MB без categorical/обучающих накладных расходов. Прирост пока гипотеза, oracle — верхняя граница.
2. **Message-trained user-conditioned Two-Tower retrieval** для ранее не просмотренных, но глобально известных items. Проверять добавочный Recall и oracle сверх имеющегося union. Оценка: 7 млн item embeddings ×64×float32 ≈1,8 GB только weights; optimizer/gradients увеличат расход в несколько раз. Потребуются ограничение vocabulary/precision и фактический GPU benchmark. Не обещаем восстановления cold targets без дополнительных признаков.

Воспроизведение: `python scripts/run_baseline.py`; общие тесты: `python scripts/test_baseline.py`. [Код](../src/baseline/runner.py), [CLI](../scripts/run_baseline.py), [features export](../src/baseline/candidate_features.py), [ноутбук](../notebooks/03_baseline.ipynb). Формат predictions и validation API прежние. Holdout не открывался, submissions и публикаций нет.
