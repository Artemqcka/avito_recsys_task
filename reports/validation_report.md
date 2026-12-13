# Task 02 — временная валидация

**Конвейер готов для следующих модельных экспериментов.** Новому решению достаточно читать `FoldContext`, выдавать ranked top-100 и отдельно final top-10. Построение queries/labels, eligibility, метрики и сегменты переиспользуются. [API и команды](../docs/validation.md), [исполненный ноутбук](../notebooks/02_validation.ipynb).

## Основные выводы

1. Построены **1 062 599 основных development queries**, из них 16 130 непустых: около 1,52%. Пустые queries сохраняются; positive-query macro и zero-filled macro имеют разные знаменатели и записываются одновременно.
2. Выбор каталога существенно меняет labels. На одинаковых query IDs **26,5% / 29,7%** current-catalog target/query пар отсутствуют в observed-catalog labels. Ни одна политика не восстанавливает настоящую историческую активность; сравнение их сырых метрик не является сравнением одинаковых задач.
3. Query policy воспроизводит основные наблюдаемые свойства test: медиана anchor age около 2,7 часа, support 15–16 пользователей. Политика полного отбора main неизвестна; conditioning по будущим сообщениям не применяется.
4. **19 автоматических тестов пройдены.** Проверка на реальных данных обработала **50 450 686 candidate rows**; evaluator занял 61,1 с, пик процесса 2,10 GiB. Это синтетические списки, а не качество baseline.
5. Holdout имеет только конфигурацию/manifest: его данные и модельные scores не строились. Model API не содержит labels; четыре fold/policy snapshots имеют отдельные fingerprints и пространства model cache.

## Зафиксированный протокол

| Часть | Правило v1 |
|---|---|
| Cutoffs | H = −1 000 000 us; dev_early = H−3d, dev_late = H−2d, holdout = H−1d |
| Границы | Features ≤T; labels T < time ≤T+24h; anchors T−6h < time ≤T |
| Queries | Последний view на event user/microcat/region; ties: time DESC, signed item ASC, location ASC NULLS LAST |
| Anchor | Отсутствующий, неизвестный или несовпадающий catalog microcat/region исключается с отдельным счётчиком; location может различаться |
| Основной каталог | Фиксированный current snapshot: явно признанный future-snapshot bias |
| Sensitivity | Полный observed universe, latest metadata только из событий ≤T; latest null сохраняется |
| Eligibility | Один код для labels/предсказаний: та же microcat/region, не anchor, не prior-message item, присутствие в universe; view/favorite не запрещают рекомендацию |
| Labels | Distinct future user-item messages; eligibility по выбранному каталогу, без дополнительного фильтра event metadata |
| Nulls / duplicates | Не группировать неизвестные ключи, не импутировать; raw сохраняется, labels/exclusions дедуплицируются |
| Метрика | Provisional positive-query macro NDCG@10; дополнительно all-query macro, Recall@10/100, HitRate и candidate oracle |
| Неизвестные правила | Численный официальный cutoff, active-статус, агрегация empty labels; PDF требует 10 items, README разрешает до 10 — padding запрещён |

Правила и content/code fingerprints сохранены в [protocol](validation/ebf557cadb29f373/protocol.json) и [manifest](validation/latest.json). Все события после anchor, но до общего T доступны моделям. Для будущего supervised ranker нужно использовать более ранние snapshots с завершёнными label windows; текущие labels не являются обучающими данными оцениваемого fold.

## Полные development folds

| Fold / policy | History events | Queries / users | Непустых | Target/query pairs | Разных targets | Pools <10 |
|---|---:|---:|---:|---:|---:|---:|
| dev_early / current | 91 367 622 | 504 740 / 190 485 | 7689 | 12 738 | 11 722 | 10 |
| dev_late / current | 95 356 404 | 557 859 / 207 125 | 8441 | 13 925 | 12 733 | 10 |
| dev_early / observed | тот же префикс | 548 792 / 199 323 | 7269 | 11 703 | 10 871 | 12 |
| dev_late / observed | тот же префикс | 591 198 / 213 726 | 7331 | 11 445 | 10 720 | 12 |

После выбора последних view из основной когорты исключены 41 684 / 30 867 anchors вне current catalog, 2365 / 2469 с несовпавшими microcat/region и по три с неизвестными metadata. Отбор выполняется до чтения будущих labels; более ранний view вместо исключённого anchor не подставляется.

| Первый reason для future target/query пары | dev_early | dev_late |
|---|---:|---:|
| Всего до eligibility | 219 750 | 231 734 |
| Anchor | 1474 | 1535 |
| Вне каталога | 32 655 | 20 948 |
| Неизвестные metadata | 1601 | 1608 |
| Другая microcat/region | 171 279 | 193 712 |
| Прежнее сообщение | 3 | 6 |
| Принято | 12 738 | 13 925 |

Reasons взаимоисключающие, в приоритете shared eligibility. EDA event-metadata правило дополнительно потеряло бы 35 / 33 принятых labels; оно оставлено диагностикой. Минимальный допустимый current pool — три items. Короткие списки разрешены, shortage каталога отделяется от shortage генератора.

На matched cohort observed labels содержат 9367 / 9790 общих с current пар и 901 / 526 дополнительных; раздельные universes нельзя смешивать при оценке моделей. [Sensitivity](validation/ebf557cadb29f373/catalog_sensitivity.csv), [полные распределения labels](validation/ebf557cadb29f373/dev_early.json).

## Репрезентативность

Медиана pre-cutoff активности — 128/131 событий против 152 в main и 148 в extra; длина исторического префикса меньше. Медиана unique items/user — 89/91 против 105/102. Медиана queries/user равна единице во всех популяциях. Category TV-distance к main — 0,038/0,039, region — 0,024/0,021; к extra — 0,028/0,028 и 0,015/0,012.

Отдельные profiles main/extra близки по измеренным характеристикам, но это не раскрывает причину уменьшения 539 098 extra requests до 31 038 main. Предположение о label-conditioned selection не подтверждено; неизвестные test labels не используются. Основную когорту сохраняем, activity/support segments проверяем отдельно. [Profiles](validation/ebf557cadb29f373/cohort_profiles.json), [distances](validation/ebf557cadb29f373/distribution_distances.csv).

## Проверки, ресурсы и воспроизведение

Тесты покрывают T/T+1us/T+24h/beyond, after-anchor сообщения, разрешённые прежние views, signed IDs, ties, null/changed metadata, пустые labels и pools, дубликаты, строгие missing/extra requests, известный NDCG, отдельный Recall@100, oracle, source union, cache isolation и holdout guard. Future mutations меняют labels и оставляют pre-cutoff inputs неизменными. [Результаты 19/19](validation/tests.json), [проверки четырёх реальных contexts](validation/real_checks.json).

Smoke на обеих основных когортах с ≤3 dummy items прошёл; средние метрики не выдаются за baseline. Дополнительно full top-100 smoke на dev_early получил Recall@10 = 0,001866, Recall@100 = 0,017116, NDCG@10 = 0,001031, candidate oracle = 0,018610 — только подтверждение разделения стадий и корректности evaluator. Final shortfall был нулевым при доступном пуле; 10 коротких final-списков объясняются нехваткой items. [Машиночитаемый smoke](validation/smoke_summary.json).

Измерено: cold build ядра 123,7 с, диагностика 49,2 с; peak основного процесса 2,16 GiB при DuckDB limit 2 GB / 4 threads. Активный cache — 5,55 GiB с дедупликацией hard links; GPU не использовался. Повторный CLI build с cache — **2,87 с**, manifests совпали. Full top-100 evaluator — 61,1 с; подготовка dummy lists в это время не входит.

При разработке монолитная observed aggregation сильно spill-илась; заменена 32 item buckets без sampling. Full top-100 dummy generator достиг memory limit; исправлен обработкой 16 query batches. Завершённые прогоны успешны. [Cold log](validation/ebf557cadb29f373/cold_build_log.json), [cache check](validation/cache_check.json).

Команды из корня:

```text
python scripts/build_validation.py
python scripts/test_validation.py
python scripts/evaluate.py --context <context.json> --candidates <top100.parquet> --final <top10.parquet> --experiment-id <id> --output <new_directory>
```

На этом Windows `python` — неработающий alias; фактический Python 3.13.12 и команды указаны в [README](../README.md). Данные и EDA не изменены, модели не обучались, submission не создавался.

## Рекомендации для Task 03

1. Сравнивать будущий baseline по positive-query macro NDCG@10 на обоих current dev folds; рядом сохранять all-query macro, Recall@100 и фиксированные support/activity segments.
2. Для перспективных retrieval изменений проверять matched observed sensitivity и дополнительный target coverage источников; не приписывать смену label universe улучшению модели.
3. Holdout открывать однократно после выбора решения; абсолютную сопоставимость со Stepik уточнить по правилам активности и empty-label aggregation.
