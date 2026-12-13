# Task 04: воспроизводимый supervised ranker

Основной отчёт: `reports/ranker_report.md`. Вся подготовка и оценка выполняются кодом, а результаты сохраняются в `reports/ranker/`.

```powershell
python -m pip install -r requirements-ranker.txt
python scripts/run_ranker.py
python scripts/test_ranker.py
```

В текущем Windows-окружении вместо `python` используется:

```powershell
& 'C:\Users\Artem\AppData\Local\Programs\Python\Python313\python.exe' -X utf8 scripts/run_ranker.py
```

Отдельные стадии для возобновления или исследования:

```powershell
python scripts/prepare_ranker.py
python scripts/build_ranker_training_data.py
python scripts/fit_ranker.py
python scripts/predict_ranker.py
python scripts/diagnose_ranker.py
python scripts/blend_ranker.py
python scripts/report_ranker.py
python scripts/make_ranker_notebook.py --execute
```

`prepare_ranker.py` создаёт отдельные срезы H−7d и H−5d, сохраняя прежние `FoldContext`, query construction, eligibility и E04 retrieval. Срез H−5d служит только хронологической валидацией для early stopping; после выбора числа деревьев оба ранних среза используются для итогового fit. Метки обоих dev-срезов доступны только evaluator и diagnostics. `validation/latest.json` не перезаписывается.

`ranker.features.transform_sql` одинаков для train и predict и не читает метки. Используется 61 числовой признак из `ranker.features.FEATURES`; `matrix` выбирает их в фиксированном порядке и преобразует в float32. Отсутствующие source scores/ranks и времена представлены NaN, отсутствие событий — нулём и отдельными флагами. `item_observed_age_days` измеряет время с первого наблюдённого события, а не возраст объявления. ID сохраняются исключительно как метаданные.

`ranker.data.build_training_data(root, snapshot)` сначала проверяет полную label-blind выдачу, затем отбирает целые группы с положительными и отрицательными кандидатами. Не добавляет targets и не семплирует negatives внутри выбранных групп. `load_training` проверяет пересечение request IDs между срезами и создаёт уникальные последовательные group IDs. Все группы имеют вес 1.

`ranker.model.train(root, manifests)` возвращает каталог с `model.cbm`, хронологическим selector, схемой, параметрами, fingerprints обучающих данных и importance. `MessageRanker.load(model_dir).predict(frame, source_signature=..., schema_version=...)` — интерфейс для готовых признаков любой query-complete партии. Изменение версии признаков или определения источников требует нового обучения и оценки. Новый retrieval должен иметь адаптер признаков и собственную provenance; текущая E04-обвязка намеренно отвергает несовместимые источники.

`ranker.predict.predict_fold` переиспользует существующие полные E04 top-100. Признаки и предсказания сохраняются по 32 полным user buckets. В pandas попадает только одна партия; DuckDB ограничен 1800 MB, spill разрешён. Сортировка: score по убыванию, signed item ID по возрастанию. Проверяется точное равенство membership с исходным top-100, затем прежний evaluator проверяет top-10, eligibility, дубликаты, неизвестные/пропущенные requests. Recall@100 и oracle дополнительно сравниваются с E04 с допуском 1e−12.

Кэши привязаны к cutoff, policy, источникам, схеме и коду соответствующей стадии; не перемещайте их между срезами вручную. Сохранённые пути в manifests абсолютные: при переносе на другую машину воспроизведите pipeline из исходных данных. Обучение GPU с фиксированным seed не гарантирует побитовое повторение; сохранённая модель, CPU scoring и tie-break воспроизводимы. GPU probe автоматически переходит к CPU при несовместимости, без ремонта окружения.

Основные артефакты:

- `reports/ranker/{training_plan,training_snapshots,training_datasets,model,results}.json` — provenance, группы, модель и полные оценки.
- `reports/ranker/{comparisons,segments,target_taxonomy,failure_cases,feature_distributions}.csv` — сравнения и диагностики.
- `reports/ranker/paired_bootstrap.json` — парный bootstrap по пользователям, 500 повторений, seed 2027.
- `reports/ranker/{tests,saved_model_checks,decision}.json` — регрессии, инварианты scoring и решение.
- `data/ranker_models/<key>/` — бинарная модель, selector, feature importance и schema в `model.json`.
- `data/ranker_predictions/<key>/<fold>/` — полная перестановка кандидатов, final top-10 и прежний evaluator output.

Этот pipeline ограничен Task 04: holdout закрыт, submission и публикация отсутствуют. Новую retrieval-модель следует проверять отдельным экспериментом, а не подменять membership внутри E05.

`configs/ranker_blend.json` задаёт единственную диагностическую альтернативу E05B: средний rank E05/E02 с весами 0.5/0.5, пропущенный E02 rank = 101. Она допускается только после обеих полных оценок E05. `alternatives.json` сохраняет полные метрики и парные bootstrap CI; замена E05 требует положительного нижнего CI на обоих срезах против E05, E02 и E04. Это выбор по development, не holdout-подтверждение. Чтобы воспроизвести только E05, используйте отдельные стадии до `diagnose_ranker.py` включительно.
