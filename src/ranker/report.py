"""Render the Russian decision report from saved experiment artifacts."""
import json
from pathlib import Path
import pandas as pd


def table(rows,columns):
    def cell(v):
        if isinstance(v,float):return f'{v:.6f}'
        return str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
      ['| '+' | '.join(cell(r.get(c,'')) for c in columns)+' |' for r in rows])


def render(root):
    root=Path(root);out=root/'reports/ranker'
    read=lambda name:json.loads((out/name).read_text(encoding='utf-8'))
    model=read('model.json');results=read('results.json');decision=read('decision.json')
    datasets=read('training_datasets.json');bootstrap=read('paired_bootstrap.json')
    baseline=json.loads((root/'reports/baseline/results.json').read_text(encoding='utf-8'))
    robust=decision['robust_improvement_vs_E02_and_E04']
    lead=('E05 устойчиво улучшает E02 и E04 на обоих полных dev-срезах: все четыре 95% bootstrap-интервала прироста выше нуля. '
      'Сохраняем E05 как текущий ranker, E04 — как retrieval, E02 — как fallback.' if robust else
      'Устойчивое улучшение относительно обоих baseline на двух срезах не подтверждено. Сохраняем E02 как fallback и E04 retrieval; '
      'результаты E05 требуют рассмотрения по обоим срезам, без выбора по training metric.')
    values=[r['metrics']['ndcg10_positive_macro'] for r in results]
    lead+=' NDCG@10 E05: '+ ' / '.join(f'{v:.6f}' for v in values)+'. '
    lead+=('Ориентир 0.18 достигнут на обоих срезах.' if min(values)>=.18 else
      'Ориентир 0.18 не достигнут на обоих срезах; остаток ranking gap показан ниже.')
    metrics=[];coverage=[];windows=[];gains=[]
    for d in datasets:
        s=d['statistics']
        windows.append({'срез':f'H−{round((-1_000_000-d["cutoff_us"])/86_400_000_000)}d',
          'cutoff, µs':d['cutoff_us'],'конец labels, µs':d['label_end_us'],
          'positive queries':s['positive_label_queries'],'retrieved positive groups':s['retrieved_positive_queries'],
          'train groups':s['training_groups'],'строк':int(s['training_rows']),
          'positive rows':int(s['training_positive_rows']),'Recall@100':s['candidate_recall100_positive_macro']})
    for r in results:
        refs={b['experiment']:b for b in baseline if b['fold']==r['fold']}
        for name,m in [(n,refs[n]['metrics']) for n in ['E02_history','E04_hybrid']]+[('E05_CatBoostRanker',r['metrics'])]:
            metrics.append({'fold':r['fold'],'модель':name,'NDCG@10 +':m['ndcg10_positive_macro'],
              'NDCG@10 all0':m['ndcg10_all_zero_macro'],'Recall@10':m['recall10_positive_macro'],
              'Recall@100':m['recall100_positive_macro'],'Hit@10':m['hitrate10_positive_macro'],
              'oracle':m['candidate_oracle_ndcg10_positive_macro']})
        m=r['metrics'];e04=refs['E04_hybrid']['metrics']
        for name in ['E02_history','E04_hybrid']:
            value=refs[name]['metrics']['ndcg10_positive_macro'];b=bootstrap[f'{r["fold"]}/E05_minus_{name}']
            gains.append({'fold':r['fold'],'сравнение':f'E05 − {name}','Δ NDCG':m['ndcg10_positive_macro']-value,
              'отн. прирост, %':100*(m['ndcg10_positive_macro']/value-1),
              '95% CI':f'[{b["interval95"][0]:.6f}; {b["interval95"][1]:.6f}]'})
        coverage.append({'fold':r['fold'],'все queries':m['queries'],'positive queries':m['positive_queries'],
          'кандидатов':r['membership_checks']['scored_rows'],'extra/missing':f'{r["membership_checks"]["extra"]}/{r["membership_checks"]["missing"]}',
          'остаток oracle−E05':m['candidate_oracle_ndcg10_positive_macro']-m['ndcg10_positive_macro'],
          'доля закрытого ranking gap':(m['ndcg10_positive_macro']-e04['ndcg10_positive_macro'])/
            (m['candidate_oracle_ndcg10_positive_macro']-e04['ndcg10_positive_macro'])})
    imp=pd.read_csv(Path(model['model_dir'])/'feature_importance.csv')
    dist=pd.read_csv(out/'feature_distributions.csv')
    focus=['prior_seen','has_personal','has_directional','favorite_age_hours','support','item_recent_message_users']
    distribution=dist[dist.feature.isin(focus)].to_dict('records')
    seg=pd.read_csv(out/'segments.csv')
    selected=seg[seg.dimension.isin(['prior_personal','target_support','target_source','anchor_support','user_activity','candidate_count'])]
    unseen=seg[(seg.dimension=='prior_personal')&(seg.segment=='all targets unseen')]
    overlap=seg[(seg.dimension=='target_source')&(seg.segment=='personal + directional target evidence')]
    tax=pd.read_csv(out/'target_taxonomy.csv')
    resources=[{'этап':r['fold']+' features + scoring','секунд':r['feature_and_scoring_seconds'],
      'peak process RAM, GiB':r['process_peak_ram_bytes']/2**30} for r in results]
    resources.append({'этап':'selector + refit','секунд':model['runtime_seconds'],
      'peak process RAM, GiB':model['process_peak_ram_bytes']/2**30})
    resources.extend({'этап':r['fold']+' external evaluation','секунд':r['evaluation_seconds'],
      'peak process RAM, GiB':'включён в peak процесса scoring'} for r in results)
    groups=pd.read_csv(out/'training_group_distributions.csv')
    excluded='; '.join(f'{d["cutoff_us"]}: {d["statistics"]["excluded_all_negative_groups"]:,} all-negative, '
      f'{d["statistics"]["excluded_no_negative_groups"]} без negatives' for d in datasets)
    params=model['actual_params'];tests=read('tests.json')
    alternative_text=''
    if (out/'alternatives.json').exists():
        alt=read('alternatives.json');arows=[]
        for r in alt['results']:
            b=alt['paired_bootstrap'][r['fold']+'/E05'];m=r['metrics']
            arows.append({'fold':r['fold'],'NDCG@10 +':m['ndcg10_positive_macro'],
              'NDCG@10 all0':m['ndcg10_all_zero_macro'],'Recall@10':m['recall10_positive_macro'],
              'Recall@100':m['recall100_positive_macro'],'Hit@10':m['hitrate10_positive_macro'],
              'Δ vs E05':b['query_macro_delta'],
              '95% CI vs E05':f'[{b["interval95"][0]:.6f}; {b["interval95"][1]:.6f}]'})
        alternative_text='''## Единственная фиксированная альтернатива

После первой полной оценки E05 (0.15295 на dev early) до оценки альтернативы задан один вариант: среднее рангов E05 и E02 с весами 0.5/0.5; если E04-кандидат отсутствует в E02 top-100, его E02 rank = 101. Только перестановка E04 top-100, без добавления targets и без перебора весов. Обе полные оценки E05 завершены перед запуском альтернативы. Это диагностический выбор по dev, не новая независимая оценка.

'''+table(arows,['fold','NDCG@10 +','NDCG@10 all0','Recall@10','Recall@100','Hit@10','Δ vs E05','95% CI vs E05'])+'\n\n'
        alternative_text+=('Фиксированный blend устойчиво лучше E05 и baseline на обоих folds; выбираем E05B_fixed_rank_blend.' if alt['replace_E05'] else
          'Blend не подтверждает устойчивое улучшение относительно E05 на обоих folds; сохраняем E05.')
        alternative_text+=' Остальные парные CI, oracle, runtime и peak RAM: `reports/ranker/alternatives.json`. Recall@100 и oracle сверены с E04 с допуском 1e−12.\n'
        if alt['replace_E05']:
            lead='Лучший вариант — фиксированный rank blend E05/E02: NDCG@10 '+ ' / '.join(
              f'{r["metrics"]["ndcg10_positive_macro"]:.6f}' for r in alt['results'])+'. '
            lead+='Он улучшает E05, E02 и E04 на обоих dev с положительными парными 95% CI. '
            lead+='E05 сохранён как обученная модель, E04 — retrieval, E02 — fallback. Ориентир 0.18 не достигнут.'
    text=f'''# Task 04 — supervised prediction первых сообщений

{lead}

## Протокол и обучение

H = −1 000 000 µs. Dev early: H−3d, dev late: H−2d. Метки — первые допустимые сообщения в (T, T+24h]. Текущий каталог, eligibility, query cohorts и evaluator прежние. Holdout не открывался; submission и публикация отсутствуют.

{table(windows,['срез','cutoff, µs','конец labels, µs','positive queries','retrieved positive groups','train groups','строк','positive rows','Recall@100'])}

Вместо трёх предложенных срезов взяты два, чтобы завершить полную оценку. Для early stopping обучение только H−7d, validation H−5d. После выбора **{model['selection']['best_iterations']} деревьев** модель переобучена на обоих ранних срезах: **{model['training_groups']:,} групп, {model['training_rows']:,} строк**. Максимальный конец train labels {model['max_training_label_end_us']} строго раньше dev early {model['earliest_development_cutoff_us']}. Ни один dev не участвовал в fit, early stopping или выборе числа деревьев.

E04 полностью строится без меток на каждом cutoff отдельно. Затем выбираются целые группы с ≥1 retrieved positive и ≥1 negative; сохраняются все их E04 кандидаты до 100. Targets не добавляются. Исключено: {excluded}. Positive-query groups и группы с retrieved positives различаются: первая величина включает retrieval misses. Вес каждой группы 1; request IDs не пересекаются между срезами, CatBoost group IDs последовательны и уникальны.

Распределение целевых множеств и числа кандидатов в обучаемых группах:

{table(groups.to_dict('records'),groups.columns.tolist())}

Параметры: `{params['loss_function']}`, task_type `{params['task_type']}`, depth {params['depth']}, learning_rate {params['learning_rate']}, seed {params['random_seed']}, L2 {params['l2_leaf_reg']}. Исходный лимит {model['config']['iterations']} деревьев, patience {model['config']['early_stopping_rounds']}; внутренний NDCG@10 только для хронологического selector. Он считается на trainable candidate groups и не равен основной метрике полной популяции. GPU probe успешен; ошибки GPU/fallback: `{model['gpu_attempts']}`. Bitwise повторение GPU обучения не гарантировано; сохранённая модель и CPU scoring воспроизводимы.

## Полная внешняя оценка

`+` — macro по запросам с ≥1 eligible label; `all0` — по всем запросам с нулями для пустых labels. Все остальные метрики таблицы — positive-query macro. Цель 0.18–0.22 была ориентиром, а не критерием отбора модели.

{table(metrics,['fold','модель','NDCG@10 +','NDCG@10 all0','Recall@10','Recall@100','Hit@10','oracle'])}

{table(gains,['fold','сравнение','Δ NDCG','отн. прирост, %','95% CI'])}

Парный bootstrap: 500 повторений, seed 2027, ресемплируется пользователь целиком внутри fold. Измеряется разность query-macro NDCG. Dev folds и исторические окна пересекаются; это две проверки устойчивости во времени, не независимые выборки. Сегментные CI не оценивались.

{table(coverage,['fold','все queries','positive queries','кандидатов','extra/missing','остаток oracle−E05','доля закрытого ranking gap'])}

Membership проверен двумя anti joins и числом строк против исходного E04; top-10 прошёл прежний strict evaluator. Recall@100 и oracle совпадают с E04 с допуском 1e−12. `доля закрытого ranking gap` = (E05−E04)/(oracle−E04). Oracle ограничивает эту конкретную выдачу; это не потолок всей задачи.

{alternative_text}

## Что использует модель

61 числовой float32-признак; source scores/ranks отсутствующего источника и ненаблюдаемые времена — NaN. Нулевые счётчики и явные флаги отделяют отсутствие события от отсутствия источника. Raw user/item/request IDs, категории как идентификаторы и метки не входят в матрицу. Одинаковый label-free SQL используется в train и inference.

Приоритетные группы: сохранённые source ranks/scores/support/RRF, история просмотров и избранного пользователя для каждого кандидата, recency и события после anchor до cutoff, активность в категории/регионе, location affinity, cutoff-safe глобальная и суточная популярность, сглаженные отношения message/view и favorite/view, время первого/последнего наблюдаемого события. Отдельный first-interaction timestamp пользователя и несколько дополнительных окон не добавлялись ради времени; observed item age не является возрастом объявления. Новые pair expansions не строились.

Полный список признаков: `{', '.join(model['schema']['features'])}`.

Top-12 importance (PredictionValuesChange, **не причинные эффекты**, признаки коррелируют):

{table(imp.head(12).to_dict('records'),imp.columns.tolist())}

Наибольшие значения у `{imp.iloc[0]['feature']}` и `{imp.iloc[1]['feature']}`: вместе {imp.head(2).importance.sum():.1f}% importance. В top-6 также присутствуют свежесть последнего события, сглаженный message/view proxy, personal rank и недавние сообщения. Это описывает использование информации моделью; отдельные источники и новые признаки не проверялись абляциями, поэтому их причинный вклад не установлен.

Примеры missingness и train/dev distributions:

{table(distribution,['population','feature','sample_rows','missing_fraction','median','p90'])}

Train distribution посчитана на всех строках выбранных supervised groups; dev — на неизменной hash(user_id)%32=0 партии без отбора по labels. Разница отражает и временной сдвиг, и selection bias обучаемых групп. Полные distributions всех признаков сохранены в CSV; это не доказательство отсутствия covariate shift.

## Сегменты и ошибки

{table(selected.to_dict('records'),['fold','dimension','segment','positive_queries','ndcg_model','ndcg_e04','delta','recall100','oracle'])}

У запросов, где все targets новые для пользователя, NDCG остаётся лишь {' / '.join(f'{v:.5f}' for v in unseen.ndcg_model)}, а Recall@100 — {' / '.join(f'{v:.3f}' for v in unseen.recall100)}. Для запросов хотя бы с одним ранее виденным target NDCG около 0.50–0.52. Поэтому одного переупорядочивания текущих кандидатов недостаточно. Улучшение не равномерно: на пересечении personal и directional target evidence Δ NDCG равен {' / '.join(f'{v:.5f}' for v in overlap.delta)}; это небольшие сегменты, статистическая значимость отдельно не проверялась.

`prior_personal`, `target_support`, `target_source` определены по будущим targets только для диагностики. Query может содержать несколько типов targets: приоритет холодных/редких применяется к любому target, source evidence агрегируется по targets. Это не inference-признаки. `cold` — нет исторических глобальных событий, `rare` — ≤5 исторических viewers. Anchor support, user activity и candidate count берутся из прежнего контекста/evaluator.

{table(tax.to_dict('records'),tax.columns.tolist())}

Ошибки разделены на отсутствие target в retrieval и попадание ниже top-10. `reports/ranker/failure_cases.csv` содержит по 10 крупнейших потерь/выигрышей query NDCG на fold с метаданными сегментов; `reports/ranker/<fold>/target_diagnostics.parquet` — каждую целевую пару и позиции E04/E05. Эти локальные диагностические IDs не использовались при обучении. Случаи не отбирались для изменения модели после просмотра dev.

## Ресурсы, воспроизводимость и ограничения

GPU NVIDIA RTX 5060 Ti 16 GB; GPU memory fraction {model['config']['gpu_memory_fraction']}. RAM машины 15.78 GiB; перед Task 04 было доступно около 5.67 GiB, диск около 101.8 GiB. DuckDB features/scoring {model['config']['memory']}, {model['config']['threads']} потока; source generator 1500 MB/2 потока, CatBoost {model['config']['catboost_threads']} CPU threads. pandas обрабатывает одну query-complete партию, а не 50M+ строк целиком. Peak RAM — high-water mark отдельного процесса, включая evaluator, не сумма одновременно работающих программ.

{table(resources,['этап','секунд','peak process RAM, GiB'])}

Подготовка двух полных ранних retrieval snapshots заняла примерно 23 минуты (первичный запуск 18:28–18:51 MSK 13.12.2026). Повторные cache hits перезаписывают stage timing logs; приведённые времена fit/scoring относятся к фактическому fit/scoring, а не полному cold run. Модель, schema, параметры, seed, snapshot manifests и predictions сохранены. Проверки: **{tests['tests']} тестов, errors {tests['errors']}, failures {tests['failures']}**, включая прежние regression tests; дополнительно production saved-model проверки label/ID isolation и равенства batch/whole-frame scoring в `saved_model_checks.json`.

Команда полного воспроизведения: `python scripts/run_ranker.py`; отдельные стадии и контракты — [docs/ranker.md](../docs/ranker.md). Модель: `{model['model_dir']}/model.cbm`; schema/provenance — `model.json` рядом. Метрики и сравнения — `reports/ranker/results.json`, `comparisons.csv`, `paired_bootstrap.json`. Проверка исходных данных и кода — `reports/ranker/integrity.json`.

Сохраняются current-catalog historical bias, неизвестность официальной агрегации empty-label queries, перекрытие пользователей между временными срезами, небольшой объём обучаемых positive groups и selection bias от retrieved positives. Отсутствующая directed edge не доказывает отсутствие связи: действуют прежние caps/latest-view/top-L. Срезы не являются независимыми пользователями. Изменение retrieval distribution потребует свежих train candidates, обучения и полной оценки; текущую модель нельзя автоматически считать валидной на другом пуле.

E06 classifier не запускался. Выполнена только одна заранее фиксированная rank-blend диагностика, без ручной настройки весов. Нейросети в Task 04 не обучались. Holdout остаётся закрытым. Итоговый выбор: **{decision['preferred_model']}**.

## Решение для Task 05

{('Принимаем '+decision['preferred_model']+', поскольку улучшение подтверждено на обоих dev относительно E02 и E04.') if robust else 'Не заменяем E02 без подтверждённого улучшения на обоих dev; E05 и диагностики сохранены.'} Следующая гипотеза — retrieval новых для пользователя targets по его недавней истории, с обучением на первых сообщениях. Простой рост personal cap имеет небольшой измеренный резерв: вне E04 осталось лишь 47/63 ранее просмотренных или избранных target pairs (Task 03, те же кандидаты).

Для ближайшего ограниченного запуска рекомендуем более дешёвый **multi-anchor view→message retrieval**: применить уже готовый направленный индекс к последним 5 views/favorites пользователя в допустимом контексте и объединить кандидатов. Один заранее заданный способ агрегации, лимит 15–20 минут, без расширения pair graph и перебора fusion weights. Сначала измерить новые target hits, Recall@100/200 и oracle на обоих dev, затем обучать ranker на новом пуле.

Если этого недостаточно, следующий отдельный эксперимент — небольшой message-trained two-tower/contrastive retrieval на тех же ранних окнах: недавние views/favorites как user context, negatives внутри категории/региона, бюджет одного запуска 20–30 минут. Для globally cold items нужен отдельный путь: ID-only item embeddings их не решат. Эти варианты не реализованы в Task 04; оставшийся oracle gap также показывает, что ranking ещё не исчерпан.
'''
    (root/'reports/ranker_report.md').write_text(text,encoding='utf-8')
