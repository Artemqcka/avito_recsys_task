"""Rebuild the decision report from completed artifacts without neural fitting."""
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from validation.io import write_json


def build(root):
    root=Path(root);folder=root/'reports/neural_retrieval'
    def read(name):return json.loads((folder/name).read_text(encoding='utf-8'))
    experiments=[];costs=[];variants={}
    names=[('E07','E07_multi_anchor_results.json'),('E08','E08_two_tower_results.json'),
      ('E09 A','E09_causal_results.json'),('E10','E10_message_BERT4Rec_results.json'),
      ('E09 C','E09_causal_rolling_C_results.json')]
    for name,path in names:
        values=read(path);variants[name]=values
        for value in values:
            for metric in value['metrics']:
                experiments.append(dict(experiment=name,fold=value['fold'],**metric))
            costs.append({'experiment':name,'fold':value['fold'],'generation_seconds':value['source'].get('encoding_search_write_seconds',value['source'].get('seconds')),
              'evaluation_seconds':value.get('seconds'),'source_root':value['source']['root'],'metrics_root':value['output']})
    pd.DataFrame(experiments).to_csv(folder/'experiment_metrics.csv',index=False)
    pd.DataFrame(costs).to_csv(folder/'experiment_costs.csv',index=False)
    control=read('expanded_control_metrics.json');selected=read('selected_pool_metrics.json');teachers=read('teacher_registry.json')
    feature_artifacts=read('task06_feature_artifacts.json');bench=read('causal_dev_early_benchmark.json');index=read('causal_dev_early_index.json')
    source=read('causal_sources_mod1.json');assert bench['source_key']==source[0]['key']
    comparisons=[];source_segments=[]
    for result in variants['E09 A']:
        fold=result['fold'];pairs=pd.read_parquet(Path(result['output'])/'target_pairs.parquet')
        per=pd.read_parquet(folder/f'{fold}_selected_pool_per_query.parquet')
        cper=pd.read_parquet(folder/f'{fold}_expanded_control_per_query.parquet')
        combined=per.merge(cper[['request_id','recall300']],on='request_id',suffixes=('_neural','_control'),validate='one_to_one')
        assert len(combined)==len(per)
        user=combined.assign(delta=combined.recall300_neural-combined.recall300_control).groupby('user_id').agg(delta=('delta','sum'),n=('delta','size'))
        rng=np.random.default_rng(2027);ix=rng.integers(0,len(user),size=(500,len(user)))
        boot=user.delta.to_numpy()[ix].sum(1)/user.n.to_numpy()[ix].sum(1)
        seen=pairs.assign(seen=(pairs.own_views>0)|(pairs.own_favorite>0)).groupby('request_id').seen.any()
        multi=next(v for v in variants['E07'] if v['fold']==fold)
        ep=pd.read_parquet(Path(multi['output'])/'target_pairs.parquet')[['request_id','item_id','source_rank']].rename(columns={'source_rank':'e07_rank'})
        pp=pairs.merge(ep,on=['request_id','item_id'],validate='one_to_one');hit=pp.base_rank.notna()|(pp.source_rank<=150)|(pp.e07_rank<=50)
        new=pp[hit&pp.base_rank.isna()]
        compare={'fold':fold,'neural_pool_minus_expanded_control_recall300':float(combined.recall300_neural.mean()-combined.recall300_control.mean()),
          'user_cluster_interval95':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_replicates':500,
          'new_pairs_vs_base100':len(new),'unique_new_item_ids_vs_base100':int(new.item_id.nunique()),
          'pool_size_warning':'Neural fixed quotas deduplicate to <=300; control fills about300. This comparison alone does not establish neural superiority.'}
        comparisons.append(compare)
        for label,mask in [('all targets unseen',~seen),('any previously seen target',seen)]:
            ids=seen.index[mask];sub=cper[cper.request_id.isin(ids)]
            source_segments.append({'fold':fold,'source':'expanded E04 control','segment':label,'queries':len(sub),'recall300':float(sub.recall300.mean())})
    write_json(folder/'same_budget_comparison.json',comparisons)
    pd.DataFrame(source_segments).to_csv(folder/'expanded_control_segments.csv',index=False)
    summary={'selection':read('selection.json'),'same_budget_comparison':comparisons,'selected_pool':selected,
      'benchmark':bench,'tests':read('tests.json'),'artifact_audit':read('artifact_audit.json'),
      'development_selection_is_not_independent_test':True,'holdout_opened':False,'final_submission_generated':False,
      'generated_at_moscow':datetime.now(ZoneInfo('Europe/Moscow')).isoformat()}
    write_json(folder/'summary.json',summary)
    def metric(v,pool):return next(m for m in v['metrics'] if m['pool']==pool)
    def both(name,pool,key='recall_positive_macro'):
        return ' / '.join(f'{metric(v,pool)[key]:.4f}' for v in variants[name])
    table=['| Источник | Native R@100 | E04∪source, ≤200 | E04∪source, ≤300 | Oracle NDCG ≤300 | Генерация, с |',
      '|---|---:|---:|---:|---:|---:|']
    for name in variants:
        generation=' / '.join(f'{v["source"].get("encoding_search_write_seconds",v["source"].get("seconds",0)):.0f}' for v in variants[name])
        table.append(f'| {name} | {both(name,"native100")} | {both(name,"union200")} | {both(name,"union300")} | {both(name,"union300","oracle_ndcg10_positive_macro")} | {generation} |')
    fixed='; '.join(name+': '+both(name,'fixed100') for name in ['E07','E08','E09 A','E10'])
    sc=' / '.join(f'{s["recall300_positive_macro"]:.4f}' for s in selected)
    so=' / '.join(f'{s["oracle300_positive_macro"]:.4f}' for s in selected)
    control300=' / '.join(f'{next(m for m in c["metrics"] if m["k"]==300)["recall_positive_macro"]:.4f}' for c in control)
    control200=' / '.join(f'{next(m for m in c["metrics"] if m["k"]==200)["recall_positive_macro"]:.4f}' for c in control)
    segments=pd.read_csv(folder/'selected_pool_segments.csv');unseen=segments[segments.segment=='all targets unseen']
    us=' / '.join(f'{v:.4f}' for v in unseen.recall300)
    control_unseen=' / '.join(f'{v["recall300"]:.4f}' for v in source_segments if v['segment']=='all targets unseen')
    cold=[]
    for v in variants['E09 A']:
        frame=pd.read_csv(Path(v['output'])/'pair_segments.csv');row=frame[(frame.dimension=='global_cold')&(frame.segment=='cold')].iloc[0]
        cold.append(str(int(row.target_pairs)))
    selected_training=json.loads((Path(teachers['A']['model_dir'])/'training.json').read_text())
    meta=json.loads((Path(teachers['A']['checkpoint'])/'checkpoint.json').read_text())
    training=meta['training_snapshots'];val=meta['validation_snapshot']
    example_table='\n'.join(f'| {e["name"]} | {e["queries"]:,} | {e["positive_pairs"]:,} | {e["target_previously_unseen_fraction"]:.1%} | {e["target_globally_cold_at_query_fraction"]:.1%} |' for e in training+[val])
    timing=bench['component_ms']['candidate_path_ms'];ann=bench['ann_recall'];features=summary['artifact_audit']['training_features']
    ci='; '.join(c['fold']+': '+f'{c["neural_pool_minus_expanded_control_recall300"]:+.4f} '+str([round(x,4) for x in c['user_cluster_interval95']]) for c in comparisons)
    document=f'''# Task 05 — нейросетевой retrieval

Решение: сохранить E04+E05 как готовый fallback; для следующего ранжировщика подготовлен E04(100)+E07(50)+SASRec A(150), после удаления повторов ≤300 кандидатов. Это исследовательский вариант, его преимущество по фактическому NDCG пока не доказано. Простой расширенный E04 тоже нужно оставить в сравнении: R@300 **{control300}**, нейросетевой пул **{sc}**. Дополнительный размер пула объясняет значительную часть прироста относительно top100.

Все пары чисел ниже: dev_early / dev_late; текущий каталог, одинаковые полные когорты 504740 / 557859 запросов, из них 7689 / 8441 с целями. Основные числа — macro по положительным запросам. Метрики с нулём для пустых labels сохранены отдельно. Архитектура и источник выбраны с просмотром dev: эти оценки не являются независимым финальным тестом. Holdout закрыт; submissions не создавались.

## Измеренное качество и стоимость

E04 R@100 **0.3089 / 0.2969**, oracle **0.3236 / 0.3106**. Существующий E05 даёт фактический NDCG@10 **0.15295 / 0.15196** на неизменном E04. Oracle далее — верхняя граница при идеальном ранжировании; это не достигнутый NDCG.

{chr(10).join(table)}

Union ≤200 = E04(100)∪source(100); ≤300 = E04(100)∪source(200), без refill после дедупликации. Native R@200/300 и все остальные метрики: [CSV](neural_retrieval/experiment_metrics.csv). E09 C — отдельный поздний teacher, отвергнут на обоих dev. Выгода SASRec A относительно pooling мала; убедительного доказательства пользы сложности Transformer нет. E10 с вспомогательным восстановлением уступает A, дальнейший tuning прекращён. Item2Vec не запускался: общий neural pipeline работает, измеренного вычислительного блокера нет.

При фиксированных 100 кандидатах: {fixed}. Правило сохраняет personal, затем до40 новых, затем оставшийся E04. Для SASRec A добавлено247/289 target-pairs, потеряно197/186; потерь ранее виденных целей нет. Поэтому для Task06 выбран расширенный пул с сохранением всех E04, а не замена его top100.

Расширенный E04-control: R@200 **{control200}**, R@300 **{control300}**, средний размер около300. Подготовленный пул с E07 и A: R **{sc}**, oracle **{so}**, новых target-pairs **817 / 948**, потерь E04 — **0 / 0**. Пользовательский bootstrap, ΔR против control и 95% CI: {ci}. Нейросетевой пул после дедупликации обычно меньше бюджета; превосходство на обоих folds не установлено. Нельзя приписывать весь прирост нейросети. Индивидуальные метрики и уникальные item IDs — [same_budget_comparison.json](neural_retrieval/same_budget_comparison.json).

## Где появился сигнал

Для запросов, где все цели ранее не видены, R повышается с **0.1083 / 0.1041** у E04 до **{us}** у выбранного пула ≤300; расширенный E04-control даёт **{control_unseen}**. У SASRec native100 относительно E04 появляется508/639 новых пар и488/606 уникальных item IDs; native300 —1092/1191 новых пар. Это pair-counts, не macro-recall. Сегменты cold/rare/warm, anchor support, активность и seen/unseen лежат в `segments.csv` и `pair_segments.csv` соответствующих evaluation artifacts; пути собраны в [experiment_costs.csv](neural_retrieval/experiment_costs.csv).

Глобально холодных целей **{' / '.join(cold)}**: observed-only neural retrieval их не находит. На внутренней валидации полный каталог забивал выдачу одинаковыми metadata/OOV векторами:79.4% рекомендаций globally cold, R@100=0.0251. Ограничение корпуса observed-as-of при тех же весах дало0.1094. Это решение принято до dev; холодные цели остались в знаменателях. Холодный старт остаётся нерешённым. E07 ограничен старым anchor-restricted индексом: доступно только около27% выбранных seeds; перестройки графа не было.

## Данные, модель и временная корректность

H=−1000000 мкс. Teacher A обучен на H−14d/H−12d/H−10d, selection на H−9d с полным завершением labels к H−8d (−691201000000 мкс). Он допустим для ranker H−7d/H−5d и обоих dev. Epoch выбран только на фиксированных512 внутренних positive queries, retrieval по всему допустимому context; это шумная оценка. В dev обучающие labels не использованы. Планы B/C с более поздними окнами сохранены; C проиграл, для всех следующих срезов зафиксирован A, без refit на dev.

| Срез | Positive queries | Target pairs | Цели unseen | Цели globally cold |
|---|---:|---:|---:|---:|
{example_table}

Все eligible positives включены до какого-либо отбора E04, targets не добавляются в retrieval. Последние50 событий внутри контекста, chronological ties, anchor сохранён. PAD/OOV/MASK разделены. Общий item tower: ID32 + metadata microcategory/region/location +6 cutoff-safe статистик →64; ID dropout0.2 обучает OOV. Dictionary содержит18.7млн текущих catalog IDs без frequency-drop, поведенческий learned-ID путь только для697207 ранее обучавшихся IDs. Потерь targets из-за dictionary=0. Для не обученных IDs — OOV/metadata, без обещания различать одинаковые metadata.

Общий sampled contrastive loss: все positives/query против максимум64 уникальных negatives того же контекста (половина uniform observed, половина popularity по log event counts), без anchor/прежних messages/всех positives. In-batch negatives не используются. Коррекции sampling нет; это не unbiased full softmax. Pooling и causal обучены с одним бюджетом12 epochs; лучшие ранние checkpoints, у A epoch{meta['selected_epoch']}. BF16 autocast, ID SparseAdam и отдельный AdamW: sparse gradients **не** означают sparse states —2.394GB weights +4.788GB optimizer states. Реальный peak около8GiB VRAM. GPU probe всех encoders:11–17тыс.query/s на малом словаре; реальные training traces дают примерно7–15тыс./s. Fit с внутренней проверкой и сохранением занимает35–65с, полная генерация по fold —3–4.5мин.

SASRec-style —2 causal layers,4 heads, final query token; это message-targeted адаптация [SASRec](https://arxiv.org/abs/1808.09781). E10 использует только доступный prefix, bidirectional attention и masked-history loss weight0.2, одна реконструируемая цель/query. Маскируются identity metadata/statistics/location/context и все вхождения masked target; anchor не маскируется. Заданная вероятность0.15 применяется к допустимым позициям, фактически около9% всех50 slots включая padding. Это message-aware адаптация [BERT4Rec](https://arxiv.org/abs/1904.06690).

Текущий каталог сохраняет известный historical snapshot bias; active-listing status в прошлом неизвестен. Behavioral statistics строго ≤T, нормировки фиксированы. Полный matched observed-universe rerun не выполнен в оставшееся время; observed-only корпус neural не является такой sensitivity-проверкой.

## Производительность и Task06

RTX5060Ti16GiB, system RAM≈16GiB, Windows/Python3.13, PyTorch2.13+cu130. По выбранному A: **{bench['requests']}** одиночных запросов, concurrency1, label-independent sample по размерам контекста и длине истории. Реальны lookup prefix/UI/graph/popularity, encode, context index load/search, eligibility, fusion и similarities всех кандидатов. GPU синхронизирован. Полный новый feature provider и новый CatBoost в benchmark **не включены**; их проверка остаётся Task06.

Candidate path p50/p95/p99 **{timing['p50']:.1f}/{timing['p95']:.1f}/{timing['p99']:.1f}ms**; cold first encoding **{bench['cold_first_encoding_ms']:.0f}ms**, startup **{bench['startup_seconds']:.1f}s**. RAM процесса **{bench['process_ram_bytes']/2**30:.2f}GiB**, allocated GPU **{bench['gpu_allocated_bytes']/2**30:.2f}GiB**. Полный exact batch encode+search+filter+write около2100–2500query/s; это не online latency. Индексы: exact для≤2048, HNSW M16 для остальных, efConstruction80, efSearch1024; build **{index['seconds']:.1f}s**, disk **{index['bytes']/1e9:.2f}GB**, LRU1GiB, cache hits **{bench['index_cache_hit_fraction']:.1%}**, misses входят в latency. ANN recall против exact: @100 **{ann['100']:.5f}**, @300 **{ann['300']:.5f}**; отдельная same-query CPU-exact проверка32 запросов —{bench['ann_same_query_cpu_exact_recall300']:.5f}. EfSearch повышен один раз после плохого smoke-test при128. E04 online membership совпал1.0; batch/single embedding error={bench['batch_single_query_vector_max_abs_error']:.2g}. Это локальный компонентный benchmark с подготовленными prefix/index stores, не SLA deployed сервиса.

Для Task06 сохранены два набора: **{features[0]['rows']:,} / {features[1]['rows']:,}** строк, **77 float32** predictors. ID ключи вне feature list, отсутствующие native scores/ranks=NaN, availability отдельно; cosine посчитан для **всех** кандидатов, включая E04-only. Labels в feature files отсутствуют; scope — все positive training queries, включая группы без найденных targets. Checkpoint hashes, cutoffs, source scores/ranks, E07 support, OOV и feature schema — [manifest registry](neural_retrieval/task06_feature_artifacts.json). Dev native source files и cutoff-safe encoder доступны, большие dev feature matrices следует строить по bucket/stream в Task06. Старый E05 на новом распределении не объявляется валидным.

Обновления production: offline statistics/vectors/indexes версионируются по model+catalog+cutoff; предполагается ежедневный полный refresh, prefix и messages обновляются по событиям. Новые IDs идут в OOV/metadata + popularity/freshness fallback до refresh; incremental listing index и deletion/message tombstones должны накладываться до выдачи. Online hard eligibility должен использовать актуальные context/deletion/message stores; bounded refill≤4096, при недостатке — прежний E04, при сбое neural — E04+E05. Daily refresh и live stores здесь спроектированы, ingestion/service не развёрнуты. Нет online training или полного event-log scan на запрос.

## Проверки, ограничения и следующий выбор

Автотесты: **{summary['tests']['tests']} passed**, ошибок/падений0; temporal/future mutation, provenance, masks/negative eligibility, label isolation, OOV, attention, checkpoint reload, search/ties/fusion и прежние regressions. Каждый full native output прошёл неизменный eligibility validator bounded batches с полным query coverage; sha256 в metrics manifests. [Artifact audit](neural_retrieval/artifact_audit.json) проверил selected checkpoint hashes, все77 feature dtypes, отсутствие duplicate pairs, finite similarities, timestamp guards, совпадение native/all-candidate cosine и неизменность прежних validation/baseline/ranker файлов относительно исходного src.zip. Новое raw-data хеширование не заявляется.

Зафиксированные сбои: unordered Arrow streaming нарушил исходную catalog mapping — исправлен ordered single-thread reader, старые caches не используются; full-population expanded control не уложился в1.5GB DuckDB — заменён точным query-local расчётом всех positive groups с исходным all-zero знаменателем. Ошибка SQL alias в control обнаружена и исправлена, метрики пересчитаны; ранние неверные числа не используются. Полная control candidate materialization отсутствует. GPU free-memory accounting между teachers исправлен освобождением allocator cache. Артефакты отвергнутых моделей сохранены; дополнительный hyperparameter search не выполнялся.

Рекомендация: в Task06 сравнить новый pool+CatBoost с expanded E04-control и неизменным E05; решение принимать по фактическому NDCG обоих dev, а не oracle. При жёстком deadline готовым решением остаётся прежний E04+E05. В23:06 МСК до уточнённого дедлайна23:49 оставалось43мин; новые research runs остановлены. Приготовленные train features снимают основной повторный preprocessing; новые dev features/ranker и финальный inference ещё требуют измерения, поэтому их время не выдаётся за установленный факт. Команды и контракты — [docs](../docs/neural_retrieval.md). Task05 завершён; holdout/финальные файлы остаются следующим разрешённым этапом.
'''
    (root/'reports/neural_retrieval_report.md').write_text(document,encoding='utf-8')
    return summary
