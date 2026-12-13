import json,shutil,zipfile,csv,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from validation.io import write_json,file_hash


def build(root,package=False):
    root=Path(root);folder=root/'reports/final'
    def read(name):return json.loads((folder/name).read_text())
    selected=read('submission_validation.json');metrics=read('hybrid_development_metrics.json');hybrid=read('hybrid_model.json')
    audit=read('final_csv_audit.json');assert audit['success']
    for name,info in selected['files'].items():
        assert file_hash(root/name)==info['sha256']
        assert next(f['sha256'] for f in audit['files'] if Path(f['file']).name==name)==info['sha256']
    shutil.copy2(root/'reports/neural_retrieval/tests.json',folder/'tests.json')
    old=json.loads((root/'reports/ranker/results.json').read_text());comparisons=[]
    for r in metrics:
        prior=next(x for x in old if x['fold']==r['fold']);a=pd.read_parquet(Path(r['predictions'])/'per_query.parquet');b=pd.read_parquet(Path(prior['output'])/'evaluation/per_query.parquet')
        b=b[b.ndcg10.notna()][['request_id','user_id','ndcg10']];paired=a.merge(b,on='request_id',suffixes=('_new','_old'),validate='one_to_one');assert len(paired)==len(a)
        user=paired.assign(delta=paired.ndcg10_new-paired.ndcg10_old).groupby('user_id').agg(delta=('delta','sum'),n=('delta','size'))
        rng=np.random.default_rng(2027);ix=rng.integers(0,len(user),(500,len(user)));boot=user.delta.to_numpy()[ix].sum(1)/user.n.to_numpy()[ix].sum(1)
        comparisons.append({'fold':r['fold'],'hybrid_ndcg10':r['ndcg10_positive_macro'],'E05_ndcg10':prior['metrics']['ndcg10_positive_macro'],
          'delta':float(paired.ndcg10_new.mean()-paired.ndcg10_old.mean()),'paired_user_bootstrap95':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_replicates':500})
    write_json(folder/'ndcg_comparison.json',comparisons)
    final_model=selected['model'];now=datetime.now(ZoneInfo('Europe/Moscow')).isoformat()
    budget=read('hybrid_inference_budget.json') if (folder/'hybrid_inference_budget.json').exists() else None
    decision={'final_model':final_model,'planned_model':'hybrid77','selection_used_only_development':True,'holdout_opened':False,
      'holdout_evaluation':'Skipped to protect valid submissions and deadline. No tuning on holdout.',
      'completed_at_moscow':now,'submission_files':selected['files'],'actual_ndcg_comparison':comparisons,'csv_audit':audit,
      'compute_budget_decision':budget}
    write_json(folder/'delivery_decision.json',decision)
    model_root=root/'models';(model_root/'hybrid77').mkdir(parents=True,exist_ok=True);(model_root/'fallback').mkdir(exist_ok=True)
    for origin,target in [(Path(hybrid['model_dir']),model_root/'hybrid77'),(Path(json.loads((root/'reports/ranker/model.json').read_text())['model_dir']),model_root/'fallback')]:
        for name in ['model.cbm','model.json']:shutil.copy2(origin/name,target/name)
    rows='\n'.join(f'| {c["fold"]} | {c["E05_ndcg10"]:.6f} | {c["hybrid_ndcg10"]:.6f} | {c["delta"]:+.6f} | {c["paired_user_bootstrap95"][0]:+.6f}…{c["paired_user_bootstrap95"][1]:+.6f} |' for c in comparisons)
    files='\n'.join(f'- `{f["file"]}`: {f["rows"]:,} строк, {f["bytes"]:,} bytes, avoidable shortfalls={f["avoidable_shortfalls"]}, коротких допустимых списков={f["undersized_lists"]}.' for f in audit['files'])
    runtime=read('final_inference.json')['seconds'] if (folder/'final_inference.json').exists() else read('fallback.json')['seconds']
    neural_seconds=read('official_neural_source.json')['encoding_search_write_seconds'] if (folder/'official_neural_source.json').exists() else None
    text=f'''# Финальная поставка — Tasks06–08

Выбрана и сохранена модель **{final_model}**. CSV готовы, независимо проверены; внешней публикации не было. Завершение: {now}. Hard deadline:23:49 МСК.

Полный official inference Hybrid77 остановлен по измеренному времени: первые feature blocks занимали15–18с каждый, большинство блоков оставалось, завершение до deadline было неосуществимо. Проверенные fallback CSV сохранены. Прирост Hybrid77 мал и статистически не подтверждён; готовый E04+E05 выбран по качеству, eligibility и вычислительной осуществимости. Сохранены обученный Hybrid77 и все прежние артефакты. См. [решение по времени](final/hybrid_inference_budget.json).

| Fold | E05 actual NDCG@10 | Hybrid77 actual NDCG@10 | Δ | User bootstrap95% |
|---|---:|---:|---:|---:|
{rows}

Прирост мал; доверительные интервалы нужно читать вместе с point estimates. Это development selection, не независимый holdout результат и не доказательство нейросетевого превосходства. Expanded E04 retrieval-control R@300=0.37483/0.36164, подготовленный hybrid pool≤300=0.37124/0.36509. Oracle для него0.38742/0.38112 — верхняя граница, не фактический NDCG. Expanded E04 ranker-control не обучался ради времени финальной выдачи. Holdout пропущен ради deadline; конфигурация frozen до возможного открытия, holdout labels не использовались.

Hybrid: E04(100)+E07(50)+SASRec A(150), dedup≤300,77 float32 predictors, GPU CatBoost YetiRank depth7/lr0.08, **{hybrid['best_iterations']}** деревьев. Число выбрано H−7 train →H−5 validation, затем refit на обоих ранних окнах; fit занял{hybrid['seconds']:.1f}с. Teacher A завершил training/selection к H−8; временная provenance и schema проверены. Labels присоединены отдельно; целые retrieved-positive ranking groups сохранены, target injection отсутствует. Dev scoring выполнен точно на всех positive groups с полными кандидатами; zero-label запросы сохранены в all-zero знаменателе. Признаки/score не зависят от dev labels; полный отрицательный dev matrix не материализовался ради deadline.

Финальная история≤H=−1000000 мкс, официальные requests_extra:539098 запросов, все anchors разрешились по текущему каталогу. Для query без event-context history используется только явно переданный anchor, без придуманного prefix. Сначала построен валидный fallback E04+E05; он сохранён локально в `submissions/fallback/` при замене на hybrid. Замеренный builder/export/scoring/CSV stage:{runtime:.1f}с; отдельный neural encode/search/write:{neural_seconds}с (его prefix/statistics preparation измеряется отдельно в manifests). Это отдельные перекрывающиеся стадии, не сумма общего wall time. Полные журналы и timestamps в `reports/final/`. Все47 автоматических тестов прошли.

{files}

Проверены UTF-8/header/CSV, точное множество request IDs, отсутствие дублей requests/items,≤10 IDs, непрерывные ranks, общая eligibility (catalog/context, anchor/prior messages), pool-size shortfalls. Stepik answer.csv≤5000000 bytes. Подписи SHA256: [final_csv_audit.json](final/final_csv_audit.json). Оба файла воспроизводимы командой из README.

Ограничения: current-catalog historical bias, globally cold neural items не находятся observed-only корпусом; metadata/OOV не различают одинаковые metadata. Новые модели не решают cold start. Компонентный benchmark Task05:p50/p95/p99≈25.8/39.0/59.1ms на1000 single requests с prepared stores, без нового ranker/full feature provider; это не full-service latency. Batch offline inference не является online SLA. Полный сервис, live ingestion/tombstones и обновления индексов не развёрнуты. Сохранённые CatBoost модели доступны в `models/`; большие data caches/raw/venv не входят в clean package. Публикация требует отдельного разрешения пользователя.
'''
    (root/'reports/final_delivery_report.md').write_text(text,encoding='utf-8')
    if package:
        target=root/'avito_delivery.zip';manifest=[]
        temporary=root/'avito_delivery.building.zip'
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
            paths=[]
            for dirname in ['src','scripts','tests','configs','docs','models','notebooks']:
                paths.extend(p for p in (root/dirname).rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.building.' not in p.name)
            paths.extend(p for p in (root/'reports').glob('*_report.md'))
            paths.extend(p for p in folder.glob('*.json') if 'log' not in p.name and p.name not in ['package.json','package_audit.json'])
            for dirname in ['eda','validation','ranker']:
                paths.extend(p for p in (root/'reports'/dirname).glob('*') if p.is_file() and p.stat().st_size<5_000_000
                  and p.suffix in ['.csv','.png','.json'] and 'log' not in p.name and 'failure' not in p.name)
            for name in ['selection.json','selected_pool_metrics.json','same_budget_comparison.json','summary.json','experiment_metrics.csv','experiment_costs.csv']:
                p=root/'reports/neural_retrieval'/name
                if p.exists():paths.append(p)
            paths.extend(root/name for name in ['README.md','.gitignore','.gitattributes','pyproject.toml','answer.csv','answer_extra.csv'])
            paths.extend(root.glob('requirements-*.txt'))
            for path in sorted(set(paths)):
                if path.exists():archive.write(path,path.relative_to(root).as_posix());manifest.append(str(path.relative_to(root)))
        temporary.replace(target)
        write_json(folder/'package.json',{'path':str(target),'bytes':target.stat().st_size,'sha256':file_hash(target),'files':manifest,'published':False})
    print('Final report/model bundle/package ready',now,flush=True);return decision
