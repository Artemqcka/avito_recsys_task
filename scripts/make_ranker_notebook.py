"""Create/execute a compact artifact-driven review notebook without refitting."""
import argparse
from _validation_bootstrap import ROOT
import nbformat as nbf
from nbclient import NotebookClient


def make():
    nb=nbf.v4.new_notebook()
    nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
    nb.cells=[
      nbf.v4.new_markdown_cell('''# Task 04: первые сообщения — CatBoostRanker

Полные dev-выборки, фиксированный E04 top-100. Обучение и early stopping используют только более ранние срезы. Основной отчёт: `reports/ranker_report.md`; команды и контракты: `docs/ranker.md`.

По умолчанию ноутбук показывает сохранённые результаты. `RECOMPUTE=True` запускает весь воспроизводимый pipeline; holdout и submission стадий нет.'''),
      nbf.v4.new_code_cell('''from pathlib import Path
import sys, json, subprocess
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
ROOT = Path.cwd()
if not (ROOT / 'src').exists(): ROOT = ROOT.parent
REPORT = ROOT / 'reports/ranker'
RECOMPUTE = False
if RECOMPUTE:
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/run_ranker.py')], cwd=ROOT, check=True)
read = lambda name: json.loads((REPORT/name).read_text(encoding='utf-8'))
display(read('decision.json'))'''),
      nbf.v4.new_markdown_cell('## Обучающие окна и целые группы'),
      nbf.v4.new_code_cell('''datasets = read('training_datasets.json')
display(pd.DataFrame([{'cutoff_us': d['cutoff_us'], 'label_end_us': d['label_end_us'], **d['statistics']} for d in datasets]))
model = read('model.json')
display({k:model[k] for k in ['training_groups','training_rows','actual_params','selection','runtime_seconds']})'''),
      nbf.v4.new_markdown_cell('## Внешние метрики и парные сравнения'),
      nbf.v4.new_code_cell('''comparison = pd.read_csv(REPORT/'comparisons.csv')
display(comparison[['fold','reference','ndcg10_positive_macro','ndcg_reference','gain_absolute','gain_relative','recall10_positive_macro','recall100_positive_macro','candidate_oracle_ndcg10_positive_macro']])
display(read('paired_bootstrap.json'))
baseline = json.loads((ROOT/'reports/baseline/results.json').read_text(encoding='utf-8'))
rows = [{'fold':r['fold'],'model':r['experiment'],'NDCG@10':r['metrics']['ndcg10_positive_macro']} for r in baseline if r['experiment'] in ['E02_history','E04_hybrid']]
rows += [{'fold':r['fold'],'model':'E05_CatBoostRanker','NDCG@10':r['metrics']['ndcg10_positive_macro']} for r in read('results.json')]
if (REPORT/'alternatives.json').exists():
    alternative = read('alternatives.json')
    display(alternative)
    rows += [{'fold':r['fold'],'model':r['experiment'],'NDCG@10':r['metrics']['ndcg10_positive_macro']} for r in alternative['results']]
ax = pd.DataFrame(rows).pivot(index='fold',columns='model',values='NDCG@10').plot.bar(figsize=(9,4),rot=0)
ax.set_ylabel('Positive-query macro NDCG@10'); ax.set_xlabel('')
ax.figure.tight_layout(); ax.figure.savefig(REPORT/'comparison.png',dpi=150)
plt.show()'''),
      nbf.v4.new_markdown_cell('## Признаки и сдвиг распределений\n\nImportance описывает использование коррелирующих признаков и не является причинным эффектом. Train — выбранные целые supervised groups, dev — label-independent user hash bucket 0.'),
      nbf.v4.new_code_cell('''importance = pd.read_csv(Path(model['model_dir'])/'feature_importance.csv')
ax = importance.head(12).iloc[::-1].plot.barh(x='feature',y='importance',legend=False,figsize=(9,5))
ax.set_xlabel('PredictionValuesChange'); ax.set_ylabel('')
ax.figure.tight_layout(); ax.figure.savefig(REPORT/'feature_importance.png',dpi=150)
plt.show()
distribution = pd.read_csv(REPORT/'feature_distributions.csv')
display(distribution[distribution.feature.isin(['prior_seen','has_personal','has_directional','favorite_age_hours','item_recent_message_users'])])'''),
      nbf.v4.new_markdown_cell('## Сегменты, потери retrieval и ошибки ranking'),
      nbf.v4.new_code_cell('''segments = pd.read_csv(REPORT/'segments.csv')
display(segments[segments.dimension.isin(['prior_personal','target_support','target_source','anchor_support','user_activity','candidate_count'])])
display(pd.read_csv(REPORT/'target_taxonomy.csv'))
display(pd.read_csv(REPORT/'failure_cases.csv').head(10))'''),
      nbf.v4.new_markdown_cell('## Инварианты и воспроизведение'),
      nbf.v4.new_code_cell('''display(read('tests.json'))
display(read('saved_model_checks.json'))
display(read('integrity.json'))
display(Markdown('Полный вывод и решение для Task 05: [ranker_report.md](../reports/ranker_report.md).'))''')]
    return nb


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');args=p.parse_args()
    nb=make()
    if args.execute:NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.write(nb,ROOT/'notebooks/04_ranker.ipynb')
