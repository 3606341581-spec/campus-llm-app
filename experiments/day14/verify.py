"""Replay in a temporary copy. No Git operations or writes to the source tree."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv, json, math, os, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[2]
TASKS = ['6/search','7/search','8/compare','9/compare','10/optimize',
         '10/zero_history','11/benchmark','12/evaluate']

def check(value, expected, name):
    if not math.isclose(float(value), expected, abs_tol=0.000001):
        raise ValueError(f'{name}: expected {expected}, got {value}')
    print(f'PASS {name} = {value}', flush=True)

def main():
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        for folder in ['ml','app','data','experiments']:
            shutil.copytree(ROOT/folder, base/folder,
                            ignore=shutil.ignore_patterns('__pycache__','.env*','*.pptx','*.pdf'))
        exp = base/'experiments'
        def rows(name):
            with (exp/name).open(encoding='utf-8-sig',newline='') as f:
                return list(csv.DictReader(f))
        def summary(day):
            return json.loads((exp/f'day{day}/summary.json').read_text(encoding='utf-8'))
        for task in TASKS:
            script = exp/f'day{task}.py'
            print('Running',task,flush=True)
            subprocess.run([sys.executable,'-B',str(script)],cwd=base,check=True,
                           env=dict(os.environ,LLM_BACKEND='mock'),stdout=subprocess.DEVNULL)
        check(len(rows('day6/search.csv')),135,'fold records')
        check(summary(6)['test']['macro_f1'],.915197,'test macro F1')
        check(summary(7)['selected']['mean_sil'],.143283,'silhouette')
        check(len(rows('day7/search.csv')),105,'clustering runs')
        check(len(rows('day8/seed_pairs.csv')),210,'seed pairs')
        for m,v in [('Original',.01),('Fixed',.03),('ItemKNN',.045)]:
            row=next(x for x in rows('day9/runs.csv') if x['split']=='42' and x['model']==m)
            check(row['cold_p10'],v,m+' cold P@10')
        check(summary(10)['final']['hits'],8,'blend hits')
        check(len(rows('day11/checks.csv')),5,'batch checks')
        check(len(rows('day12/lists.csv')),8000,'lists')
        table={x['model']:x for x in rows('day12/summary.csv')}
        check(table['ItemKNN']['p10'],.2119375,'ItemKNN P@10')
        check(table['Rerank']['p10'],.194625,'rerank P@10')
        check(table['Rerank']['ild'],.663375,'rerank ILD')

if __name__ == '__main__':
    main()
