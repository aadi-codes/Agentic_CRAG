"""Compare paired CRAG benchmark runs without external dependencies.

Example:
 python research/compare_runs.py /path/to/v6_run /path/to/v61_run

Accepts run folders or comparison_cache.json files. Only shared *completed*
query IDs are paired; reports failures outside denominator separately.
"""
import argparse
import json
import statistics
from pathlib import Path
from collections import Counter


def load(path):
    path=Path(path)
    if path.is_dir(): path=path/'comparison_cache.json'
    obj=json.loads(path.read_text(encoding='utf-8'))
    rows=obj['rows'] if isinstance(obj,dict) else obj
    if len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Duplicate query IDs in '+str(path))
    return {r['id']:r for r in rows}


def mean(values):
    return statistics.mean(values) if values else float('nan')


def compare(a,b):
    keys=sorted(set(a)&set(b))
    if not keys: raise ValueError('No matched query IDs')
    sections=[]
    for label,run in [('baseline',a),('candidate',b)]:
        paired=[run[k] for k in keys]
        scores=[bool(r.get('crag_pass',False)) for r in paired]
        latencies=[float(r['crag_latency_ms']) for r in paired]
        sections.append({'run':label,'n':len(paired),'accuracy_pct':round(100*mean(scores),2),
                         'mean_latency_ms':round(mean(latencies),1),
                         'web_calls':sum(bool(r.get('web_searched')) for r in paired),
                         'degraded_gradings':sum(bool(r.get('grader_degraded')) for r in paired)})
    wins=[]; losses=[]
    for k in keys:
        x,y=bool(a[k]['crag_pass']),bool(b[k]['crag_pass'])
        if not x and y:wins.append(k)
        if x and not y:losses.append(k)
    categories={}
    for cat in sorted({b[k]['category'] for k in keys}):
        subset=[k for k in keys if b[k]['category']==cat]
        categories[cat]={
            'n':len(subset),
            'baseline_pass':sum(bool(a[k]['crag_pass']) for k in subset),
            'candidate_pass':sum(bool(b[k]['crag_pass']) for k in subset)}
    return {'shared_queries':len(keys),'baseline_only':len(set(a)-set(b)),
            'candidate_only':len(set(b)-set(a)),
            'paired_runs':sections,'candidate_wins':wins,'candidate_losses':losses,
            'by_category':categories}


def main():
    p=argparse.ArgumentParser();p.add_argument('baseline');p.add_argument('candidate');p.add_argument('--out')
    args=p.parse_args()
    report=compare(load(args.baseline),load(args.candidate))
    body=json.dumps(report,indent=2)
    print(body)
    if args.out: Path(args.out).write_text(body+'\n',encoding='utf-8')

if __name__=='__main__':main()
