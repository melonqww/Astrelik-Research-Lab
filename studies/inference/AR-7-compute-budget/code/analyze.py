"""Aggregate a completed, independently audited budget comparison."""
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path
from audit import audit, parse

def summarize(protocol,report):
    p=protocol; rows=report['groups'];index={(x['model'],x['case_id'],x['seed_index'],x['mode']):x for x in rows}
    if len(index)!=len(rows):raise ValueError('Duplicate groups')
    metrics=[];pairs=[]
    for m in p['models']:
        name=m['name']
        for mode in p['modes']:
            subset=[x for x in rows if x['model']==name and x['mode']==mode]
            for family in ['all','local_all']+sorted({x['family'] for x in subset}):
                group=[x for x in subset if family=='all' or (family=='local_all' and x['family']!='gsm8k') or x['family']==family]
                if not group:continue
                times=[x['wall_seconds'] for x in group]
                abstaining=[x for x in group if x['selected_index'] is None]
                first_correct=[parse(x['attempts'][0]['text'],x['attempts'][0]['stop_reason'])==x['gold'] for x in group]
                metrics.append({'model':name,'mode':mode,'family':family,'groups':len(group),
                    'tasks':len({x['case_id'] for x in group}),'correct':sum(x['correct'] for x in group),
                    'abstentions':sum(x['selected_index'] is None for x in group),
                    'selected_wrong':sum(x['selected_index'] is not None and not x['correct'] for x in group),
                    'abstain_eos_only':sum(all(a['stop_reason']=='eos' for a in x['attempts']) for x in abstaining),
                    'abstain_incomplete_only':sum(all(a['stop_reason']!='eos' for a in x['attempts']) for x in abstaining),
                    'abstain_mixed':sum(any(a['stop_reason']=='eos' for a in x['attempts']) and any(a['stop_reason']!='eos' for a in x['attempts']) for x in abstaining),
                    'attempts':sum(len(x['attempts']) for x in group),
                    'groups_with_two_attempts':sum(len(x['attempts'])==2 for x in group),
                    'selection_gains_vs_first':sum(x['correct'] and not first for x,first in zip(group,first_correct)),
                    'selection_losses_vs_first':sum(first and not x['correct'] for x,first in zip(group,first_correct)),
                    'oracle_any_correct_diagnostic':sum(any(parse(a['text'],a['stop_reason'])==x['gold'] for a in x['attempts']) for x in group),
                    'wall_stops':sum(a['stop_reason']=='wall_budget' for x in group for a in x['attempts']),
                    'token_stops':sum(a['stop_reason']=='token_limit' for x in group for a in x['attempts']),
                    'output_tokens':sum(a['output_tokens'] for x in group for a in x['attempts']),
                    'wall_seconds_total':sum(times),'wall_seconds_median':statistics.median(times),
                    'max_overrun_seconds':max(x['budget_overrun_seconds'] for x in group)})
        for c in p['case_ids']:
            for rep in range(p['seeds_per_case']):
                base=index[(name,c,rep,'baseline')]
                for mode in ('repeat','two_attempts'):
                    other=index[(name,c,rep,mode)]
                    pairs.append({'model':name,'case_id':c,'family':base['family'],'seed_index':rep,'mode':mode,
                        'baseline_correct':int(base['correct']),'mode_correct':int(other['correct']),
                        'outcome':'gain' if other['correct'] and not base['correct'] else 'loss' if base['correct'] and not other['correct'] else 'tie',
                        'baseline_seconds':base['wall_seconds'],'mode_seconds':other['wall_seconds']})
    return metrics,pairs

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def cluster_pairs(pairs):
    groups={}
    for x in pairs:
        key=(x['model'],x['case_id'],x['family'],x['mode'])
        group=groups.setdefault(key,[]);group.append(x)
    result=[]
    for (model,case,family,mode),group in sorted(groups.items()):
        baseline=sum(x['baseline_correct'] for x in group);other=sum(x['mode_correct'] for x in group)
        result.append({'model':model,'case_id':case,'family':family,'mode':mode,'repetitions':len(group),
                       'baseline_correct':baseline,'mode_correct':other,'correct_difference':other-baseline,
                       'pair_gains':sum(x['outcome']=='gain' for x in group),'pair_losses':sum(x['outcome']=='loss' for x in group)})
    return result

def main(folder,output):
    check=audit(folder)
    p=json.loads((folder/'evidence/protocol.json').read_text(encoding='utf-8'))
    report=json.loads(gzip.decompress((folder/'evidence/measurements.json.gz').read_bytes()))
    metrics,pairs=summarize(p,report);output.mkdir(parents=True,exist_ok=True)
    tasks=cluster_pairs(pairs)
    write_csv(output/'metrics.csv',metrics);write_csv(output/'paired.csv',pairs);write_csv(output/'task-differences.csv',tasks)
    summary={'status':'passed','audit':check,'metrics':metrics,'pairs':len(pairs),'task_comparisons':len(tasks),
             'note':'Task-seed pairs are repeated samples; number of independent tasks is lower. Oracle coverage is diagnostic, not selection policy.'}
    (output/'analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'passed','groups':len(report['groups']),'pairs':len(pairs),'output':str(output)},ensure_ascii=False))

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
