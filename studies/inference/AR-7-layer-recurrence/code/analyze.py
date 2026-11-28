"""Regrade the published AR-7 answers using only the Python standard library."""
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('0.8B', '2B')
MODES = ('baseline', 'repeat')

def grade(text, gold, stop_reason, *, thinking=False):
    if thinking and '</think>' not in text:
        return None, False, False
    final = text.rsplit('</think>', 1)[-1] if thinking else text
    match = re.search(r'(?:^|\n)ANSWER:\s*(-?\d+)\s*$', final)
    answer = str(int(match.group(1))) if match else None
    return answer, bool(match), bool(match and answer == str(gold) and stop_reason == 'eos')

def load():
    archive = ROOT / 'evidence/measurements.json.gz'
    provenance = json.loads((ROOT / 'evidence/provenance.json').read_text(encoding='utf-8'))
    if hashlib.sha256(archive.read_bytes()).hexdigest() != provenance['measurement_archive_sha256']:
        raise ValueError('Measurement archive hash mismatch')
    with gzip.open(archive, 'rb') as source:
        payload = source.read()
    if hashlib.sha256(payload).hexdigest() != provenance['archive_uncompressed_sha256']:
        raise ValueError('Uncompressed measurement hash mismatch')
    return json.loads(payload)

def analyze(data):
    cases = {c['id']: c for c in data['cases']}
    expected_gold = [9 + 17 * 3, 6 * 8 - 11, (12 + 7) * 2 - 9, (18 - 6) * 3 + 5,
                     int((True or False) and not True), int((False and True) or True),
                     list(reversed([14,23,35,46]))[1], list(reversed([6,13,22,30,41]))[2]]
    if len(cases) != 8 or [int(c['gold']) for c in data['cases']] != expected_gold:
        raise ValueError('Unexpected task or oracle values')
    paired = {}
    for phase, seeds in [('initial', [118700]), ('additional', [118800, 118900])]:
        exp = data['experiments'][phase]; protocol = exp['protocol']; report = exp['report']
        if report['status'] != 'passed' or not report['weights_unchanged']:
            raise ValueError('Incomplete original run')
        if protocol['case_ids'] != list(cases) or protocol['max_new_tokens'] != 512:
            raise ValueError('Unexpected task order or budget')
        frozen_seeds = [protocol['seed']] if 'seed' in protocol else protocol['seeds']
        if frozen_seeds != seeds:
            raise ValueError('Unexpected seed configuration')
        for row in report['results']:
            case = cases[row['case_id']]; idx = protocol['case_ids'].index(case['id'])
            if row['seed'] not in [seed + idx for seed in seeds]: raise ValueError('Unexpected seed')
            key = (row['model'], case['id'], row['seed'], row['mode'])
            if key in paired or row['model'] not in MODELS or row['mode'] not in MODES:
                raise ValueError('Duplicate or unknown answer')
            answer, valid, correct = grade(row['text'], case['gold'], row['stop_reason'])
            if (row['gold'] != case['gold'] or row['answer'] != answer or row['format_ok'] != valid
                or row['correct_completed'] != correct or row['output_tokens'] != len(row['token_ids'])
                or len(row['token_ids']) > protocol['max_new_tokens']):
                raise ValueError('Saved answer inconsistent: ' + str(key))
            paired[key] = row
    if len(paired) != 96:
        raise ValueError('Missing primary answers')
    output = []
    for model in MODELS:
        pairs = [(paired[(model,c['id'],s+i,'baseline')], paired[(model,c['id'],s+i,'repeat')])
                 for i,c in enumerate(data['cases']) for s in [118700,118800,118900]]
        for mode, position in [('baseline',0),('repeat',1)]:
            group = [x[position] for x in pairs]
            output.append({'model':model,'mode':mode,'tasks':8,'seeds_per_task':3,'answers':len(group),
              'correct':sum(x['correct_completed'] for x in group),'truncated':sum(x['stop_reason']=='token_limit' for x in group),
              'eos_without_format':sum(x['stop_reason']=='eos' and not x['format_ok'] for x in group),
              'eos_wrong_number':sum(x['stop_reason']=='eos' and x['format_ok'] and not x['correct_completed'] for x in group),
              'output_tokens':sum(x['output_tokens'] for x in group),'generation_seconds':round(sum(x['generation_seconds'] for x in group),3),
              'paired_gains':sum(not a['correct_completed'] and b['correct_completed'] for a,b in pairs),
              'paired_losses':sum(a['correct_completed'] and not b['correct_completed'] for a,b in pairs)})
    proxy = data['experiments']['proxy']; proxy_cases = {x['id']:x for x in data['proxy_cases']}
    if proxy['report']['status'] != 'passed' or not proxy['report']['weights_unchanged'] or len(proxy['report']['results']) != 16:
        raise ValueError('Proxy run incomplete')
    proxy_out=[];seen=set()
    for row in proxy['report']['results']:
        case=proxy_cases[row['case_id']];key=(row['model'],row['case_id'],row['mode'])
        if key in seen:raise ValueError('Duplicate proxy result')
        seen.add(key);answer,valid,correct=grade(row['text'],case['gold'],row['stop_reason'])
        k=row['forward_calls'];n=row['input_tokens'];passes=1 if row['mode']=='baseline' else 2
        ref=proxy['protocol']['reference_repeat_tokens'];ceiling=25*(ref*n+ref*(ref-1)//2);spent=(23+passes)*(k*n+k*(k-1)//2)
        if (answer!=row['answer'] or valid!=row['format_ok'] or correct!=row['correct_completed']
            or row['gold']!=case['gold'] or k!=row['output_tokens'] or len(row['token_ids'])!=k
            or spent!=row['proxy_spent_layer_token_positions'] or ceiling!=row['proxy_ceiling_layer_token_positions'] or spent>ceiling):
            raise ValueError('Proxy result inconsistent')
    for model in MODELS:
        for mode in MODES:
            group=[x for x in proxy['report']['results'] if x['model']==model and x['mode']==mode]
            if len(group)!=4:raise ValueError('Missing proxy pairs')
            proxy_out.append({'model':model,'mode':mode,'correct':sum(x['correct_completed'] for x in group),
              'answers':len(group),'budget_stops':sum(x['stop_reason']=='proxy_budget' for x in group),
              'output_tokens':sum(x['output_tokens'] for x in group),'generation_seconds':round(sum(x['generation_seconds'] for x in group),3)})
    for name in ('thinking_08','thinking_2b'):
        run=data['experiments'][name]; report=run['report'];protocol=run['protocol']
        if (report['status']!='passed' or not report['weights_unchanged'] or len(report['results'])!=2
            or {row['mode'] for row in report['results']}!=set(MODES)):
            raise ValueError('Thinking diagnostic incomplete')
        for row in report['results']:
            answer,valid,correct=grade(row['text'],protocol['gold'],row['stop_reason'],thinking=True)
            if ((answer,valid,correct)!=(row['grade']['answer'],row['grade']['format_ok'],row['grade']['correct'])
                or row['seed']!=protocol['seed'] or len(row['token_ids'])!=row['output_tokens']
                or row['output_tokens']>protocol['max_new_tokens']):
                raise ValueError('Thinking grade mismatch')
    return output, proxy_out

def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as output:
        writer=csv.DictWriter(output,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def main():
    primary,proxy=analyze(load())
    write_csv(ROOT/'metrics/three-seed.csv',primary)
    write_csv(ROOT/'metrics/proxy-budget.csv',proxy)
    print('Verified 96 primary answers, 16 proxy answers and 4 thinking diagnostics; wrote two CSV files.')

if __name__=='__main__': main()
