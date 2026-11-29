"""Independently validate and summarize a saved time-budget experiment."""
import gzip
import hashlib
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PATTERN=re.compile(r'(?:^|\n)ANSWER:[ \t]*(-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+))[ \t]*$')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def parse(text,stop):
    match=PATTERN.search(text) if stop=='eos' else None
    return str(Decimal(match.group(1).replace(',','')).normalize()) if match else None

def audit(folder):
    if sha(ROOT/'evidence/protocol.json')!='845a972f36119f60779b73e0de971bfcb83233258dc06e8635a042b93724c216':raise ValueError('Protocol differs from published digest')
    if sha(ROOT/'data/cases.json')!='8ab4c04691aafe0a35c1961f8127054e982d1a53adfdd4b79ed5d0dd72ae03cd':raise ValueError('Cases differ from published digest')
    p=json.loads((ROOT/'evidence/protocol.json').read_text(encoding='utf-8')); raw=gzip.decompress((ROOT/'evidence/measurements.json.gz').read_bytes());
    if hashlib.sha256(raw).hexdigest()!='0497642c38e21ae78361fbfdd113c2769896b68b8a4eeff1ed791b1e450fd37e':raise ValueError('Measurement archive differs from published digest')
    report=json.loads(raw)
    if (report['status']!='complete_with_interruption' or not report['disk_weights_verified']
        or set(report['completed_models'])!={m['name'] for m in p['models']}):
        raise ValueError('Run incomplete or weights changed')
    if p.get('mechanical_gate'):
        checks=report.get('mechanical_checks',{})
        if set(checks)!={m['name'] for m in p['models']}:raise ValueError('Missing mechanical gate')
        for item in checks.values():
            if not item['finite'] or any(item[k]!=0 for k in ('one_pass_max_abs_diff','restored_max_abs_diff','causal_prefix_max_abs_diff')):
                raise ValueError('Mechanical gate failed')
    data=json.loads((ROOT/'data/cases.json').read_text(encoding='utf-8'));cases={x['id']:x for x in data['cases']}
    expected={(m['name'],c,i,mode) for m in p['models'] for c in p['case_ids'] for i in range(p['seeds_per_case']) for mode in p['modes']}
    rows={};mismatches=[]
    for row in report['groups']:
        key=(row['model'],row['case_id'],row['seed_index'],row['mode'])
        if key not in expected or key in rows:raise ValueError('Unexpected or duplicate group')
        case=cases[row['case_id']];case_index=p['case_ids'].index(case['id']);attempts=row['attempts']
        if case['split']!=p['split'] or not attempts or len(attempts)>(2 if row['mode']=='two_attempts' else 1):raise ValueError('Invalid attempt count or split')
        if row['ceiling_seconds']!=p['wall_seconds_per_group'] or row['wall_seconds']<0 or abs(row['budget_overrun_seconds']-max(0.,row['wall_seconds']-row['ceiling_seconds']))>1e-6:raise ValueError('Invalid timer')
        for i,a in enumerate(attempts):
            seed=p['seed_base']+case_index*p['seed_case_stride']+row['seed_index']*p['seed_rep_stride']+i*p['seed_attempt_stride']
            if a['seed']!=seed or len(a['token_ids'])!=a['output_tokens'] or a['output_tokens']>p['max_new_tokens'] or a['stop_reason'] not in ('eos','token_limit','wall_budget'):
                raise ValueError('Invalid seed, length or stop')
            if a['stop_reason']=='token_limit' and a['output_tokens']!=p['max_new_tokens']:raise ValueError('Invalid output limit')
        candidates=[(a['output_tokens'],i,parse(a['text'],a['stop_reason'])) for i,a in enumerate(attempts)]
        valid=[(length,i) for length,i,value in candidates if value is not None]
        selected=min(valid)[1] if valid else None
        value=candidates[selected][2] if selected is not None else None
        if row['selected_index']!=selected or row['selected_answer']!=value or row['gold']!=case['gold'] or row['correct']!=(value==case['gold']):
            raise ValueError('Incorrect selection or grade')
        rows[key]=row
    if set(rows)!=expected:raise ValueError('Missing groups')
    summary={}
    for model in p['models']:
        name=model['name'];summary[name]={}
        for mode in p['modes']:
            group=[x for k,x in rows.items() if k[0]==name and k[3]==mode]
            summary[name][mode]={'groups':len(group),'correct':sum(x['correct'] for x in group),'abstentions':sum(x['selected_index'] is None for x in group),
                'attempts':sum(len(x['attempts']) for x in group),'wall_seconds':sum(x['wall_seconds'] for x in group),
                'max_overrun_seconds':max(x['budget_overrun_seconds'] for x in group),
                'wall_stops':sum(a['stop_reason']=='wall_budget' for x in group for a in x['attempts']),
                'token_stops':sum(a['stop_reason']=='token_limit' for x in group for a in x['attempts']),
                'oracle_any_correct_diagnostic':sum(any(parse(a['text'],a['stop_reason'])==x['gold'] for a in x['attempts']) for x in group)}
        for c in p['case_ids']:
            for seed_index in range(p['seeds_per_case']):
                a=rows[(name,c,seed_index,'baseline')]['attempts'][0];b=rows[(name,c,seed_index,'two_attempts')]['attempts'][0]
                # Only full EOS samples are expected to replay exactly; time-stopped samples have variable prefix length.
                if a['stop_reason']==b['stop_reason']=='eos' and a['token_ids']!=b['token_ids']:mismatches.append((name,c,seed_index))
    return {'status':'passed','groups':len(rows),'summary':summary,'complete_first_attempt_replay_mismatches':mismatches,
            'limits':'Does not independently check local weights, prove source provenance, repeat inference, establish GPU isolation or FLOP equality; original 2B in-memory postcheck is missing.'}

if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False,indent=2))
