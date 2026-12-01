"""Score saved extraction outputs and deterministic storage policies, without inference."""
import csv
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/dialogue-v3'
DATA=ROOT/'data/dialogue-v3'
METRICS=ROOT/'metrics/dialogue-v3'
MODELS=['Qwen3.5-0.8B','Qwen3.5-2B']
POLICIES=['append_first','append_latest_scoped','replace_latest']
def load(path): return json.loads(path.read_text(encoding='utf-8'))
def norm(s): return ' '.join(s.casefold().split()) if isinstance(s,str) else None

def replay(facts,policy):
    records=[]
    for fact in facts:
        if fact is None:continue
        if policy=='replace_latest':records=[r for r in records if r['key'] != fact['key']]
        records.append(fact)
    return records
def read(records,key,policy):
    matches=[r['value'] for r in records if r['key']==key]
    return (matches[0] if policy=='append_first' else matches[-1]) if matches else None
def correct(extracted, gold):
    return extracted is not None and extracted['key']==gold['key'] and norm(extracted['value'])==norm(gold['value'])

def main():
    cases=[x for x in load(DATA/'cases.json') if x['split']=='eval']; rows=[]; extracts=[]
    for model in MODELS:
        for c in cases:
            saved=load(RUN/model/'eval'/(c['id']+'.json'))
            if saved['case_id']!=c['id'] or saved['model']!=model or len(saved['messages'])!=3: raise ValueError('Bad saved record')
            fs=[]
            for i,(got,gold) in enumerate(zip(saved['messages'],c['facts'])):
                if got['message']!=c['messages'][i]: raise ValueError('Different message')
                f=got['parsed'];fs.append(f)
                extracts.append({'model':model,'case_id':c['id'],'kind':c['kind'],'message_index':i,'correct':correct(f,gold),
                    'valid':f is not None,'expected_key':gold['key'],'parsed_key':f['key'] if f else '',
                    'expected_value':gold['value'],'parsed_value':f['value'] if f else '',
                    'seconds':got['seconds'],'tokens':len(got['token_ids'])})
            for policy in POLICIES:
                store=replay(fs,policy);oracle=replay(c['facts'],policy)
                for q in c['queries']:
                    value=read(store,q['key'],policy);expected=q['gold']
                    rows.append({'model':model,'case_id':c['id'],'kind':c['kind'],'policy':policy,'role':q['role'],
                        'key':q['key'],'gold':expected,'answer':value,'correct':value is not None and norm(value)==norm(expected),
                        'abstain':value is None,'oracle_answer':read(oracle,q['key'],policy)})
    METRICS.mkdir(parents=True,exist_ok=True)
    for filename,data in [('answers.csv',rows),('extractions.csv',extracts)]:
        with (METRICS/filename).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    print('queries',len(rows),'extractions',len(extracts))
    for model in MODELS:
        print(model,'extraction',sum(x['correct'] for x in extracts if x['model']==model),'/',sum(x['model']==model for x in extracts))
        for kind in ('update','coexist'):
            for policy in POLICIES:
                for role in ('incoming','unaffected'):
                    subset=[x for x in rows if x['model']==model and x['kind']==kind and x['policy']==policy and x['role']==role]
                    print(kind,policy,role,sum(x['correct'] for x in subset),'/',len(subset),'abstain',sum(x['abstain'] for x in subset))
if __name__=='__main__':main()
