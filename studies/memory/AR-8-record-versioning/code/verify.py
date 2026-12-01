"""Recompute published measurements from the saved study data; no model needed."""
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DIGEST='32fa49494fe60718462a9213e270f86c377092072a261a6c6271d3fc6d287d38'
MODELS=('Qwen3.5-0.8B','Qwen3.5-2B')
POLICIES=('append_first','append_latest_scoped','replace_latest')
PATTERN=re.compile(r'^(language|editor|drink|city|pet|transport)\s*[:=]\s*([^\n=:]+)$')
def require(value,message):
    if not value:raise ValueError(message)
def read_json(path):return json.loads(path.read_text(encoding='utf-8'))
def norm(x):return ' '.join(x.casefold().split()) if x is not None else None
def main():
    raw=gzip.decompress((ROOT/'evidence/measurements.json.gz').read_bytes())
    require(hashlib.sha256(raw).hexdigest()==DIGEST,'archive digest differs')
    b=json.loads(raw);p=read_json(ROOT/'data/protocol.json');cases=read_json(ROOT/'data/cases.json')
    require(hashlib.sha256((ROOT/'data/cases.json').read_bytes()).hexdigest()==p['data_sha256'],'case digest differs')
    case_by_id={x['id']:x for x in cases};selected=[x for x in cases if x['split']=='eval']
    require(len(cases)==16 and len(selected)==12 and len(case_by_id)==16,'incorrect dialogue panel')
    source=b['runs']['dialogue-v3'];answers=[];extractions=[];reader=[]
    for model in MODELS:
        require(source[model+'/dev-gate.json']['passed'] is True,'dev gate failed')
        for case in selected:
            rawcase=source[model+'/eval/'+case['id']+'.json'];readcase=source[model+'/reader/'+case['id']+'.json']
            require(rawcase['case_id']==case['id'] and rawcase['model']==model and len(rawcase['messages'])==3,'invalid extraction')
            require(readcase['model']==model and readcase['case_id']==case['id'] and len(readcase['outputs'])==6,'invalid reader')
            require({(x['policy'],x['role']) for x in readcase['outputs']}=={(a,q['role']) for a in POLICIES for q in case['queries']},'duplicate reader outputs')
            facts=[]
            for i,(item,gold) in enumerate(zip(rawcase['messages'],case['facts'])):
                require(item['message']==case['messages'][i] and len(item['token_ids'])>0,'message or tokens missing')
                m=PATTERN.fullmatch(item['text'].strip());fact={'key':m[1],'value':m[2].strip()} if m and m[2].strip() else None
                require(fact==item['parsed'],'parser mismatch');facts.append(fact)
                extractions.append({'model':model,'case_id':case['id'],'kind':case['kind'],'message_index':i,
                   'correct':fact is not None and fact['key']==gold['key'] and norm(fact['value'])==norm(gold['value']),
                   'valid':fact is not None,'expected_key':gold['key'],'parsed_key':fact['key'] if fact else '',
                   'expected_value':gold['value'],'parsed_value':fact['value'] if fact else '',
                   'seconds':item['seconds'],'tokens':len(item['token_ids'])})
            for policy in POLICIES:
                for query in case['queries']:
                    vals=[f['value'] for f in facts if f and f['key']==query['key']]
                    answer=(vals[0] if policy=='append_first' else vals[-1]) if vals else None
                    oracle=[f['value'] for f in case['facts'] if f['key']==query['key']]
                    oracle_answer=(oracle[0] if policy=='append_first' else oracle[-1]) if oracle else None
                    answers.append({'model':model,'case_id':case['id'],'kind':case['kind'],'policy':policy,'role':query['role'],
                       'key':query['key'],'gold':query['gold'],'answer':answer,
                       'correct':answer is not None and norm(answer)==norm(query['gold']),'abstain':answer is None,'oracle_answer':oracle_answer})
                    out=next(o for o in readcase['outputs'] if o['policy']==policy and o['role']==query['role'])
                    expected=f"{query['key']}: {answer}" if answer is not None else 'NO RECORD'
                    require(out['key']==query['key'] and out['record']==expected and out['token_ids'],'reader input mismatch')
                    reader.append({'model':model,'case_id':case['id'],'kind':case['kind'],'role':query['role'],
                       'policy':policy,'answer':out['text'].strip(),'gold':query['gold'],
                       'correct':norm(out['text'].strip())==norm(query['gold']),
                       'record_value':answer or '', 'record_correct':norm(answer)==norm(query['gold']) if answer is not None else False})
    for filename,expected in [('answers.csv',answers),('extractions.csv',extractions),('reader_answers.csv',reader)]:
        with (ROOT/'metrics'/filename).open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
        converted=[{k:'' if v is None else str(v) for k,v in row.items()} for row in expected]
        require(actual==converted,'table mismatch: '+filename)
    structured={x['id']:x for x in b['structured_cases']}; oldrows=b['structured_main']
    require(len(oldrows)==248 and len(structured)==64,'structured panel incomplete')
    seen=set()
    for row in oldrows:
        c=structured[row['pair_id']];policy=row['policy'];k=c['changed_key'];latest=c['new_value'];old=c['old_state']
        require((row['pair_id'],policy) not in seen,'duplicate structured row');seen.add((row['pair_id'],policy))
        require(policy in (*POLICIES,'global_latest'),'unknown policy')
        picked=old[k] if policy=='append_first' else latest
        co=sum((latest if policy=='global_latest' else old[z])==c['current_state'][z] for z in c['unaffected_keys'])
        require(row['updated_key_correct']==(picked==latest) and row['coexist_correct']==co and row['coexist_total']==len(c['unaffected_keys'])
                and row['history_recovered']==(policy!='replace_latest') and row['stored_records']==len(old)+(policy!='replace_latest'), 'structured result mismatch')
    print('PASS: 248 structured rows, 72 extractions, 144 memory selections and 144 model answers; three CSV tables match.')
    print('This analysis does not rerun inference, decode token IDs, or establish the origin of model outputs.')
if __name__=='__main__':main()
