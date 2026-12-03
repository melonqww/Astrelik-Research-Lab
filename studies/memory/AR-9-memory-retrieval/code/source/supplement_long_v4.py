"""Supplementary retrospective-witness analysis; frozen primary labels unchanged."""
import json,csv
from pathlib import Path
P=Path(__file__).resolve().parents[1]
load=lambda f:json.loads(f.read_text(encoding='utf-8'))
data=load(P/'data/long-panels-v4.json');extra=load(P/'evidence/alternative-witness-review-v4.json');mapping={x['base_id']:x['alternative_evidence_message_ids'] for x in extra['items']};rows=[]
for method in ('bm25','qwen-0.8b','qwen-2b'):
 for c in data:
  if c['split']!='eval' or not c['labels']['answerable']:continue
  r=load(P/'runs'/f'{method}-long-eval-v4'/(c['id']+'.json'));gold=set(c['labels']['relevant_record_ids']);evidence=mapping.get(c['base_id'],[])
  alt={z['id'] for z in c['records'] if evidence and all(z['message_start']<=i<=z['message_end'] for i in evidence)}
  rows.append({'method':method,'id':c['id'],'messages':c['message_count'],'primary_hit':r['selected'] in gold,'extended_hit':r['selected'] in gold|alt,'additional_witness_accepted':r['selected'] in alt-gold,'selected':r['selected']})
s=[]
for method in ('bm25','qwen-0.8b','qwen-2b'):
 for n in (128,256):
  rs=[r for r in rows if (r['method'],r['messages'])==(method,n)];s.append({'method':method,'messages':n,'cases':len(rs),'primary_hit1':sum(r['primary_hit'] for r in rs),'extended_hit1':sum(r['extended_hit'] for r in rs),'new_cases':[r['id'] for r in rs if r['additional_witness_accepted']]})
(P/'metrics/alternative-witness-v4.json').write_text(json.dumps({'status':'posthoc_supplementary_not_exhaustive','primary_labels_unchanged':True,'summary':s,'per_case':rows},ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(s,ensure_ascii=False,indent=2))
