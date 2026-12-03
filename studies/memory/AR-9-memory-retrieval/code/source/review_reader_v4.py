"""Explicit post-hoc author review of all 120 eval answers; primary exact metric unchanged."""
import json,csv
from pathlib import Path
P=Path(__file__).resolve().parents[1]
load=lambda f:json.loads(f.read_text(encoding='utf-8'))
accepted={
1:['Два метра.'],2:['Три метра.'],3:['100 граммов','100 граммов.'],4:['70 граммов'],5:['Суббота'],6:['Воскресенье в двенадцать.'],7:['Маша и Олег'],8:['Лена и Олег'],9:['У Лены аллергия на орехи.'],10:['Пятница'],11:['Изношен регулятор громкости.'],12:['В синюю металлическую коробку.'],13:['Маша'],14:[],15:['9 человек'],16:['12'],17:['UNKNOWN'],18:['UNKNOWN'],19:['UNKNOWN'],20:['UNKNOWN']}
cs=load(P/'data/long-panels-v4.json');extra={x['base_id']:x['alternative_evidence_message_ids'] for x in load(P/'evidence/alternative-witness-review-v4.json')['items']};rows=[]
for method in ('bm25','qwen-0.8b','qwen-2b'):
 for c in cs:
  if c['split']!='eval':continue
  source=load(P/'runs'/f'{method}-long-eval-v4'/(c['id']+'.json'));r=load(P/'runs'/f'reader-{method}-long-eval-v4'/(c['id']+'.json'));i=int(c['base_id'].split('-q')[1]);allow=set(accepted[i]+[c['labels']['reference_answer']]);value=r['text'].strip();correct=bool(r['terminated_eos'] and value in allow)
  witnesses=extra.get(c['base_id'],[]);alt={z['id'] for z in c['records'] if witnesses and all(z['message_start']<=j<=z['message_end'] for j in witnesses)};support=source['selected'] in set(c['labels']['relevant_record_ids'])|alt
  rows.append({'method':method,'id':c['id'],'messages':c['message_count'],'answer':value,'reference':c['labels']['reference_answer'],'accepted_by_review':correct,'annotated_or_alternative_support':support,'supported_accepted_answer':correct and (support or not c['labels']['answerable']),'answerable':c['labels']['answerable']})
s=[]
for method in ('bm25','qwen-0.8b','qwen-2b'):
 for n in (128,256):
  r=[x for x in rows if (x['method'],x['messages'])==(method,n)];s.append({'method':method,'messages':n,'cases':len(r),'accepted':sum(x['accepted_by_review'] for x in r),'supported_accepted':sum(x['supported_accepted_answer'] for x in r)})
obj={'status':'posthoc_author_review','independent_human_review':False,'changes_frozen_labels_or_primary_exact':False,'scope':'All 120 eval answers grouped and inspected. Explicit accepted formulations; not a general semantic judge or independent validation. Generic incomplete location answers (separate box without blue metal detail) left unaccepted; UNKNOWN on answerable cases remains failure.','accepted_strings_by_question':accepted,'summary':s,'per_case':rows}
(P/'metrics/reader-author-review-v4.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(s,ensure_ascii=False,indent=2))
