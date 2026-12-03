"""Recompute all published measurements using only Python standard library.
Source snapshots and measurement hashes are checked; tokenizer decoding is external.
"""
import json,hashlib,math,re,csv,unicodedata,gzip
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parents[1]
BUNDLE_SHA = '7cf255be3f0adb4f05275f2ac9596dc7b836aeff695cfa57b7087340a98c544e'
_bundle = None
cache = {}
ALIASES = {'evidence/frozen-v4.json': 'evidence/frozen-inputs.json', 'data/long-panels-v4.json': 'data/panels.json'}
def package_info():return json.loads((P/'evidence/package-info.json').read_text(encoding='utf-8'))
def disk_file(f):
 key=f.relative_to(P).as_posix()
 info=package_info()
 mapped=info['frozen_source_map'].get(key,ALIASES.get(key,key))
 return P/mapped
def load(f):
 global _bundle
 key=f.relative_to(P).as_posix()
 if key.startswith('runs/'):
  if _bundle is None:
   raw=gzip.decompress((P/'evidence/measurements.json.gz').read_bytes())
   assert hashlib.sha256(raw).hexdigest()==BUNDLE_SHA,'Measurement archive changed'
   _bundle=json.loads(raw)
  _,folder,name=key.split('/')
  reader=folder.startswith('reader-')
  label=folder[7:] if reader else folder
  method,rest=label.split('-long-');split=rest[:-3]
  part=_bundle['runs'][method+'/'+split]
  return part[('reader' if reader else 'retrieval')+'_manifest'] if name=='manifest.json' else part['reader' if reader else 'retrieval'][name[:-5]]
 return json.loads(disk_file(f).read_text(encoding='utf-8'))
def sha(f):
 key=f.relative_to(P).as_posix()
 if key not in cache:
  raw=(json.dumps(load(f),ensure_ascii=False,indent=2)+'\n').replace('\n','\r\n').encode('utf-8') if key.startswith('runs/') else disk_file(f).read_bytes()
  cache[key]=hashlib.sha256(raw).hexdigest()
 return cache[key]
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def bm25(c):
 ts=lambda s:re.findall(r'\w+',s.casefold());ds=[Counter(ts(r['text'])) for r in c['records']];length=[sum(d.values()) for d in ds];avg=sum(length)/len(length);rank=[]
 for i,r in enumerate(c['records']):
  val=0.
  for w in ts(c['question']):
   f=ds[i][w];df=sum(w in z for z in ds)
   if f:val+=math.log(1+(len(ds)-df+.5)/(df+.5))*f*2.2/(f+1.2*(.25+.75*length[i]/avg))
  rank.append((r['id'],val,r['order']))
 rank.sort(key=lambda x:(-x[1],x[2],x[0]));return [{'id':i,'score':s} for i,s,_ in rank] if rank[0][1]>0 else []
def prompt(v):
 body='Records (oldest to newest):\n'+'\n'.join(r['id']+': '+r['text'] for r in v['records'])+'\nQuestion: '+v['question']
 return [{'role':'system','content':'Select the one memory record that best answers the question. If the answer is not in the records, reply NONE. Reply only with the record ID or NONE, with no explanation.'},{'role':'user','content':body}]
def verify_supplements(data,rows,readers):
 cases={c['id']:c for c in data};proof=load(P/'evidence/alternative-witnesses.json');witness={x['base_id']:x['alternative_evidence_message_ids'] for x in proof['items']};extended=[]
 for r in rows:
  if r['split']!='eval' or not r['answerable']:continue
  c=cases[r['id']];gold=set(c['labels']['relevant_record_ids']);ids=witness.get(c['base_id'],[])
  alt={z['id'] for z in c['records'] if ids and all(z['message_start']<=i<=z['message_end'] for i in ids)}
  extended.append({'method':r['method'],'id':r['id'],'messages':r['messages'],'primary_hit':r['selected'] in gold,'extended_hit':r['selected'] in gold|alt,'additional_witness_accepted':r['selected'] in alt-gold,'selected':r['selected']})
 doc=load(P/'metrics/alternative-witnesses.json');assert doc['primary_labels_unchanged'] and doc['status']=='posthoc_supplementary_not_exhaustive';assert doc['per_case']==extended
 for entry in doc['summary']:
  rs=[x for x in extended if (x['method'],x['messages'])==(entry['method'],entry['messages'])]
  assert entry['cases']==len(rs) and entry['primary_hit1']==sum(x['primary_hit'] for x in rs) and entry['extended_hit1']==sum(x['extended_hit'] for x in rs)
  assert entry['new_cases']==[x['id'] for x in rs if x['additional_witness_accepted']]
 review=load(P/'metrics/reader-review.json');assert review['status']=='posthoc_author_review' and not review['independent_human_review'] and not review['changes_frozen_labels_or_primary_exact'];decisions=[]
 bykey={(r['method'],r['id']):r for r in rows}
 for r in readers:
  if r['split']!='eval':continue
  c=cases[r['id']];idx=str(int(c['base_id'].split('-q')[1]));allowed=set(review['accepted_strings_by_question'][idx]+[c['labels']['reference_answer']]);text=r['text'].strip();accepted=bool(r['terminated_eos'] and text in allowed)
  pick=bykey[r['method'],r['id']]['selected'];ids=witness.get(c['base_id'],[]);alt={z['id'] for z in c['records'] if ids and all(z['message_start']<=i<=z['message_end'] for i in ids)};support=pick in set(c['labels']['relevant_record_ids'])|alt
  decisions.append({'method':r['method'],'id':r['id'],'messages':r['messages'],'answer':text,'reference':c['labels']['reference_answer'],'accepted_by_review':accepted,'annotated_or_alternative_support':support,'supported_accepted_answer':accepted and (support or not c['labels']['answerable']),'answerable':c['labels']['answerable']})
 assert decisions==review['per_case']
 for entry in review['summary']:
  rs=[x for x in decisions if (x['method'],x['messages'])==(entry['method'],entry['messages'])]
  assert entry['cases']==len(rs) and entry['accepted']==sum(x['accepted_by_review'] for x in rs) and entry['supported_accepted']==sum(x['supported_accepted_answer'] for x in rs)
def main():
 frozen=P/'evidence/frozen-v4.json'
 for name,h in load(frozen)['files'].items():assert sha(P/name)==h,name
 data=load(P/'data/long-panels-v4.json');rows=[];readers=[];calls=0
 assert package_info()['measurement_uncompressed_sha256']==BUNDLE_SHA
 def verify_tokens(result,name,messages,limit):
  ids=result['token_ids'];assert ids and len(ids)<=limit and all(isinstance(i,int) and i>=0 for i in ids)
  assert isinstance(result.get('raw_text',result.get('text')),str)
  # EOS ID is a numeric model fact from the fixed local config/tokenizer.
  assert result['terminated_eos']==(ids[-1]==248044)
  assert 0<result['input_tokens']<=4096
 for method in ('bm25','qwen-0.8b','qwen-2b'):
  name='Qwen3.5-0.8B' if method=='qwen-0.8b' else 'Qwen3.5-2B'
  for split in ('dev','eval'):
   folder=P/'runs'/f'{method}-long-{split}-v4';m=load(folder/'manifest.json');cs=[c for c in data if c['split']==split]
   assert m['status']=='completed' and m['cases']==len(cs) and m['frozen_sha256']==sha(frozen)
   if split=='eval':assert m['pilot_sha256']==sha(P/'runs'/f'{method}-long-dev-v4/manifest.json')
   for c in cs:
    r=load(folder/(c['id']+'.json'));assert r['case_id']==c['id'];gold=set(c['labels']['relevant_record_ids']);loss=None;invalid=0;incomplete=0
    if method=='bm25':
     rank=bm25(c);assert rank==r['ranked'];pick=rank[0]['id'] if rank else None
    else:
     remaining=list(c['records']);traces=r['traces'];index=0;level=0
     while len(remaining)>4:
      new=[]
      for i in range(0,len(remaining),4):
       group=remaining[i:i+4];node=traces[index];index+=1;assert node['level']==level and node['kind']=='group' and node['candidate_ids']==[z['id'] for z in group]
       v={'question':c['question'],'records':[{k:z[k] for k in ('id','order','text')} for z in group]};out=node['result'];verify_tokens(out,name,prompt(v),64)
       assert out['view_sha256']==hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
       raw=out['raw_text'].strip();pick=raw if raw in node['candidate_ids'] and out['terminated_eos'] else None
       status='incomplete' if not out['terminated_eos'] else 'selected' if pick else 'abstained' if raw=='NONE' else 'invalid_format'
       assert out['selected']==pick and out['status']==status;invalid+=status=='invalid_format';incomplete+=status=='incomplete'
       if pick:new.append(next(z for z in group if z['id']==pick))
      if gold and loss is None and not gold.intersection(z['id'] for z in new):loss=level
      remaining=new;level+=1
     if remaining:
      node=traces[index];index+=1;assert node['kind']=='final' and node['level']==level and node['candidate_ids']==[z['id'] for z in remaining]
      v={'question':c['question'],'records':[{k:z[k] for k in ('id','order','text')} for z in remaining]};out=node['result'];verify_tokens(out,name,prompt(v),64)
      assert out['view_sha256']==hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
      raw=out['raw_text'].strip();pick=raw if raw in node['candidate_ids'] and out['terminated_eos'] else None
      status='incomplete' if not out['terminated_eos'] else 'selected' if pick else 'abstained' if raw=='NONE' else 'invalid_format'
      assert out['selected']==pick and out['status']==status;invalid+=status=='invalid_format';incomplete+=status=='incomplete'
      if gold and loss is None and pick not in gold:loss=level
     else:pick=None
     assert index==len(traces);calls+=index
    assert pick==r['selected']
    row={'method':method,'split':split,'id':c['id'],'base_id':c['base_id'],'messages':c['message_count'],'answerable':bool(gold),'hit1':pick in gold if gold else None,'hit3':bool(gold&{x['id'] for x in r['ranked'][:3]}) if method=='bm25' and gold else None,'false_selection':pick is not None if not gold else None,'selected':pick,'first_loss_level':loss,'calls':len(r['traces']),'invalid_calls':invalid,'incomplete_calls':incomplete,'seconds':r['elapsed_seconds']}
    rows.append(row)
   rd=P/'runs'/f'reader-{method}-long-{split}-v4';rm=load(rd/'manifest.json');assert rm['status']=='completed' and rm['cases']==len(cs) and rm['frozen_sha256']==sha(frozen) and rm['retrieval_manifest_sha256']==sha(folder/'manifest.json')
   if split=='eval':assert rm['pilot_manifest_sha256']==sha(P/'runs'/f'reader-{method}-long-dev-v4/manifest.json')
   for c in cs:
    source=folder/(c['id']+'.json');assert rm['retrieval_result_sha256'][c['id']]==sha(source);selected=load(source)['selected'];matches=[z for z in c['records'] if z['id']==selected];record=matches[0]['text'] if matches else 'NO RECORD';r=load(rd/(c['id']+'.json'))
    assert r['record']==record and r['selected']==selected and r['question']==c['question'] and r['case_id']==c['id']
    msg=[{'role':'system','content':'Answer using only the memory record. If it does not contain the answer, reply UNKNOWN. Reply with a short answer only.'},{'role':'user','content':'Memory record: '+record+'\nQuestion: '+c['question']}];verify_tokens(r,'Qwen3.5-2B',msg,192)
    exact=r['terminated_eos'] and norm(r['text'])==norm(c['labels']['reference_answer']);support=selected in c['labels']['relevant_record_ids']
    readers.append({'method':method,'split':split,'id':c['id'],'base_id':c['base_id'],'messages':c['message_count'],'strict_exact':exact,'annotated_support':support,'answerable':c['labels']['answerable'],'correct_without_annotated_support':exact and c['labels']['answerable'] and not support,'terminated_eos':r['terminated_eos'],'text':r['text']})
 summaries=[];paired=[]
 for method in ('bm25','qwen-0.8b','qwen-2b'):
  for split in ('dev','eval'):
   for n in (128,256):
    rr=[x for x in rows if (x['method'],x['split'],x['messages'])==(method,split,n)];aa=[x for x in rr if x['answerable']];bb=[x for x in rr if not x['answerable']];rd=[x for x in readers if (x['method'],x['split'],x['messages'])==(method,split,n)]
    summaries.append({'method':method,'split':split,'messages':n,'answerable':len(aa),'hit1':sum(x['hit1'] for x in aa),'hit3':sum(x['hit3'] for x in aa) if method=='bm25' else None,'absent':len(bb),'false_selection':sum(x['false_selection'] for x in bb),'reader_cases':len(rd),'reader_exact':sum(x['strict_exact'] for x in rd),'calls':sum(x['calls'] for x in rr),'invalid_calls':sum(x['invalid_calls'] for x in rr),'incomplete_calls':sum(x['incomplete_calls'] for x in rr),'loss_levels':dict(Counter(str(x['first_loss_level']) for x in aa if x['first_loss_level'] is not None))})
   group=[x for x in rows if x['method']==method and x['split']==split and x['answerable']];a={x['base_id']:x for x in group if x['messages']==128};b={x['base_id']:x for x in group if x['messages']==256};g=sum(not a[k]['hit1'] and b[k]['hit1'] for k in a);l=sum(a[k]['hit1'] and not b[k]['hit1'] for k in a);paired.append({'method':method,'split':split,'pairs':len(a),'gains':g,'losses':l,'ties':len(a)-g-l})
 for filename,rs in [('retrieval.csv',rows),('reader.csv',readers)]:
  with (P/'metrics'/filename).open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
  expected=[{k:'' if v is None else str(v) for k,v in r.items()} for r in rs]
  assert actual==expected,'Published CSV differs: '+filename
 out={'audit':'passed','retrieval_outputs':len(rows),'model_search_calls':calls,'reader_outputs':len(readers),'scope':'Standard-library saved-output analysis: lexical ranks, hierarchy transitions/grades, source/archive hashes and pilot/reader linkage. No inference, token decoding, input tokenization, model-file or independent semantic verification.','summary':summaries,'paired':paired}
 expected=load(P/'metrics/summary.json')
 for k in ('retrieval_outputs','model_search_calls','reader_outputs','summary','paired'):assert out[k]==expected[k],k
 verify_supplements(data,rows,readers)
 print(f"PASS: {len(rows)} retrieval outputs, {calls} search calls, {len(readers)} reader answers; all tables and supplementary reviews match.")
 print('No inference, token decoding, input tokenization or external model-file verification performed.')
 return out
if __name__=='__main__':main()
