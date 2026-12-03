"""Independent v4 output/transition audit; model weights are never loaded."""
import json,hashlib,math,re,csv,unicodedata
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
P=Path(__file__).resolve().parents[1]
load=lambda f:json.loads(f.read_text(encoding='utf-8'))
cache={}
def sha(f):
 k=str(f.resolve())
 if k not in cache:
  h=hashlib.sha256()
  with f.open('rb') as stream:
   for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
  cache[k]=h.hexdigest()
 return cache[k]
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
def main():
 frozen=P/'evidence/frozen-v4.json'
 for name,h in load(frozen)['files'].items():assert sha(P/name)==h,name
 data=load(P/'data/long-panels-v4.json');toks={};eosmap={};rows=[];readers=[];calls=0
 for name in ('Qwen3.5-0.8B','Qwen3.5-2B'):
  f=P.parent/'AR-7-layer-recurrence/models'/name;tok=AutoTokenizer.from_pretrained(f,local_files_only=True,trust_remote_code=False);toks[name]=tok
  config=load(f/'config.json');eos=config.get('eos_token_id',config['text_config']['eos_token_id']);eos=set(eos if isinstance(eos,list) else [eos]);eos.add(tok.eos_token_id)
  if (f/'generation_config.json').exists():
   v=load(f/'generation_config.json').get('eos_token_id');eos.update(v if isinstance(v,list) else [v])
  eosmap[name]=eos
 def verify_tokens(result,name,messages,limit):
  tok=toks[name];ids=result['token_ids'];text=result.get('raw_text',result.get('text'));assert ids and len(ids)<=limit and tok.decode(ids,skip_special_tokens=True)==text
  assert result['terminated_eos']==(ids[-1] in eosmap[name])
  s=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  assert len(tok(s)['input_ids'])==result['input_tokens']<=4096
 for method in ('bm25','qwen-0.8b','qwen-2b'):
  name='Qwen3.5-0.8B' if method=='qwen-0.8b' else 'Qwen3.5-2B'
  for split in ('dev','eval'):
   folder=P/'runs'/f'{method}-long-{split}-v4';m=load(folder/'manifest.json');cs=[c for c in data if c['split']==split]
   assert m['status']=='completed' and m['cases']==len(cs) and m['frozen_sha256']==sha(frozen)
   if split=='eval':assert m['pilot_sha256']==sha(P/'runs'/f'{method}-long-dev-v4/manifest.json')
   if method!='bm25':
    root=P.parent/'AR-7-layer-recurrence/models'/name
    for f,h in m['model_files_sha256'].items():assert sha(root/f)==h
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
   for f,h in rm['model_files_sha256'].items():assert sha(P.parent/'AR-7-layer-recurrence/models/Qwen3.5-2B'/f)==h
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
 (P/'metrics').mkdir(exist_ok=True)
 for fn,rs in [('long-retrieval-v4.csv',rows),('long-reader-v4.csv',readers)]:
  with (P/'metrics'/fn).open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
 out={'audit':'passed','retrieval_outputs':len(rows),'model_search_calls':calls,'reader_outputs':len(readers),'scope':'Independent lexical ranks, hierarchy transitions/grades, input length reconstruction and output decoding, disk hashes and pilot/reader linkage. No inference rerun or independent semantic validation. Actual in-memory weights, actual input token IDs and GPU isolation are not independently established.','summary':summaries,'paired':paired}
 (P/'metrics/long-summary-v4.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
