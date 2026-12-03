"""One fixed 2B reader across completed retrieval runs, dev then eval per method."""
import hashlib,json,sys,time,platform,traceback
from pathlib import Path
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P.parent/'AR-9-memory-scale/code'))
from run import QwenBackend,snapshot,identity
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
load=lambda f:json.loads(f.read_text(encoding='utf-8'))
SYSTEM='Answer using only the memory record. If it does not contain the answer, reply UNKNOWN. Reply with a short answer only.'
def messages(record,question):return [{'role':'system','content':SYSTEM},{'role':'user','content':'Memory record: '+record+'\nQuestion: '+question}]
def write(f,x):
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(f)
def main():
 frozen=P/'evidence/frozen-v4.json'
 for name,h in load(frozen)['files'].items():assert sha(P/name)==h,name
 cases=load(P/'data/long-panels-v4.json');path=P.parent/'AR-7-layer-recurrence/models/Qwen3.5-2B';files=snapshot(path);assert identity(files)=='Qwen3.5-2B'
 tasks=[]
 for method in ('bm25','qwen-0.8b','qwen-2b'):
  for split in ('dev','eval'):
   source=P/'runs'/f'{method}-long-{split}-v4';out=P/'runs'/f'reader-{method}-long-{split}-v4';meta=load(source/'manifest.json');cs=[c for c in cases if c['split']==split]
   assert meta['status']=='completed' and meta['cases']==len(cs) and meta['frozen_sha256']==sha(frozen)
   if out.exists():raise FileExistsError(out)
   tasks.append((method,split,source,out,cs))
 backend=QwenBackend(path,'cuda',5500);t=backend.torch;tok=backend.tokenizer;model=backend.model
 for method,split,source,out,cs in tasks:
  meta={'status':'running','method':method,'split':split,'frozen_sha256':sha(frozen),'retrieval_manifest_sha256':sha(source/'manifest.json'),'retrieval_result_sha256':{c['id']:sha(source/(c['id']+'.json')) for c in cs},'model_files_sha256':files,'model_identity':'Qwen3.5-2B','device':'cuda','max_new_tokens':192,'python':platform.python_version()}
  if split=='eval':
   prior=P/'runs'/f'reader-{method}-long-dev-v4';pm=load(prior/'manifest.json');assert pm['status']=='completed' and pm['frozen_sha256']==meta['frozen_sha256'] and pm['model_files_sha256']==files
   assert load(source/'manifest.json')['pilot_sha256']==pm['retrieval_manifest_sha256'];meta['pilot_manifest_sha256']=sha(prior/'manifest.json')
  out.mkdir(parents=True);write(out/'manifest.json',meta)
  try:
   for c in cs:
    r=load(source/(c['id']+'.json'));pick=r['selected'];rr=[z for z in c['records'] if z['id']==pick];assert pick is None or len(rr)==1
    record=rr[0]['text'] if rr else 'NO RECORD';msg=messages(record,c['question']);prompt=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs=tok(prompt,return_tensors='pt').to('cuda');n=int(inputs['input_ids'].shape[1]);assert n<=4096
    t.cuda.synchronize();t.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with t.inference_mode():outids=model.generate(**inputs,max_new_tokens=192,max_time=90,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
    t.cuda.synchronize();seconds=time.perf_counter()-start;ids=outids[0,n:].tolist();eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);eos.add(tok.eos_token_id)
    row={'case_id':c['id'],'selected':pick,'record':record,'question':c['question'],'input_tokens':n,'text':tok.decode(ids,skip_special_tokens=True),'token_ids':ids,'terminated_eos':bool(ids and ids[-1] in eos),'seconds':seconds,'peak_allocated_bytes':int(t.cuda.max_memory_allocated())}
    write(out/(c['id']+'.json'),row);print('reader',method,split,c['id'],flush=True)
   meta.update(status='completed',cases=len(cs));write(out/'manifest.json',meta)
  except Exception as e:
   meta.update(status='failed',error=repr(e),traceback=traceback.format_exc());write(out/'manifest.json',meta);raise
if __name__=='__main__':main()
