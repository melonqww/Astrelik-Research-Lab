"""Frozen long-dialogue runs. All GPU inference is explicit and sequential."""
import argparse,hashlib,json,sys,time,platform,traceback
from pathlib import Path
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P.parent/'AR-9-memory-scale/code'))
from core import bm25
from run import QwenBackend,snapshot,identity
from long_core_v4 import select_hierarchical,view
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,x):
 t=f.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');t.replace(f)
def main():
 a=argparse.ArgumentParser();a.add_argument('--method',choices=['bm25','qwen-0.8b','qwen-2b'],required=True);a.add_argument('--split',choices=['dev','eval'],required=True);args=a.parse_args()
 out=P/'runs'/f'{args.method}-long-{args.split}-v4'
 if out.exists():raise FileExistsError(out)
 frozen=json.loads((P/'evidence/frozen-v4.json').read_text(encoding='utf-8'))
 for name,h in frozen['files'].items():
  if sha(P/name)!=h:raise ValueError('Frozen source changed: '+name)
 allcases=json.loads((P/'data/long-panels-v4.json').read_text(encoding='utf-8'));cases=[c for c in allcases if c['split']==args.split]
 meta={'status':'running','method':args.method,'split':args.split,'frozen_sha256':sha(P/'evidence/frozen-v4.json'),'python':platform.python_version(),'group_size':4,'max_input_tokens':4096,'max_new_tokens':64,'device':'cpu' if args.method=='bm25' else 'cuda','model_files_sha256':{}}
 if args.method!='bm25':
  import torch,transformers
  path=P.parent/'AR-7-layer-recurrence/models'/('Qwen3.5-0.8B' if args.method=='qwen-0.8b' else 'Qwen3.5-2B')
  meta.update(model_files_sha256=snapshot(path),torch=torch.__version__,transformers=transformers.__version__);meta['model_identity']=identity(meta['model_files_sha256'])
 if args.split=='eval':
  pilot=P/'runs'/f'{args.method}-long-dev-v4';prior=json.loads((pilot/'manifest.json').read_text(encoding='utf-8'))
  if prior['status']!='completed' or prior['cases']!=sum(c['split']=='dev' for c in allcases):raise ValueError('Incomplete dev')
  if any(prior.get(k)!=v for k,v in meta.items() if k not in ('split','status')):raise ValueError('Pilot configuration differs')
  for c in (c for c in allcases if c['split']=='dev'):
   r=json.loads((pilot/(c['id']+'.json')).read_text(encoding='utf-8'));assert r['case_id']==c['id']
  meta['pilot_sha256']=sha(pilot/'manifest.json')
 out.mkdir(parents=True);write(out/'manifest.json',meta)
 try:
  backend=QwenBackend(path,'cuda',5500) if args.method!='bm25' else None
  for c in cases:
   start=time.perf_counter()
   if backend:
    def search(v,i):
     r=backend.search(v,out,c['id']+f'-node{i}');r['view_sha256']=hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest();return r
    choice,traces=select_hierarchical(c,search)
    result={'selected':choice,'traces':traces,'ranked':[{'id':choice,'score':None}] if choice else [],'status':'selected' if choice else 'abstained'}
   else:
    ranked=bm25(c['question'],c['records']);ranked=ranked if ranked and ranked[0]['score']>0 else []
    result={'selected':ranked[0]['id'] if ranked else None,'ranked':ranked,'traces':[],'status':'selected' if ranked else 'zero_score'}
   result.update(case_id=c['id'],elapsed_seconds=time.perf_counter()-start);write(out/(c['id']+'.json'),result)
   print(args.method,args.split,c['id'],result['status'],'calls',len(result['traces']),flush=True)
  meta.update(status='completed',cases=len(cases));write(out/'manifest.json',meta)
 except Exception as e:
  meta.update(status='failed',error=repr(e),traceback=traceback.format_exc());write(out/'manifest.json',meta);raise
if __name__=='__main__':main()
