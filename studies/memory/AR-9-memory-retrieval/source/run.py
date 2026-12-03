"""Explicitly invoked experiment runner. Never starts a model on import.

Not yet model-tested. Only reads model weights from an explicit local directory.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import time
import urllib.request
from pathlib import Path
from core import blind,bm25,decode_choice

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/scenarios-v1.json'
MODELS=('e5','qwen')
OLLAMA_NAME='qwen3-embedding:0.6b'
OLLAMA_DIGEST='06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439'
QWEN_WEIGHTS={'Qwen3.5-0.8B':'04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696',
              'Qwen3.5-2B':'aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'}
def qwen_identity(files):
    matched=[name for name,digest in QWEN_WEIGHTS.items() if digest in files.values()]
    if len(matched)!=1:raise ValueError('Qwen model weights do not match the frozen AR-7 snapshots')
    return matched[0]
def ollama_request(endpoint,payload=None):
    # Fixed loopback endpoint: never send study data to a remote server.
    url='http://127.0.0.1:11434'+endpoint
    body=None if payload is None else json.dumps(payload).encode('utf-8')
    request=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=120) as response:return json.loads(response.read())

def cosine(a,b):
    if not a or len(a)!=len(b) or not all(math.isfinite(x) for x in a+b):raise ValueError('Invalid embedding')
    n1=math.sqrt(sum(x*x for x in a));n2=math.sqrt(sum(x*x for x in b))
    if n1==0 or n2==0:raise ValueError('Zero embedding')
    return sum(x*y for x,y in zip(a,b))/(n1*n2)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def snapshot(path):
    if not path.is_dir():raise ValueError('Model path must be an existing local directory')
    files=[p for p in path.rglob('*') if p.is_file() and p.suffix in ('.json','.safetensors','.bin','.txt','.model','.jinja')]
    if not files:raise ValueError('No model assets found')
    return {p.relative_to(path).as_posix():sha(p) for p in sorted(files)}

class E5:
    def __init__(self,path,device):
        import torch
        from transformers import AutoModel,AutoTokenizer
        self.torch=torch;self.device=device
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False).eval().to(device)
        if self.model.config.model_type!='bert' and 'xlm' not in self.model.config.model_type:
            raise ValueError('Unexpected E5 model type; verify snapshot and protocol')
    def encode(self,texts):
        torch=self.torch; batch=self.tokenizer(texts,max_length=512,padding=True,truncation=True,return_tensors='pt').to(self.device)
        with torch.inference_mode():
            hidden=self.model(**batch).last_hidden_state;mask=batch['attention_mask'].unsqueeze(-1)
            pooled=(hidden*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
            vectors=torch.nn.functional.normalize(pooled,p=2,dim=1)
        if not torch.isfinite(vectors).all():raise ValueError('Nonfinite embeddings')
        return vectors
    def search(self,view):
        if self.device.startswith('cuda'):self.torch.cuda.synchronize()
        start=time.perf_counter();docs=self.encode(['passage: '+r['text'] for r in view['records']]);index_seconds=time.perf_counter()-start
        if self.device.startswith('cuda'):
            self.torch.cuda.synchronize();index_seconds=time.perf_counter()-start
        start=time.perf_counter();q=self.encode(['query: '+view['question']]);scores=(docs@q[0]).cpu().tolist()
        if self.device.startswith('cuda'):self.torch.cuda.synchronize()
        query_seconds=time.perf_counter()-start
        ranked=[{'id':r['id'],'score':float(x),'order':r['order']} for r,x in zip(view['records'],scores)]
        if any(not math.isfinite(x['score']) for x in ranked):raise ValueError('Nonfinite similarity')
        ranked.sort(key=lambda x:(-x['score'],x['order'],x['id']))
        return {'ranked':[{'id':x['id'],'score':x['score']} for x in ranked],
                'selected':ranked[0]['id'] if ranked else None,'index_seconds':index_seconds,'query_seconds':query_seconds}

class OllamaEmbedding:
    def search(self,view):
        start=time.perf_counter()
        docs=ollama_request('/api/embed',{'model':OLLAMA_NAME,'input':[r['text'] for r in view['records']],'truncate':False})
        index_seconds=time.perf_counter()-start
        query='Instruct: Given a user question, retrieve the memory record that answers the question\nQuery: '+view['question']
        start=time.perf_counter();q=ollama_request('/api/embed',{'model':OLLAMA_NAME,'input':query,'truncate':False})
        query_seconds=time.perf_counter()-start
        vectors=docs['embeddings'];queries=q['embeddings']
        if len(vectors)!=len(view['records']) or len(queries)!=1:raise ValueError('Bad embedding batch size')
        ranked=[{'id':r['id'],'score':cosine(v,queries[0]),'order':r['order']} for r,v in zip(view['records'],vectors)]
        ranked.sort(key=lambda x:(-x['score'],x['order'],x['id']))
        return {'ranked':[{'id':x['id'],'score':x['score']} for x in ranked],
                'selected':ranked[0]['id'] if ranked else None,'index_seconds':index_seconds,'query_seconds':query_seconds,
                'embedding_dimension':len(queries[0]),'index_prompt_tokens':docs.get('prompt_eval_count'),
                'query_prompt_tokens':q.get('prompt_eval_count')}

class Qwen:
    def __init__(self,path,device):
        import torch
        from transformers import AutoModelForImageTextToText,AutoTokenizer
        self.torch=torch;self.device=device
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,trust_remote_code=False,
                 dtype=torch.bfloat16,attn_implementation='eager').eval().requires_grad_(False).to(device)
    def search(self,view):
        torch=self.torch
        sys='Select the one memory record that best answers the question. If the answer is not in the records, reply NONE. Reply only with the record ID or NONE, with no explanation.'
        body='Records (oldest to newest):\n'+'\n'.join(r['id']+': '+r['text'] for r in view['records'])+'\nQuestion: '+view['question']
        prompt=self.tok.apply_chat_template([{'role':'system','content':sys},{'role':'user','content':body}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.tok(prompt,return_tensors='pt').to(self.device)
        if self.device.startswith('cuda'):torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=64,do_sample=False,use_cache=True,pad_token_id=self.tok.eos_token_id)
        if self.device.startswith('cuda'):torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;ids=out[0,inputs['input_ids'].shape[1]:].tolist()
        text=self.tok.decode(ids,skip_special_tokens=True);selected,status=decode_choice(text,view['records'])
        eos=self.model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos]);eos.add(self.tok.eos_token_id)
        terminated=bool(ids and ids[-1] in eos)
        if not terminated:selected=None;status='incomplete'
        return {'ranked':[{'id':selected,'score':None}] if selected else [], 'selected':selected,'status':status,
                'raw_text':text,'token_ids':ids,'terminated_eos':terminated,'input_tokens':int(inputs['input_ids'].shape[1]),'query_seconds':elapsed}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=('bm25','ollama-embedding','e5','qwen'),required=True)
    ap.add_argument('--split',choices=('dev','eval'),required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--model-path',type=Path);ap.add_argument('--device',choices=('cpu','cuda','server'),default='cpu')
    ap.add_argument('--pilot',type=Path,help='Directory of the completed dev run, required for eval');args=ap.parse_args()
    if args.output.exists():raise SystemExit('Output exists; refusing to overwrite')
    if args.method in MODELS and not args.model_path:raise SystemExit('--model-path required; local files only')
    if args.method=='ollama-embedding' and args.device!='server':raise SystemExit('Ollama controls device; use --device server and record actual device separately')
    if args.method in MODELS and args.device=='server':raise SystemExit('Local Transformers requires cpu or cuda')
    cases=json.loads(DATA.read_text(encoding='utf-8'))
    modelpath=args.model_path.resolve() if args.model_path else None
    metadata={'method':args.method,'split':args.split,'data_sha256':sha(DATA),'protocol_sha256':sha(ROOT/'protocol.md'),
              'code_sha256':{p.name:sha(p) for p in (ROOT/'code').glob('*.py')},
              'model_path':str(modelpath) if modelpath else None,'model_files_sha256':snapshot(modelpath) if modelpath else {},
              'device':args.device,'python':platform.python_version(),'status':'running'}
    if args.method=='qwen':metadata['model_identity']=qwen_identity(metadata['model_files_sha256'])
    if args.method=='ollama-embedding':
        base=Path.home()/'.ollama/models';manifest=base/'manifests/registry.ollama.ai/library/qwen3-embedding/0.6b'
        blob=base/('blobs/sha256-'+OLLAMA_DIGEST)
        if not manifest.is_file() or not blob.is_file() or sha(blob)!=OLLAMA_DIGEST:raise ValueError('Expected local Ollama model or verified blob missing')
        entry=json.loads(manifest.read_text(encoding='utf-8'))
        if not any(x.get('digest')=='sha256:'+OLLAMA_DIGEST for x in entry.get('layers',[])):raise ValueError('Ollama manifest mismatch')
        tags=ollama_request('/api/tags');names=[m.get('name') for m in tags.get('models',[])]
        if OLLAMA_NAME not in names:raise ValueError('Expected local model is not listed by the running Ollama server')
        metadata['ollama_model']=OLLAMA_NAME;metadata['ollama_blob_sha256']=OLLAMA_DIGEST
        metadata['ollama_manifest_sha256']=sha(manifest);metadata['ollama_version']=ollama_request('/api/version').get('version')
    for name in ('torch','transformers'):
        try:metadata[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:metadata[name]=None
    if args.split=='eval':
        if args.pilot is None:raise SystemExit('Evaluation requires a completed dev pilot')
        previous=json.loads((args.pilot/'manifest.json').read_text(encoding='utf-8'))
        keys=('method','data_sha256','protocol_sha256','code_sha256','model_files_sha256','device','python','torch','transformers',
              'model_identity','ollama_model','ollama_blob_sha256','ollama_manifest_sha256','ollama_version')
        if previous.get('status')!='completed' or previous.get('split')!='dev' or any(previous.get(k)!=metadata.get(k) for k in keys):
            raise SystemExit('Pilot is incomplete or not identical to evaluation configuration')
        if previous.get('cases')!=sum(x['split']=='dev' for x in cases):raise SystemExit('Pilot case count mismatch')
        metadata['pilot_manifest_sha256']=sha(args.pilot/'manifest.json')
    args.output.mkdir(parents=True)
    (args.output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    backend=E5(modelpath,args.device) if args.method=='e5' else Qwen(modelpath,args.device) if args.method=='qwen' else OllamaEmbedding() if args.method=='ollama-embedding' else None
    output=[]
    for case in (x for x in cases if x['split']==args.split):
        view=blind(case)
        if args.method=='bm25':
            t=time.perf_counter();ranked=bm25(view['question'],view['records']);elapsed=time.perf_counter()-t
            selected=ranked[0]['id'] if ranked and ranked[0]['score']>0 else None
            if selected is None:ranked=[]
            result={'ranked':ranked,'selected':selected,'status':'selected' if selected else 'zero_score','query_seconds':elapsed}
        else:result=backend.search(view)
        result['case_id']=case['id'];output.append(result)
        path=args.output/(case['id']+'.json');path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    metadata['status']='completed';metadata['cases']=len(output)
    (args.output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print('complete:',len(output),'cases')

if __name__=='__main__':main()
