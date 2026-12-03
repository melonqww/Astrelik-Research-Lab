"""One explicitly invoked run. Imports do not instantiate or invoke models."""
import argparse,gzip,hashlib,importlib.metadata,json,math,os,platform,time,traceback,urllib.request
from pathlib import Path
from core import blind,bm25,cosine,parse_choice
from prompts import messages,EMBED_INSTRUCTION

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/panels-v1.json'
EXPECTED_DATA='5113323bce79c0f980c55fea84995eedea5aa9f46c3edc616ebd278c0ef886c2'
MODEL='qwen3-embedding:0.6b'
BLOB='06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439'
QWEN={'Qwen3.5-0.8B':'04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696',
      'Qwen3.5-2B':'aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def snapshot(p):
    if not p.is_dir():raise ValueError('Model path must be a local directory')
    files=[x for x in p.rglob('*') if x.is_file() and x.suffix in ('.json','.safetensors','.bin','.txt','.model','.jinja')]
    if not files:raise ValueError('No model files found')
    return {x.relative_to(p).as_posix():sha(x) for x in sorted(files)}
def identity(files):
    matches=[k for k,v in QWEN.items() if v in files.values()]
    if len(matches)!=1:raise ValueError('Snapshot does not match frozen AR-9 weights')
    return matches[0]
def request(endpoint,payload=None):
    # Always loopback; never upload experiment inputs to a remote API.
    body=None if payload is None else json.dumps(payload).encode('utf-8')
    r=urllib.request.Request('http://127.0.0.1:11434'+endpoint,data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(r,timeout=120) as f:return json.loads(f.read())
def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,path)

def verify_result(case,result,method,folder):
    view=blind(case);records=view['records'];ids=[x['id'] for x in records];rank=result['ranked'];rankids=[x['id'] for x in rank]
    if result['case_id']!=case['id'] or len(set(rankids))!=len(rankids) or not set(rankids)<=set(ids):raise ValueError('Invalid pilot/output IDs')
    selected=result['selected']
    if selected is not None and (not rankids or selected!=rankids[0]):raise ValueError('Selection/ranking mismatch')
    if method=='bm25':
        expected=bm25(view['question'],records)
        if expected and expected[0]['score']==0:expected=[]
        if rank!=expected or selected!=(expected[0]['id'] if expected else None):raise ValueError('BM25 output mismatch')
    elif method=='embedding':
        path=folder/(case['id']+'.vectors.json.gz')
        if sha(path)!=result['vectors_sha256']:raise ValueError('Vector hash mismatch')
        vectors=json.loads(gzip.decompress(path.read_bytes()))
        if vectors['record_ids']!=ids or len(vectors['documents'])!=len(ids):raise ValueError('Vector dimensions mismatch')
        order=[{'id':r['id'],'order':r['order'],'score':cosine(v,vectors['query'])} for r,v in zip(records,vectors['documents'])]
        order.sort(key=lambda x:(-x['score'],x['order'],x['id']))
        expected=[{'id':x['id'],'score':x['score']} for x in order]
        if rank!=expected or selected!=(expected[0]['id'] if expected else None):raise ValueError('Embedding ranking mismatch')
    elif method=='qwen':
        output=result['token_ids'];text=result['raw_text']
        if not output or len(output)>64 or not 0<result['input_tokens']<=4096:raise ValueError('Invalid Qwen token counts')
        pred,status=parse_choice(text,records)
        if not result['terminated_eos']:pred=None;status='incomplete'
        if result['status']!=status or selected!=pred or rank!=([{'id':pred,'score':None}] if pred else []):raise ValueError('Qwen format mismatch')
    else:raise ValueError('Unknown method')

class QwenBackend:
    def __init__(self,path,device,min_free_mib):
        import torch
        from transformers import AutoTokenizer,AutoModelForImageTextToText
        self.torch=torch;self.device=device
        if device=='cuda':
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            free,_=torch.cuda.mem_get_info()
            if free<min_free_mib*1024*1024:raise RuntimeError('Insufficient free VRAM; stop and inspect')
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,attn_implementation='eager').eval().requires_grad_(False).to(device)
    def search(self,view,folder,case_id):
        t=self.torch
        prompt=self.tokenizer.apply_chat_template(messages(view),tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.tokenizer(prompt,return_tensors='pt').to(self.device);n=int(inputs['input_ids'].shape[1])
        if n>4096:raise ValueError('Input exceeds fixed 4096-token ceiling; no truncation')
        if self.device=='cuda':t.cuda.synchronize();t.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with t.inference_mode():output=self.model.generate(**inputs,max_new_tokens=64,max_time=90,do_sample=False,use_cache=True,pad_token_id=self.tokenizer.eos_token_id)
        if self.device=='cuda':t.cuda.synchronize()
        seconds=time.perf_counter()-start;ids=output[0,n:].tolist();text=self.tokenizer.decode(ids,skip_special_tokens=True)
        eos=self.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);eos.add(self.tokenizer.eos_token_id)
        terminated=bool(ids and ids[-1] in eos);selected,status=parse_choice(text,view['records'])
        if not terminated:selected=None;status='incomplete'
        return {'ranked':[{'id':selected,'score':None}] if selected else [],'selected':selected,'status':status,
                'raw_text':text,'token_ids':ids,'terminated_eos':terminated,'input_tokens':n,'query_seconds':seconds,
                'peak_allocated_bytes':int(t.cuda.max_memory_allocated()) if self.device=='cuda' else None}

class EmbedBackend:
    def search(self,view,folder,case_id):
        start=time.perf_counter();vectors=[];doc_tokens=0
        for i in range(0,len(view['records']),8):
            group=view['records'][i:i+8];reply=request('/api/embed',{'model':MODEL,'input':[r['text'] for r in group],'truncate':False,'options':{'num_ctx':32768}})
            chunk=reply['embeddings']
            if len(chunk)!=len(group):raise ValueError('Wrong embedding count')
            vectors.extend(chunk);doc_tokens+=reply.get('prompt_eval_count',0)
        index_seconds=time.perf_counter()-start;start=time.perf_counter()
        query=request('/api/embed',{'model':MODEL,'input':EMBED_INSTRUCTION+view['question'],'truncate':False,'options':{'num_ctx':32768}})
        if len(query['embeddings'])!=1:raise ValueError('Wrong query count')
        q=query['embeddings'][0];query_seconds=time.perf_counter()-start
        order=[{'id':r['id'],'order':r['order'],'score':cosine(v,q)} for r,v in zip(view['records'],vectors)]
        order.sort(key=lambda x:(-x['score'],x['order'],x['id']))
        blob=json.dumps({'record_ids':[r['id'] for r in view['records']],'documents':vectors,'query':q},separators=(',',':')).encode('utf-8')
        compressed=gzip.compress(blob,mtime=0);vpath=folder/(case_id+'.vectors.json.gz');vpath.write_bytes(compressed)
        return {'ranked':[{'id':x['id'],'score':x['score']} for x in order], 'selected':order[0]['id'] if order else None,
                'status':'selected' if order else 'abstained','index_seconds':index_seconds,'query_seconds':query_seconds,
                'document_prompt_tokens':doc_tokens,'query_prompt_tokens':query.get('prompt_eval_count'),
                'vector_dimension':len(q),'vectors_sha256':hashlib.sha256(compressed).hexdigest()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=('bm25','embedding','qwen'),required=True)
    p.add_argument('--split',choices=('dev','eval'),required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-path',type=Path);p.add_argument('--device',choices=('cpu','cuda','server'),default='cpu')
    p.add_argument('--min-free-mib',type=int,default=5500);p.add_argument('--pilot',type=Path);a=p.parse_args()
    if a.output.exists():raise SystemExit('Output exists; never overwrite a run')
    if a.method=='qwen' and (not a.model_path or a.device=='server'):raise SystemExit('Qwen requires local model path and cpu or cuda')
    if a.method=='embedding' and a.device!='server':raise SystemExit('Ollama controls device: use --device server')
    if sha(DATA)!=EXPECTED_DATA:raise ValueError('Prepared data differs; stop and version the dataset')
    data=json.loads(DATA.read_text(encoding='utf-8'));selected=[x for x in data if x['split']==a.split]
    meta={'status':'running','method':a.method,'split':a.split,'device':a.device,'min_free_mib':a.min_free_mib,
          'data_sha256':sha(DATA),'protocol_sha256':sha(ROOT/'protocol.md'),'code_sha256':{f.name:sha(f) for f in (ROOT/'code').glob('*.py')},
          'python':platform.python_version(),'model_path':str(a.model_path.resolve()) if a.model_path else None,
          'model_files_sha256':snapshot(a.model_path.resolve()) if a.model_path else {}}
    if a.method=='qwen':meta['model_identity']=identity(meta['model_files_sha256'])
    for n in ('torch','transformers'):
        try:meta[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:meta[n]=None
    if a.method=='embedding':
        base=Path.home()/'.ollama/models';mf=base/'manifests/registry.ollama.ai/library/qwen3-embedding/0.6b';blob=base/('blobs/sha256-'+BLOB)
        if not mf.is_file() or not blob.is_file() or sha(blob)!=BLOB:raise ValueError('Expected local embedding blob unavailable')
        doc=json.loads(mf.read_text(encoding='utf-8'))
        if not any(x.get('digest')=='sha256:'+BLOB for x in doc.get('layers',[])):raise ValueError('Model manifest mismatch')
        if MODEL not in [m.get('name') for m in request('/api/tags').get('models',[])]:raise ValueError('Expected model not available on local server')
        meta.update(ollama_model=MODEL,ollama_blob_sha256=BLOB,ollama_manifest_sha256=sha(mf),ollama_version=request('/api/version').get('version'))
    if a.split=='eval':
        if a.pilot is None:raise SystemExit('Evaluation requires a completed dev pilot')
        prior=json.loads((a.pilot/'manifest.json').read_text(encoding='utf-8'))
        keys=('method','device','min_free_mib','data_sha256','protocol_sha256','code_sha256','python','torch','transformers',
              'model_identity','model_files_sha256','ollama_model','ollama_blob_sha256','ollama_manifest_sha256','ollama_version')
        if prior.get('status')!='completed' or prior.get('split')!='dev' or prior.get('cases')!=18 or any(prior.get(k)!=meta.get(k) for k in keys):
            raise ValueError('Pilot differs or incomplete')
        for case in (x for x in data if x['split']=='dev'):
            verify_result(case,json.loads((a.pilot/(case['id']+'.json')).read_text(encoding='utf-8')),a.method,a.pilot)
        meta['pilot_manifest_sha256']=sha(a.pilot/'manifest.json')
    a.output.mkdir(parents=True);write_json(a.output/'manifest.json',meta)
    try:
        backend=QwenBackend(a.model_path.resolve(),a.device,a.min_free_mib) if a.method=='qwen' else EmbedBackend() if a.method=='embedding' else None
        for case in selected:
            view=blind(case)
            if a.method=='bm25':
                start=time.perf_counter();ranking=bm25(view['question'],view['records']);elapsed=time.perf_counter()-start
                choice=ranking[0]['id'] if ranking and ranking[0]['score']>0 else None
                result={'ranked':ranking if choice else [],'selected':choice,'status':'selected' if choice else 'zero_score','query_seconds':elapsed}
            else:result=backend.search(view,a.output,case['id'])
            result['case_id']=case['id'];verify_result(case,result,a.method,a.output);write_json(a.output/(case['id']+'.json'),result)
            print(a.method,a.split,case['id'],result['status'],flush=True)
        meta.update(status='completed',cases=len(selected));write_json(a.output/'manifest.json',meta)
    except Exception as exc:
        meta.update(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc());write_json(a.output/'manifest.json',meta)
        raise
if __name__=='__main__':main()
