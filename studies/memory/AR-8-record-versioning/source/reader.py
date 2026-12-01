"""Exploratory model answers from a single record selected by each memory policy."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from analyze import replay, read, POLICIES

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/dialogue-v3'
RUN=ROOT/'runs/dialogue-v3'
DESCRIPTIONS={'language':'preferred programming language','editor':'preferred text editor','drink':'preferred drink',
              'city':'home city','pet':'pet','transport':'preferred transport'}
SYSTEM='Answer the user question using only the memory record. Reply with only the value. If no record is available, reply UNKNOWN. Do not explain.'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):
    if p.exists():raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)

def main(name):
    if name not in ('Qwen3.5-0.8B','Qwen3.5-2B'):raise ValueError('unknown model')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    cases=[x for x in load(DATA/'cases.json') if x['split']=='eval']
    folder=ROOT.parent/'AR-7-layer-recurrence'/'models'/name
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(folder,local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='eager').eval().requires_grad_(False).to('cuda')
    out=RUN/name/'reader';out.mkdir(parents=True,exist_ok=True)
    manifest={'model':name,'reader_protocol_sha256':sha(DATA/'reader-protocol.json'),'cases_sha256':sha(DATA/'cases.json'),
              'extractor_manifest_sha256':sha(RUN/name/'eval/manifest.json'),'reader_code_sha256':sha(Path(__file__)),
              'weights':{x.name:sha(x) for x in folder.glob('*.safetensors')},'torch':torch.__version__,'gpu':torch.cuda.get_device_name()}
    if manifest['weights'] != load(RUN/name/'eval/manifest.json')['weights']:
        raise ValueError('Weights differ from extraction stage')
    path=out/'manifest.json'
    if path.exists():
        if load(path)!=manifest:raise ValueError('reader manifest mismatch')
    else:save(path,manifest)
    for case in cases:
        path=out/(case['id']+'.json')
        if path.exists():continue
        extract=load(RUN/name/'eval'/(case['id']+'.json'))
        facts=[m['parsed'] for m in extract['messages']];outputs=[]
        for policy in POLICIES:
            store=replay(facts,policy)
            for query in case['queries']:
                key=query['key'];value=read(store,key,policy)
                record=f'{key}: {value}' if value is not None else 'NO RECORD'
                question=f'What is my {DESCRIPTIONS[key]}?'
                user=f'Memory record: {record}\nQuestion: {question}'
                prompt=tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                inputs=tokenizer(prompt,return_tensors='pt').to('cuda');torch.cuda.synchronize();start=time.perf_counter()
                with torch.inference_mode():result=model.generate(**inputs,max_new_tokens=32,do_sample=False,use_cache=True,pad_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize();ids=result[0,inputs['input_ids'].shape[1]:].tolist()
                outputs.append({'policy':policy,'role':query['role'],'key':key,'record':record,'question':question,
                                'text':tokenizer.decode(ids,skip_special_tokens=True),'token_ids':ids,'seconds':time.perf_counter()-start})
        save(path,{'model':name,'case_id':case['id'],'extraction_sha256':sha(RUN/name/'eval'/(case['id']+'.json')),'outputs':outputs})
        print(name,'reader',case['id'],flush=True)
    print('reader complete',name,flush=True)
if __name__=='__main__':main(sys.argv[1])
