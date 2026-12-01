"""Frozen extraction experiment; each completed dialogue is saved atomically."""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data/dialogue-v3'
RUN = ROOT/'runs/dialogue-v3'
KEYS = ('language','editor','drink','city','pet','transport')
INSTRUCTION = ('Extract exactly one fact from the user message. Output exactly one line in the form key: value. '
 'Allowed keys: language, editor, drink, city, pet, transport. '
 'The keys refer to: language=programming language, editor=text editor, drink=beverage, city=home city, pet=animal, transport=vehicle. Use the exact value as written; do not add explanation or punctuation. Example: My pet is hamster. -> pet: hamster')
PATTERN = re.compile(r'^(language|editor|drink|city|pet|transport)\s*[:=]\s*([^\n=:]+)$')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path): return json.loads(path.read_text(encoding='utf-8'))
def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def parse(text):
    m=PATTERN.fullmatch(text.strip())
    if not m or not m.group(2).strip(): return None
    return {'key':m.group(1),'value':m.group(2).strip()}

def main(model_name, split):
    if model_name not in ('Qwen3.5-0.8B','Qwen3.5-2B') or split not in ('dev','eval'): raise ValueError('Bad run')
    p=load(DATA/'protocol.json'); cases=load(DATA/'cases.json')
    if sha(DATA/'cases.json') != p['data_sha256']: raise ValueError('Frozen data changed')
    if split=='eval':
        for name in p['models']:
            gate=load(RUN/name/'dev-gate.json')
            if gate.get('passed') is not True or gate.get('protocol_sha256') != sha(DATA/'protocol.json'): raise ValueError('Dev gate absent or invalid')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    folder=ROOT.parent/'AR-7-layer-recurrence'/'models'/model_name
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(folder,local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='eager').eval().requires_grad_(False).to('cuda')
    out=RUN/model_name/split
    out.mkdir(parents=True,exist_ok=True)
    meta=out/'manifest.json'
    expected={'model':model_name,'split':split,'protocol_sha256':sha(DATA/'protocol.json'),'cases_sha256':sha(DATA/'cases.json'),
              'code_sha256':sha(Path(__file__)),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
              'weights':{x.name:sha(x) for x in folder.glob('*.safetensors')},'generation':p['generation']}
    if meta.exists():
        if load(meta)!=expected: raise RuntimeError('Cannot resume: manifest changed')
    else: save(meta,expected)
    for case in [c for c in cases if c['split']==split]:
        path=out/(case['id']+'.json')
        if path.exists(): continue
        results=[]
        for message in case['messages']:
            prompt=tok.apply_chat_template([{'role':'system','content':INSTRUCTION},{'role':'user','content':message}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs=tok(prompt,return_tensors='pt').to('cuda')
            torch.cuda.synchronize(); start=time.perf_counter()
            with torch.inference_mode():
                generated=model.generate(**inputs,max_new_tokens=96,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
            ids=generated[0,inputs['input_ids'].shape[1]:].tolist()
            text=tok.decode(ids,skip_special_tokens=True)
            results.append({'message':message,'text':text,'token_ids':ids,'parsed':parse(text),'seconds':elapsed})
        save(path,{'case_id':case['id'],'model':model_name,'split':split,'messages':results})
        print(model_name,split,case['id'],[x['parsed'] for x in results],flush=True)
    selected=[c for c in cases if c['split']==split]
    if split=='dev':
        rows=[load(out/(c['id']+'.json')) for c in selected]
        passed=all(len(x['messages'])==3 and all(m['token_ids'] and m['seconds']>=0 for m in x['messages']) for x in rows)
        gate=RUN/model_name/'dev-gate.json'
        if not gate.exists():save(gate,{'passed':passed,'protocol_sha256':sha(DATA/'protocol.json'),'cases':len(rows)})
        if not passed:raise ValueError('Dev mechanics failed')
    print('complete',model_name,split,flush=True)

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
