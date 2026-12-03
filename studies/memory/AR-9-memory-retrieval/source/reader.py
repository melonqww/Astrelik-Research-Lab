"""Optional model reader on an already saved retrieval run; not run during preparation."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path
from core import blind
from run import sha,snapshot,qwen_identity

ROOT=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--retrieval',type=Path,required=True)
    ap.add_argument('--model-path',type=Path,required=True);ap.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise SystemExit('Output exists; refusing overwrite')
    data=ROOT/'data/scenarios-v1.json';manifest=load(a.retrieval/'manifest.json')
    if manifest['status']!='completed' or manifest['data_sha256']!=sha(data) or manifest['protocol_sha256']!=sha(ROOT/'protocol.md'):raise ValueError('Unverified retrieval run')
    for name,digest in manifest['code_sha256'].items():
        if sha(ROOT/'code'/name)!=digest:raise ValueError('Code changed since retrieval')
    cases=[c for c in load(data) if c['split']==manifest['split']]
    if len(cases)!=manifest['cases']:raise ValueError('Incomplete retrieval')
    modelpath=a.model_path.resolve();weights=snapshot(modelpath)
    if qwen_identity(weights)!='Qwen3.5-2B':raise ValueError('Frozen protocol specifies Qwen3.5-2B as reader')
    metadata={'status':'running','retrieval_manifest_sha256':sha(a.retrieval/'manifest.json'),
              'retrieval_result_sha256':{c['id']:sha(a.retrieval/(c['id']+'.json')) for c in cases},
              'model_path':str(modelpath),'model_files_sha256':weights,'device':a.device,
              'protocol_sha256':sha(ROOT/'protocol.md'),'data_sha256':sha(data),
              'code_sha256':{p.name:sha(p) for p in (ROOT/'code').glob('*.py')},'python':platform.python_version()}
    for name in ('torch','transformers'):
        try:metadata[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:metadata[name]=None
    a.output.mkdir(parents=True);(a.output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    import torch
    from transformers import AutoTokenizer,AutoModelForImageTextToText
    tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(modelpath,local_files_only=True,trust_remote_code=False,
          dtype=torch.bfloat16,attn_implementation='eager').eval().requires_grad_(False).to(a.device)
    for c in cases:
        view=blind(c);retrieved=load(a.retrieval/(c['id']+'.json'))
        if retrieved['case_id']!=c['id']:raise ValueError('Wrong case')
        selected=retrieved['selected'];matches=[r for r in view['records'] if r['id']==selected]
        if selected is not None and len(matches)!=1:raise ValueError('Unknown retrieved ID')
        memory=matches[0]['text'] if matches else 'NO RECORD'
        system='Answer using only the memory record. If it does not contain the answer, reply UNKNOWN. Reply with a short answer only.'
        user='Memory record: '+memory+'\nQuestion: '+view['question']
        prompt=tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tok(prompt,return_tensors='pt').to(a.device)
        if a.device=='cuda':torch.cuda.synchronize()
        t=time.perf_counter()
        with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=64,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
        if a.device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-t;ids=output[0,inputs['input_ids'].shape[1]:].tolist()
        eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);eos.add(tok.eos_token_id)
        row={'case_id':c['id'],'selected':selected,'record':memory,'question':view['question'],
             'text':tok.decode(ids,skip_special_tokens=True),'token_ids':ids,'terminated_eos':bool(ids and ids[-1] in eos),
             'input_tokens':int(inputs['input_ids'].shape[1]),'seconds':elapsed}
        (a.output/(c['id']+'.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    metadata['status']='completed';metadata['cases']=len(cases)
    (a.output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print('reader complete:',len(cases),'cases')
if __name__=='__main__':main()
