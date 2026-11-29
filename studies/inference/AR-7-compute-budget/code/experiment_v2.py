"""Time-ceiling comparison of recurrence with one or two ordinary attempts."""
import contextlib
import hashlib
import json
import re
import sys
import time
import traceback
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer
from recurrence import repeat_middle_layer

ROOT=Path(__file__).resolve().parents[1]
CONTRACT='\nGive your final numeric answer on the last line in exactly this format: ANSWER: <number>.'
FINAL=re.compile(r'(?:^|\n)ANSWER:[ \t]*(-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+))[ \t]*$')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def final_number(text,stop_reason):
    if stop_reason!='eos':return None
    match=FINAL.search(text)
    if not match:return None
    try:return str(Decimal(match.group(1).replace(',','')).normalize())
    except InvalidOperation:return None

def select_candidate(candidates):
    """No gold input: choose shortest complete valid candidate, then earliest on tie."""
    valid=[(x['output_tokens'],index) for index,x in enumerate(candidates) if final_number(x['text'],x['stop_reason']) is not None]
    return min(valid)[1] if valid else None

@torch.inference_mode()
def generate(model,inputs,tokenizer,p,seed,deadline):
    ids=inputs.clone();output=[];generator=torch.Generator(device='cpu').manual_seed(seed)
    eos=model.generation_config.eos_token_id;eos=set([eos] if isinstance(eos,int) else (eos or []));eos.add(tokenizer.eos_token_id)
    started=time.monotonic();stop='token_limit';forward_seconds=0.
    for _ in range(p['max_new_tokens']):
        if time.monotonic()>=deadline:stop='wall_budget';break
        t=time.perf_counter();scores=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        if not torch.isfinite(scores).all():raise ValueError('Nonfinite logits')
        if output:scores[torch.tensor(sorted(set(output)),dtype=torch.long,device=ids.device)]-=p['presence_penalty']
        values,indices=torch.topk(scores/p['temperature'],p['top_k']);probs=torch.softmax(values,dim=-1);cumulative=probs.cumsum(-1)
        probs=probs.masked_fill(cumulative-probs>=p['top_p'],0);probs/=probs.sum()
        token=int(indices[torch.multinomial(probs.cpu(),1,generator=generator)].item());output.append(token)
        ids=torch.cat((ids,torch.tensor([[token]],dtype=ids.dtype,device=ids.device)),dim=-1)
        torch.cuda.synchronize();forward_seconds+=time.perf_counter()-t
        if token in eos:stop='eos';break
    decoded=tokenizer.decode(output[:-1] if stop=='eos' else output,skip_special_tokens=False)
    return {'seed':seed,'token_ids':output,'text':decoded,'output_tokens':len(output),'stop_reason':stop,
            'generation_seconds':time.monotonic()-started,'step_seconds':forward_seconds}

def run_group(model,text_model,tokenizer,ids,p,case_index,seed_index,mode):
    if mode not in ('baseline','repeat','two_attempts'):raise ValueError('Unknown mode')
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic();deadline=start+p['wall_seconds_per_group']
    attempts=[];ctx=repeat_middle_layer(text_model,2) if mode=='repeat' else contextlib.nullcontext()
    with ctx:
        for attempt in range(2 if mode=='two_attempts' else 1):
            if time.monotonic()>=deadline:break
            seed=p['seed_base']+case_index*p['seed_case_stride']+seed_index*p['seed_rep_stride']+attempt*p['seed_attempt_stride']
            attempts.append(generate(model,ids,tokenizer,p,seed,deadline))
    selected=select_candidate(attempts)
    torch.cuda.synchronize();elapsed=time.monotonic()-start
    return {'mode':mode,'attempts':attempts,'selected_index':selected,
            'selected_answer':final_number(attempts[selected]['text'],attempts[selected]['stop_reason']) if selected is not None else None,
            'wall_seconds':elapsed,'ceiling_seconds':p['wall_seconds_per_group'],
            'budget_overrun_seconds':max(0.,elapsed-p['wall_seconds_per_group']),
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'input_tokens':int(ids.shape[1])}

def main(folder):
    p=json.loads((folder/'protocol.json').read_text(encoding='utf-8'));target=folder/'report.json'
    if target.exists():raise RuntimeError('Refusing to overwrite an existing report')
    report={'status':'running','groups':[],'completed_models':[]};started=time.monotonic()
    def save():
        tmp=folder/'report.json.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(target)
    save()
    try:
        for name,digest in p['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Source hash mismatch: '+name)
        data=json.loads((ROOT/'data/cases-v1.json').read_text(encoding='utf-8'));byid={x['id']:x for x in data['cases']}
        if len(byid)!=len(data['cases']):raise ValueError('Duplicate cases')
        cases=[byid[x] for x in p['case_ids']]
        if any(x['split']!=p['split'] for x in cases):raise ValueError('Wrong data split')
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        report['runtime']={'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)};save()
        for model_spec in p['models']:
            folder_path=ROOT.parent/'AR-7-layer-recurrence'/'models'/model_spec['directory'];weights=folder_path/model_spec['weights']
            if sha(weights)!=model_spec['sha256']:raise ValueError('Model hash mismatch')
            for relative,digest in model_spec['assets'].items():
                if sha(folder_path/relative)!=digest:raise ValueError('Model asset hash mismatch: '+relative)
            free,total=torch.cuda.mem_get_info()
            if free<model_spec['minimum_free_bytes']:raise RuntimeError('Insufficient free CUDA memory')
            tokenizer=AutoTokenizer.from_pretrained(folder_path,local_files_only=True,trust_remote_code=False)
            model=AutoModelForImageTextToText.from_pretrained(folder_path,local_files_only=True,trust_remote_code=False,
                dtype=torch.bfloat16,attn_implementation='eager').eval().requires_grad_(False).to('cuda')
            text_model=model.model.language_model;versions=[v._version for v in model.parameters()]
            # Untimed mechanical gate and warm-up for both modes on this exact model.
            check_a=torch.arange(32,device='cuda',dtype=torch.long).unsqueeze(0)+100
            check_b=check_a.clone();check_b[:,16:]+=101
            with torch.inference_mode():
                before=model(input_ids=check_a,use_cache=False).logits.float()
                with repeat_middle_layer(text_model,1):
                    once=model(input_ids=check_a,use_cache=False).logits.float()
                with repeat_middle_layer(text_model,2):
                    two=model(input_ids=check_a,use_cache=False).logits.float()
                    two_future=model(input_ids=check_b,use_cache=False).logits.float()
                restored=model(input_ids=check_a,use_cache=False).logits.float()
            torch.cuda.synchronize()
            checks={'one_pass_max_abs_diff':(before-once).abs().max().item(),
                    'restored_max_abs_diff':(before-restored).abs().max().item(),
                    'causal_prefix_max_abs_diff':(two[:,:16]-two_future[:,:16]).abs().max().item(),
                    'finite':bool(torch.isfinite(two).all())}
            report.setdefault('mechanical_checks',{})[model_spec['name']]=checks;save()
            if not checks['finite'] or any(checks[k]!=0 for k in ('one_pass_max_abs_diff','restored_max_abs_diff','causal_prefix_max_abs_diff')):
                raise ValueError('Mechanical check failed')
            del before,once,two,two_future,restored,check_a,check_b
            for case_index,case in enumerate(cases):
                prompt=tokenizer.apply_chat_template([{'role':'user','content':case['prompt']+CONTRACT}],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False);ids=tokenizer(prompt,return_tensors='pt').input_ids.to('cuda')
                for rep in range(p['seeds_per_case']):
                    order=p['modes'][(case_index+rep)%3:]+p['modes'][:(case_index+rep)%3]
                    for mode in order:
                        if time.monotonic()-started>=p['overall_wall_seconds']:raise TimeoutError('Overall experiment time exceeded')
                        row=run_group(model,text_model,tokenizer,ids,p,case_index,rep,mode)
                        row.update(model=model_spec['name'],case_id=case['id'],family=case['family'],seed_index=rep,
                                   gold=case['gold'],correct=row['selected_answer']==case['gold'])
                        report['groups'].append(row);save()
            if versions!=[v._version for v in model.parameters()] or sha(weights)!=model_spec['sha256']:
                raise ValueError('Model weights changed')
            report['completed_models'].append(model_spec['name']);save();del model,text_model,tokenizer;torch.cuda.empty_cache()
        expected=len(p['models'])*len(cases)*p['seeds_per_case']*len(p['modes'])
        if len(report['groups'])!=expected:raise ValueError('Missing groups')
        report.update(status='passed',weights_unchanged=True,wall_seconds=time.monotonic()-started);save()
    except Exception as e:
        report.update(status='failed',error=repr(e),traceback=traceback.format_exc());save();raise

if __name__=='__main__':main(Path(sys.argv[1]))
