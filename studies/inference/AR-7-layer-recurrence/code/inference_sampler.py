"""Sampling function from the original GPU pilot; local inference requires PyTorch."""
import time
import torch

@torch.inference_mode()
def sample(model,inputs,tok,p,seed,deadline):
    ids=inputs.clone();output=[];generator=torch.Generator(device='cpu').manual_seed(seed)
    eos=model.generation_config.eos_token_id
    eos=set([eos] if isinstance(eos,int) else (eos or []));eos.add(tok.eos_token_id)
    times=[];stop='token_limit';started=time.perf_counter()
    for _ in range(p['max_new_tokens']):
        if time.monotonic()>=deadline:raise TimeoutError('Generation or overall pilot deadline reached')
        t=time.perf_counter()
        scores=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        if not torch.isfinite(scores).all():raise ValueError('Nonfinite logits')
        if output:scores[torch.tensor(sorted(set(output)),dtype=torch.long,device=ids.device)]-=p['presence_penalty']
        values,indices=torch.topk(scores/p['temperature'],p['top_k'])
        probs=torch.softmax(values,dim=-1);cumulative=probs.cumsum(-1)
        probs=probs.masked_fill(cumulative-probs>=p['top_p'],0);probs/=probs.sum()
        token=int(indices[torch.multinomial(probs.cpu(),1,generator=generator)].item())
        output.append(token);ids=torch.cat((ids,torch.tensor([[token]],dtype=ids.dtype,device=ids.device)),dim=-1)
        torch.cuda.synchronize();times.append(time.perf_counter()-t)
        if token in eos:stop='eos';break
    payload=output[:-1] if stop=='eos' else output
    return dict(token_ids=output,text=tok.decode(payload,skip_special_tokens=False),stop_reason=stop,
        output_tokens=len(output),forward_calls=len(times),generation_seconds=time.perf_counter()-started,
        prefill_seconds=times[0] if times else 0,decode_seconds=sum(times[1:]),seed=seed)
