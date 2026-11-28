"""Sampling under a layer-token-position proxy ceiling; not a FLOP counter."""
import time
import torch

@torch.inference_mode()
def sample_proxy(model, inputs, tokenizer, protocol, seed, deadline, *, passes):
    if passes not in (1,2):
        raise ValueError('passes must be one or two')
    ids=inputs.clone();output=[];generator=torch.Generator(device='cpu').manual_seed(seed)
    eos=model.generation_config.eos_token_id
    eos=set([eos] if isinstance(eos,int) else (eos or []));eos.add(tokenizer.eos_token_id)
    reference=protocol['reference_repeat_tokens'];initial_length=ids.shape[1]
    ceiling=25*(reference*initial_length+reference*(reference-1)//2)
    spent=0;stop='token_limit';times=[];started=time.perf_counter()
    for _ in range(protocol['max_new_tokens']):
        if time.monotonic()>=deadline:
            raise TimeoutError('Generation or overall deadline exceeded')
        current_cost=(23+passes)*ids.shape[1]
        if spent+current_cost > ceiling:
            stop='proxy_budget';break
        t=time.perf_counter()
        scores=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite logits')
        spent+=current_cost
        if output:scores[torch.tensor(sorted(set(output)),dtype=torch.long,device=ids.device)]-=protocol['presence_penalty']
        values,indices=torch.topk(scores/protocol['temperature'],protocol['top_k'])
        probs=torch.softmax(values,dim=-1);cumulative=probs.cumsum(-1)
        probs=probs.masked_fill(cumulative-probs>=protocol['top_p'],0);probs/=probs.sum()
        token=int(indices[torch.multinomial(probs.cpu(),1,generator=generator)].item())
        output.append(token);ids=torch.cat((ids,torch.tensor([[token]],dtype=ids.dtype,device=ids.device)),dim=-1)
        torch.cuda.synchronize();times.append(time.perf_counter()-t)
        if token in eos:
            stop='eos';break
    payload=output[:-1] if stop=='eos' else output
    return {'token_ids':output,'text':tokenizer.decode(payload,skip_special_tokens=False),'stop_reason':stop,
            'output_tokens':len(output),'forward_calls':len(times),'generation_seconds':time.perf_counter()-started,
            'prefill_seconds':times[0] if times else 0,'decode_seconds':sum(times[1:]),'seed':seed,
            'proxy_spent_layer_token_positions':spent,'proxy_ceiling_layer_token_positions':ceiling,
            'input_tokens':initial_length}
