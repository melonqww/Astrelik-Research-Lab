"""Experimental local Transformers backend for compatible Qwen3.5 snapshots.

This backend does not support Ollama/GGUF, cached inference, multimodal inputs,
training, or concurrent requests against one model instance.
"""
from contextlib import contextmanager,nullcontext
from pathlib import Path
import json
from recurrence import repeat_middle_layer

def inspect_snapshot(folder):
    folder=Path(folder)
    config_path=folder/'config.json'
    if not config_path.is_file():raise ValueError('Expected local Hugging Face snapshot with config.json, not an Ollama GGUF blob')
    config=json.loads(config_path.read_text(encoding='utf-8'))
    text=config.get('text_config',{})
    if config.get('model_type')!='qwen3_5' or text.get('num_hidden_layers')!=24:
        raise ValueError('Expected Qwen3.5 with 24 text layers')
    types=text.get('layer_types',[])
    if len(types)!=24 or types[12]!='linear_attention':raise ValueError('Layer12 must be linear attention')
    index=folder/'model.safetensors.index.json'
    if index.is_file():
        mapping=json.loads(index.read_text(encoding='utf-8')).get('weight_map',{})
        if not mapping:raise ValueError('Empty Safetensors weight map')
        names=set(mapping.values())
    elif (folder/'model.safetensors').is_file():names={'model.safetensors'}
    else:raise ValueError('Safetensors weights are required')
    if any(Path(n).name!=n or not (folder/n).is_file() for n in names):raise ValueError('Missing or unsafe shard names')
    return dict(model_type='qwen3_5',layers=24,hidden_size=text.get('hidden_size'),shards=sorted(names))

class Qwen35Backend:
    def __init__(self,model,tokenizer,device,info):
        self.model,self.tokenizer,self.device,self.info=model,tokenizer,device,info
    @classmethod
    def load(cls,folder,*,device='cuda'):
        import torch
        from transformers import AutoTokenizer,AutoModelForImageTextToText
        info=inspect_snapshot(folder)
        if device not in ('cpu','cuda'):raise ValueError('Only cpu and cuda supported')
        if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
        model=AutoModelForImageTextToText.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,attn_implementation='eager').eval().requires_grad_(False).to(device)
        return cls(model,tok,device,info)
    @contextmanager
    def mode(self,passes):
        if type(passes) is not int or passes not in (1,2):raise ValueError('Only one or two layer applications supported')
        ctx=repeat_middle_layer(self.model.model.language_model,2) if passes==2 else nullcontext()
        with ctx:yield
    def logits(self,input_ids,*,passes=1):
        import torch
        if input_ids.ndim!=2 or input_ids.shape[0]!=1:raise ValueError('Only one unpadded text sequence is supported')
        with self.mode(passes),torch.inference_mode():
            return self.model(input_ids=input_ids.to(self.device),use_cache=False,logits_to_keep=1).logits
