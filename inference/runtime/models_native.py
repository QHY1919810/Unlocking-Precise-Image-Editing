"""Frozen loader from the experiment runtime. Paths are supplied by replay.py."""
from pathlib import Path
import torch,json,os,hashlib,time,sys,gc,importlib.util
from torch import nn
from PIL import Image
from accelerate import init_empty_weights
from safetensors.torch import load_file
from engine.qwen_image_text_encoder import QwenImageTextEncoder
from engine.qwen_image_vae import QwenImageVAE
from engine.qwen_image_dit import QwenImageDiT
from engine.model_fn import model_fn_qwen_image
from engine.flow_match import FlowMatchScheduler
from transformers import Qwen2VLProcessor
model = Path(os.environ["COE_WEIGHTS"])
vendor = Path(os.environ["COE_DIFFSYNTH"])
DT=torch.bfloat16
def converter():
    f=vendor/'utils/state_dict_converters/qwen_image_text_encoder.py'
    spec=importlib.util.spec_from_file_location('text_conversion',str(f)); m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.QwenImageTextEncoderStateDictConverter
from functools import lru_cache
bank={}
loads={}
@lru_cache(None)
def read_cpu(group):
    loads[group]=loads.get(group,0)+1
    parts={'text':'Qwen-Image/text_encoder','dit':'Qwen-Image-Edit-2511/transformer','vae':'Qwen-Image/vae'}
    need={'text':4,'dit':5,'vae':1}
    files=sorted((model/parts[group]).glob('*.safetensors'))
    if len(files)!=need[group]: raise ValueError('incomplete '+group)
    data={}
    for f in files:
        raw=load_file(str(f),device='cpu')
        if any(x.dtype!=DT for x in raw.values()):raise ValueError('dtype change')
        if group=='text':raw=converter()(raw)
        if set(data)&set(raw):raise ValueError('duplicate tensor')
        data.update(raw)
    return data
def newnet(group):
    with init_empty_weights(include_buffers=False):
        if group=='text':net=QwenImageTextEncoder()
        elif group=='vae':net=QwenImageVAE()
        else:net=QwenImageDiT()
    net.eval()
    net.load_state_dict(read_cpu(group),strict=True,assign=True)
    net.requires_grad_(False)
    if any(p.is_meta or p.dtype!=DT for p in net.parameters()):raise ValueError('weight binding mismatch')
    return net
def processor():
    proc=Qwen2VLProcessor.from_pretrained(str(model/'Qwen-Image-Edit/processor'),local_files_only=True,use_fast=False)
    return proc

def pin(block,index,device):
    if index not in bank:
        block.to(device)
        bank[index]=dict(block.state_dict())
    else:
        block.load_state_dict(bank[index],strict=True,assign=True)
        block.to(device)
    block.requires_grad_(False)
def usage():
    return dict(loads=dict(loads),gpuLayers=len(bank),weightBytes=sum(v.nbytes for a in bank.values() for v in a.values()))
