import os,gc,time,ast,hashlib,math
NOISE='c4c16a5d9410c2c97dc443d6ad3761487266c618ada3fb7c799ba89fda96bd76'
def sha(b):return hashlib.sha256(b).hexdigest()
def generate(source,j,target,event):
    dev=[0,1]
    import torch,numpy as np,models_native as native
    from engine.flow_match import FlowMatchScheduler
    from engine.model_fn import model_fn_qwen_image as _model_impl
    from PIL import Image
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.device_count()==len(dev)
    for i in range(len(dev)):
        assert torch.cuda.get_device_capability(i)==(8,6)
        pass
    torch.cuda.set_device(0);torch.manual_seed(1216);torch.cuda.manual_seed_all(1216)
    assert torch.cuda.is_bf16_supported()
    DT=torch.bfloat16
    src=Image.open(source).convert('RGB')
    assert src.size==(1280,960)
    def resize(im,side):
        ratio=im.width/im.height
        target=math.sqrt(side**2*ratio)
        return im.resize((round(target/32)*32,round(target/ratio/32)*32))
    def clear():
        gc.collect()
        for i in range(len(dev)):torch.cuda.synchronize(i)
        torch.cuda.empty_cache()
    # Match the frozen white-box list edit path, including edit auto-resize before text.
    im=src
    pipeline=(native.vendor/'pipelines/qwen_image.py').read_bytes()
    assert sha(pipeline)=='9559248bb78eedd8230c8203c6874f475497e43bdf874792b8f6c743d36ad7db'
    tpl=ast.literal_eval(pipeline.decode().split('def encode_prompt_edit_multi(')[1].split('template =')[1].splitlines()[0].strip())
    def encode(text,proc,caption):
        ins=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(im,384)],padding=True,return_tensors='pt').to('cuda:0')
        features=text(**{k:ins[k] for k in ('input_ids','attention_mask','pixel_values','image_grid_thw')},output_hidden_states=True,use_cache=False)[-1]
        return features[ins['attention_mask'].bool()][64:].unsqueeze(0).contiguous().clone().to(DT)
    def move(x,device):
        if torch.is_tensor(x):return x.to(device)
        if type(x)==tuple:return tuple(move(v,device) for v in x)
        if type(x)==list:return [move(v,device) for v in x]
        if type(x)==dict:return {k:move(v,device) for k,v in x.items()}
        return x
    # Transport v2. No layer, scheduler or arithmetic changes.
    def peer_plan(net):
        return tuple(isinstance(b,Peer) for b in net.transformer_blocks)
    route_state={'fast':False,'shared':{},'crossings':0,'fallback':0}
    def model_fn_qwen_image(*args,**kw):
        # External callbacks, hooks or nonstandard inter-layer computations
        # receive the original primary-device activations at every layer.
        blocks=kw.get('dit',None)
        contiguous=(not args and blocks is not None and not torch.is_grad_enabled()
          and kw.get('blockwise_controlnet_conditioning') is None
          and kw.get('hidden_transport_callback') is None
          and not kw.get('use_gradient_checkpointing') and not kw.get('use_gradient_checkpointing_offload')
          and not torch.nn.modules.module._global_forward_hooks and not torch.nn.modules.module._global_forward_pre_hooks)
        if contiguous:
            group=blocks.transformer_blocks
            contiguous=not any(b._forward_hooks or b._forward_pre_hooks for b in group)
            if contiguous:
                mask=peer_plan(blocks)
                for i,b in enumerate(group):
                    if mask[i]:b.end=(i+1==len(mask) or not mask[i+1])
        route_state['fast']=contiguous
        route_state['shared'].clear()
        if not contiguous:route_state['fallback']+=1
        try:return _model_impl(*args,**kw)
        finally:
            route_state['fast']=False
            route_state['shared'].clear()
    class Peer(torch.nn.Module):
        def __init__(self,b,end=True):
            super().__init__()
            self.block=b;self.end=end
        def forward(self,*args,**kw):
            fast=route_state['fast']
            with torch.cuda.device(1):
                if fast:
                    cache=route_state['shared']
                    for key in ('temb','image_rotary_emb','attention_mask','modulate_index'):
                        if key not in kw:continue
                        v=kw[key]
                        if key not in cache or cache[key][0] is not v:
                            cache[key]=(v,move(v,'cuda:1'))
                        kw[key]=cache[key][1]
                y=self.block(*move(args,'cuda:1'),**move(kw,'cuda:1'))
                if not fast or self.end:
                    route_state['crossings']+=1
                    return move(y,'cuda:0')
                return y
    class Route(torch.nn.Module):
        def __init__(self,block):
            super().__init__()
            object.__setattr__(self,'original',block)
            if hasattr(block,'attention_type'):self.attention_type=block.attention_type
        def __getattr__(self,k):
            try:return super().__getattr__(k)
            except AttributeError:return getattr(self.original,k)
        def forward(self,*args,**kw):
            b=self.original
            state={k:v.to('cuda:0',non_blocking=True) for k,v in (*b.named_parameters(),*b.named_buffers())}
            return torch.func.functional_call(b,state,args,kw,strict=True)
    cap=int(os.environ['SL60_CAP_MIB'])*1048576
    def place(blocks,workspace):
        count=0
        for i,b in enumerate(blocks):
            size=sum(x.nbytes for x in (*b.parameters(),*b.buffers()))
            space=min(cap-torch.cuda.memory_reserved(0),torch.cuda.mem_get_info(0)[0])
            if size+workspace<space:
                b.cuda()
                count+=1
            else:blocks[i]=Route(b)
        return count
    def guide(clean,anchor,vae):
        # Only the current latent is optimized. No image is synthesized as a target.
        import inspect
        vae.requires_grad_(False)
        input_rgb=torch.as_tensor(np.array(src),device='cuda',dtype=torch.float32)
        codes=torch.tensor([[31,119,180],[255,127,14],[44,160,44],[214,39,40]],device='cuda')
        goals=torch.tensor([[44,62,80],[93,109,126],[127,140,141],[149,165,166]],device='cuda')
        ids=((input_rgb[:,:,None,:]-codes).square().sum(-1)).argmin(-1)
        label=torch.where(input_rgb.amax(-1)-input_rgb.amin(-1)>55,ids,4)
        assert clean.shape==anchor.shape
        var=anchor.float().lerp(clean.float(),0.025)
        first=torch.zeros_like(var)
        second=torch.zeros_like(var)
        count=0
        bw=0
        offload=False
        started=time.monotonic()
        def blocks(length,width,shift):
            ends=[0]+list(range(width-shift,length,width))+[length]
            if len(ends)>2 and ends[-1]-ends[-2]<width//3:del ends[-2]
            for a,b in zip(ends,ends[1:]):
                yield a,b,max(0,a-5),min(length,b+5)
        def measure(yy,xx):
            nonlocal count,bw
            a,b,top,bot=yy
            c,d,left,right=xx
            sample=var[:,:,top:bot,left:right].to(DT).detach().requires_grad_()
            data=input_rgb[a*8:b*8,c*8:d*8].reshape(-1,3)
            classes=label[a*8:b*8,c*8:d*8].reshape(-1)
            points=[torch.nonzero(classes==h).flatten() for h in range(5)]
            with torch.enable_grad():
                out=vae.decode(sample,tiled=False)
                count+=1
                if not out.requires_grad and hasattr(vae.decode,'__wrapped__'):
                    out=inspect.unwrap(vae.decode)(vae,sample,tiled=False)
                    count+=1
                if not out.requires_grad:
                    return None,None
                obs=out[0,:,(a-top)*8:(b-top)*8,(c-left)*8:(d-left)*8].flatten(1).t().float()
                loss=0.
                for h,idx in enumerate(points):
                    if not idx.numel():continue
                    values=obs.index_select(0,idx)
                    if h==4:
                        original=data.index_select(0,idx)
                        err=values.clamp(-1,1)-(original/127.5-1)
                        loss=loss+1.25*err.square().sum()
                    else:
                        err=values-((goals[h].float()+0.48)/127.5-1)
                        loss=loss+err.square().sum()+0.4*idx.numel()*err.mean(0).square().sum()
                grad=torch.autograd.grad(loss,sample)[0]
                bw+=1
            return grad.float(),loss.detach()
        import contextlib
        rounds=j['iterations']
        for it in range(rounds):
            total=torch.zeros((),device='cuda')
            update=torch.zeros_like(var)
            for yy in blocks(120,40,[0,15,24,8][it%4]):
                for xx in blocks(160,40,[0,24,8,15][it%4]):
                    a,b,top,bot=yy
                    c,d,left,right=xx
                    try:
                        with (torch.autograd.graph.save_on_cpu() if offload else contextlib.nullcontext()):
                            g,val=measure(yy,xx)
                    except torch.cuda.OutOfMemoryError:
                        offload=True
                        g=False
                    if g is False:
                        clear()
                        with torch.autograd.graph.save_on_cpu():
                            g,val=measure(yy,xx)
                    if g is None:
                        return var,dict(iterations=it,decodes=count,backwards=bw,no_grad=True)
                    total+=val
                    update[:,:,top:bot,left:right]+=g
            first.mul_(0.85).add_(update,alpha=0.15)
            second.mul_(0.97).addcmul_(update,update,value=0.03)
            lr=0.004+0.108*0.5*(1+math.cos(math.pi*it/(rounds-1)))
            lr*=math.sqrt(1-0.97**(it+1))/(1-0.85**(it+1))
            var.addcdiv_(first,second.sqrt().add_(0.0001),value=-lr)
            if it%8==0 or it==rounds-1:
                event('latent-control',iteration=it+1,loss=total.item(),blocks=count,offload=offload)
        torch.cuda.synchronize()
        return var,dict(iterations=rounds,decodes=count,backwards=bw,offload=offload,seconds=time.monotonic()-started,loss=total.item())

    with torch.no_grad():
        z=torch.randn((1,16,120,160),generator=torch.Generator(device='cpu').manual_seed(1216),dtype=DT)
        assert sha(z.view(torch.uint8).numpy().tobytes())==NOISE
        z=z.cuda()
        event('encode',shape=im.size,noise=NOISE)
        vae=native.newnet('vae').cuda()
        x=torch.tensor(np.array(im),device='cuda',dtype=DT)*(2/255)-1
        edit=vae.encode(x.permute(2,0,1).unsqueeze(0),tiled=False)
        del x,vae
        clear()
        event('text')
        text=native.newnet('text')
        layers=text.model.language_model.layers
        text.model.language_model.layers=torch.nn.ModuleList()
        text.model.cuda()
        text.model.language_model.layers=layers
        nt=place(layers,3400*1048576)
        event('text-ready',resident=nt,capMiB=cap//1048576)
        del layers
        proc=native.processor()
        pos=encode(text,proc,j['prompt'])
        neg=encode(text,proc,j['negative_prompt']) if j['cfg_scale']!=1 else None
        del text,proc
        clear()
        event('load')
        net=native.newnet('dit')
        for name,child in net.named_children():
            if name!='transformer_blocks':child.cuda()
        group=net.transformer_blocks
        assert len(group)==60
        resident=0
        for i,b in enumerate(group):
            d=1 if len(dev)>1 and i>=28 else 0
            room=min(int(os.environ['SL60_CAP_'+str(d)])*1048576-torch.cuda.memory_reserved(d),torch.cuda.mem_get_info(d)[0])
            if i in native.bank or room>sum(x.nbytes for x in b.parameters())+((4480 if d==0 else 2112)*1048576):
                native.pin(b,i,'cuda:'+str(d))
                if d:group[i]=Peer(b)
                resident+=1
            else:group[i]=Route(b)
        del b
        event('resident',layers=resident,capMiB=cap//1048576,transport='segment2',peerLayers=sum(peer_plan(net)))
        scheduler=FlowMatchScheduler('Qwen-Image')
        scheduler.set_timesteps(28,denoising_strength=1.0,dynamic_shift_len=4800,exponential_shift_mu=None)
        assert len(scheduler.timesteps)==28
        def forward(p):
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[edit],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            p=forward(pos)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(neg)
                p=q+j['cfg_scale']*(p-q)
            if n==27:
                del group,net
                clear()
                vae=native.newnet('vae').cuda()
                sigma=float(t0.item())/1000.
                estimate,control=guide(z.float()-sigma*p.float(),edit,vae)
                z=(estimate+sigma*p.float()).to(DT)
            z=scheduler.step(p,t0,z)
            if not torch.isfinite(z).all().item():raise ValueError('nonfinite')
            for i in dev:torch.cuda.synchronize(i)
            times.append(time.monotonic()-tick)
            event('step',step=n+1,seconds=times[-1])
        clear()
        event('decode')
        decoded=vae.decode(z,tiled=False)
        assert tuple(decoded.shape)==(1,3,960,1280) and torch.isfinite(decoded).all().item()
        rgb=((decoded.mean(0).permute(1,2,0)+1)*127.5).clip(0,255).to('cpu',dtype=torch.uint8).numpy()
        Image.fromarray(rgb).save(target,format='PNG')
    return dict(control=control,transport='segment2',peerReturns=route_state['crossings'],compatForwards=route_state['fallback'],resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
