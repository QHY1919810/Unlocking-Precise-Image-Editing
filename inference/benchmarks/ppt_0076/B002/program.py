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
    with torch.no_grad():
        z=torch.randn((1,16,120,160),generator=torch.Generator(device='cpu').manual_seed(1216),dtype=DT)
        assert sha(z.view(torch.uint8).numpy().tobytes())==NOISE
        z=z.cuda()
        event('encode',shape=im.size,noise=NOISE)
        vae=native.newnet('vae').cuda()
        x=torch.tensor(np.array(im),device='cuda',dtype=DT)*(2/255)-1
        edit=vae.encode(x.permute(2,0,1).unsqueeze(0),tiled=False)
        original=x.permute(2,0,1).unsqueeze(0)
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
        def guide(current, clean, vae, source_values):
            # All trainable state belongs to a single full-resolution latent.
            # Decoder windows are read-only evaluations of that same state.
            import torch.nn.functional as F
            start=time.monotonic()
            stats=dict(decodes=0,backwards=0,extraEncodes=0,samples=[],tiles=0)
            boxes=[(6,56,20,34),(56,106,20,34),(8,54,58,80)]
            for top,bot in [(35,57),(57,80),(80,101)]:
                for left,right in [(54,81),(81,106),(106,133),(133,160)]:
                    boxes.append((left,right,top,bot))
            # Luminance and chroma constraints, evaluated by scalar statistics.
            strips=[]
            for l in [471,871]:
                r=l+360
                strips.extend([(l,r,327,332),(l,r,762,767),(l,l+5,332,762),(r-5,r,332,762)])
            def energy(view,x0,y0):
                h,w=view.shape[-2:]
                original=source_values[...,y0:y0+h,x0:x0+w]
                score=F.mse_loss(view,original,reduction='sum')
                for a,b,c,d in strips:
                    x1=max(0,a-x0); x2=min(w,b-x0)
                    y1=max(0,c-y0); y2=min(h,d-y0)
                    if x1>=x2 or y1>=y2:continue
                    area=view[...,y1:y2,x1:x2]
                    score=score-F.mse_loss(area,original[...,y1:y2,x1:x2],reduction='sum')
                    var,avg=torch.var_mean(area,dim=(0,2,3),correction=0)
                    chroma=sum((avg[ch]-((v+0.5)/127.5-1))**2 for ch,v in enumerate((39,176,97)))
                    score=score+1.25*(x2-x1)*(y2-y1)*(var.sum()+chroma)
                # Emphasize local reconstruction outliers in text without changing image values.
                for l,r,t,b in [(80,812,192,242),(96,407,490,606),(496,808,490,606),(896,1200,490,606)]:
                    x1=max(0,l-x0); x2=min(w,r-x0)
                    y1=max(0,t-y0); y2=min(h,b-y0)
                    if x1<x2 and y1<y2:
                        err=torch.dist(view[...,y1:y2,x1:x2],original[...,y1:y2,x1:x2],p=4)
                        score=score+0.55*err.pow(4)
                return score
            with torch.inference_mode(False), torch.enable_grad():
                source_values=source_values.detach().float().clone()
                base=clean.detach().float().clone()
                prior=current.detach().float().clone()
                # Start from the guided prediction near the two requested card perimeters.
                yy=torch.arange(120,device=base.device)[:,None]+0.5
                xx=torch.arange(160,device=base.device)[None,:]+0.5
                weight=torch.zeros_like(base[:,:1])
                # Taper the latent descent inside the evaluated areas; no spill into unobserved context.
                def inside(l,r,t,b):
                    d=torch.minimum(torch.minimum(xx-l,r-xx),torch.minimum(yy-t,b-yy))
                    return ((d-1.0)/2.0).clamp(0,1)
                support=torch.maximum(inside(6,106,20,34),inside(8,54,58,80))
                support=torch.maximum(support,inside(54,164,35,101))
                edge=torch.zeros_like(weight)
                for cx in (651/8,1051/8):
                    distance=torch.maximum((xx-cx).abs()-22.2,(yy-547/8).abs()-27.2)
                    edge=torch.maximum(edge,((3-distance.abs())/1.8).clamp(0,1))
                    weight=torch.maximum(weight,(1-distance.abs()/2.1).clamp(min=0)*0.75)
                step_scale=support*(0.37+0.63*edge)
                latent=base.lerp(prior,weight).requires_grad_(True)
                m=torch.zeros_like(latent); v=torch.zeros_like(latent)
                def measure(l,r,t,b):
                    x=max(0,l-6); y=max(0,t-6)
                    window=latent[...,y:b+6,x:r+6].to(DT).contiguous()
                    rgb_read=vae.decode(window,tiled=False)
                    region=rgb_read[...,(t-y)*8:(b-y)*8,(l-x)*8:(r-x)*8].float()
                    value=energy(region,l*8,t*8)
                    stats['decodes']+=1
                    if not value.requires_grad:raise RuntimeError('No decoder derivative')
                    g,=torch.autograd.grad(value,latent)
                    stats['backwards']+=1
                    return value.detach(),g
                count=148
                for step in range(1,count+1):
                    grad=torch.zeros_like(latent)
                    loss=grad.new_zeros(())
                    pending=list(boxes)
                    while pending:
                        box=pending.pop(0)
                        try:
                            cost,dg=measure(*box)
                        except torch.cuda.OutOfMemoryError:
                            l,r,t,b=box
                            if max(r-l,b-t)<14:raise
                            if r-l>b-t:
                                k=(l+r)//2
                                splits=[(l,k,t,b),(k,r,t,b)]
                            else:
                                k=(t+b)//2
                                splits=[(l,r,t,k),(l,r,k,b)]
                            boxes.remove(box)
                            boxes.extend(splits)
                            pending.extend(splits)
                            stats['splits']=stats.get('splits',0)+1
                            continue
                        except RuntimeError as exc:
                            stats.update(derivativeIssue=str(exc)[:200],seconds=time.monotonic()-start)
                            return latent.detach(),stats
                        grad.add_(dg)
                        loss.add_(cost)
                    with torch.no_grad():
                        # Reduced movement away from the requested contours in existing text.
                        grad.add_(latent-base,alpha=0.006)
                        m.mul_(0.87).add_(grad,alpha=0.13)
                        v.mul_(0.98).addcmul_(grad,grad,value=0.02)
                        rate=0.002+0.083*(0.5+0.5*math.cos(math.pi*(step-1)/count))
                        delta=m/(v.sqrt()+0.00025)
                        latent.add_(delta*step_scale,alpha=-rate*math.sqrt(1-0.98**step)/(1-0.87**step))
                        if step in (1,10,30,60,count):
                            stats['samples'].append([step,float(loss.item())])
                result=latent.detach()
            stats.update(tiles=len(boxes),iterations=count,seconds=time.monotonic()-start)
            return result,stats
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
                # Compute the clean estimate for the final CFG velocity before scheduling.
                sigma=float(scheduler.sigmas[n]) if hasattr(scheduler,"sigmas") else float(t0)/1000
                estimate=z.float()-sigma*p.float()
                clear()
                observer=native.newnet('vae').cuda()
                guided,diagnostics=guide(estimate,edit,observer,original)
                del observer
                clear()
                p=((z.float()-guided)/sigma).to(DT)
            z=scheduler.step(p,t0,z)
            if not torch.isfinite(z).all().item():raise ValueError('nonfinite')
            for i in dev:torch.cuda.synchronize(i)
            times.append(time.monotonic()-tick)
            event('step',step=n+1,seconds=times[-1])
        del group,net
        clear()
        event('decode')
        vae=native.newnet('vae').cuda()
        decoded=vae.decode(z,tiled=False)
        assert tuple(decoded.shape)==(1,3,960,1280) and torch.isfinite(decoded).all().item()
        rgb=((decoded.mean(0).permute(1,2,0)+1)*127.5).clip(0,255).to('cpu',dtype=torch.uint8).numpy()
        Image.fromarray(rgb).save(target,format='PNG')
    return dict(latentGuide=diagnostics,transport='segment2',peerReturns=route_state['crossings'],compatForwards=route_state['fallback'],resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
