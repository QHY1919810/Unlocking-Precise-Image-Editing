import os,gc,time,ast,hashlib,math
NOISE='c4c16a5d9410c2c97dc443d6ad3761487266c618ada3fb7c799ba89fda96bd76'
def sha(b):return hashlib.sha256(b).hexdigest()
def generate(source,j,target,event):
    dev=[0]
    import torch,numpy as np,models_native as native
    from engine.flow_match import FlowMatchScheduler
    from engine.model_fn import model_fn_qwen_image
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
        # Condition control on this sample's native-scale VAE features.
        # No image synthesis in RGB space. Decode is used for a scalar
        # objective only, with gradients taken solely w.r.t. the condition.
        start_control=time.monotonic()
        base=edit.clone()
        cond=edit.clone()
        assert tuple(cond.shape[-2:])==(120,160)
        cyan=base[...,52:60,72:80].float().mean((-2,-1),keepdim=True)
        cond[...,62:114,89:137]=cyan.to(DT)
        # Each diagnostic decode covers a window of the same latent grid.
        # The symbol indices and swatch statistics come from read-only source.
        controls=[]
        def tint(y,x,cy,cx,swatch_y):
            a=base[...,y:y+40,x:x+40].float()
            palette=base[...,swatch_y//8-1:swatch_y//8+2,27:30].float().mean((-2,-1),keepdim=True)
            region=im_raw[y*8:(y+40)*8,x*8:(x+40)*8]
            indices=((region.float()-im_raw[cy,cx].float()).abs().amax(-1)<8).flatten().nonzero().flatten()
            rest=((region.float()-im_raw[cy,cx].float()).abs().amax(-1)>=8).flatten().nonzero().flatten()
            weights=torch.bincount((indices//320//8)*40+(indices%320//8),minlength=1600).view(40,40).float()/64
            init=torch.lerp(a,palette,weights.pow(1.4))
            ref=region.flatten(0,1).index_select(0,rest).float()/127.5-1
            color=im_raw[swatch_y,226].float()/127.5-1
            log=dict(decodes=0,backwards=0,active=len(indices))
            with torch.enable_grad():
                u=init.clone().requires_grad_(True)
                avg=torch.zeros_like(u)
                sq=torch.zeros_like(u)
                for k in range(72):
                    obs=vae.decode(u.to(DT),tiled=False)
                    log['decodes']+=1
                    if not obs.requires_grad:
                        log['grad_available']=False
                        break
                    rows=obs[0].flatten(1).t().float()
                    d1=rows.index_select(0,indices)-color
                    d2=rows.index_select(0,rest)-ref
                    loss=(d1.square().add(.0004).sqrt().sum()+d2.square().add(.0004).sqrt().sum())/(320*320*3)
                    loss=loss+.00035*(u-init).square().mean()
                    if k in (0,23,47,71):log['loss'+str(k)]=float(loss.detach())
                    grad,=torch.autograd.grad(loss,u)
                    log['backwards']+=1
                    with torch.no_grad():
                        avg.mul_(.86).add_(grad,alpha=.14)
                        sq.mul_(.97).addcmul_(grad,grad,value=.03)
                        rate=.073*(.055+.945*math.cos(math.pi*.5*k/72)**2)
                        rate*=math.sqrt(1-.97**(k+1))/(1-.86**(k+1))
                        u.addcdiv_(avg,sq.sqrt().add_(1.e-9),value=-rate)
            # Taper changes at the outer limits of the latent window.
            dist=torch.arange(40,device=a.device)
            taper=torch.minimum(dist,39-dist).float().div(4).clamp(0,1)
            cond[...,y:y+40,x:x+40]=torch.lerp(a,u.detach(),taper[:,None]*taper[None,:]).to(DT)
            controls.append(log)
        im_raw=torch.as_tensor(np.asarray(im).copy(),device='cuda')
        tint(4,89,187,867,212)
        tint(23,32,346,394,533)
        del im_raw,base
        torch.cuda.synchronize()
        control_seconds=time.monotonic()-start_control
        event('condition',seconds=control_seconds,windows=controls)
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
        class Peer(torch.nn.Module):
            def __init__(self,b):
                super().__init__()
                self.block=b
            def forward(self,*args,**kw):
                with torch.cuda.device(1):
                    return move(self.block(*move(args,'cuda:1'),**move(kw,'cuda:1')),'cuda:0')
        for i,b in enumerate(group):
            d=1 if len(dev)>1 and i>=30 else 0
            room=min(int(os.environ['SL60_CAP_'+str(d)])*1048576-torch.cuda.memory_reserved(d),torch.cuda.mem_get_info(d)[0])
            if i in native.bank or room>sum(x.nbytes for x in b.parameters())+((7300 if d==0 else 2900)*1048576):
                native.pin(b,i,'cuda:'+str(d))
                if d:group[i]=Peer(b)
                resident+=1
            else:group[i]=Route(b)
        del b
        event('resident',layers=resident,capMiB=cap//1048576)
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
            # Guide the joint CFG velocity toward the edited condition
            # before each of the 28 original updates; no post-step writes.
            sigma=float(t0)/1000.
            strength=.42+.565*(n/27.)**1.6
            desired=(z.float()-cond.float())/max(sigma,1.e-5)
            p=torch.lerp(p.float(),desired,strength).to(DT)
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
    return dict(conditions=controls,controlSec=control_seconds,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
