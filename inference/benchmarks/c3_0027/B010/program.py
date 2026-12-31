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
        # Current trajectory only. Controls are weights over 120x160 VAE cells.
        assert edit.shape==z.shape
        eps=z.clone()
        Y,X=torch.meshgrid(torch.arange(120,device=z.device,dtype=torch.float32)+0.5,torch.arange(160,device=z.device,dtype=torch.float32)+0.5,indexing='ij')
        def ramp(d,w=0.85):
            return (0.5+d/w).clamp(0,1)
        def zone(x0,y0,x1,y1,w=1.2):
            return ramp(X-x0,w)*ramp(x1-X,w)*ramp(Y-y0,w)*ramp(y1-Y,w)
        # Background, letterbox, side windows, neutral hardware and wheel interiors
        bg=zone(143,9,161,55,1.8).maximum(zone(128,8,161,30,1.5))
        ytrim=89.5-0.00077*(X-12)**2-0.005*X
        rubber=ramp(1.07-(Y-ytrim).abs(),0.85)*ramp(79.7-X)
        keep=torch.stack([bg,rubber,zone(0,100,40,104,1),ramp(5.7-Y,0.65),ramp(Y-113.9,0.6)]).amax(0)
        pipes=zone(-1,97,6,101,0.8).maximum(zone(24,98,29,101,0.7))
        keep=keep.maximum(pipes)
        # Preserve the upper left roof edge and unobstructed views through glass
        corner=zone(-1,5,24,16)*ramp(23.28-0.75*X-Y,0.75)
        mirror=zone(124.7,21,129,27.5,1.0)
        keep=keep.maximum(corner).maximum(mirror)
        u=X+0.46*(Y-10)
        gap=zone(21,14,62,30,1.9)*torch.stack([ramp((u-c).abs()-4.25,1.7) for c in (27.3,42,57.5)]).amin(0)
        keep=keep.maximum(gap*0.64)
        vcenter=34.2+0.0043*(X-30)**2
        vents=ramp(2.4-(Y-vcenter).abs(),1.4)*zone(5,30,61,42,1.2)
        capzone=zone(125.1,31.35,129.8,33.8,0.9)
        surround=zone(124.8,30,131,34.2,0.9)
        vents=vents.maximum(zone(118,30,124,38,1.6)*0.6)
        light=edit[:,:,2:5,50:100].float().mean((2,3),keepdim=True)
        metal=edit[:,:,21:28,132:145].float().mean((2,3),keepdim=True)
        base=edit.float()
        letters=zone(14.5,70.3,29,74.1,0.86)
        base=base.lerp(0.66*light+0.34*metal,letters[None,None])
        keep=keep.maximum(letters*0.86)
        def guide(z,n,t0):
            if not n:return z
            sigma=float(t0)/1000.
            own=base.lerp(eps.float(),sigma)
            strength=0.38+0.61*(n/27)**2
            # Match the spatial detail in the vent row without forcing its local mean.
            diff=own-z.float()
            low=torch.nn.functional.avg_pool2d(diff,(5,11),stride=1,padding=(2,5))
            color=diff[:,:,42:50,12:48].mean((2,3),keepdim=True)
            local=own-color*capzone[None,None]
            z=z.float().lerp(local,(surround*strength*0.62*min(1,max(0,(26-n)/6)))[None,None])
            own=own-low
            hold=vents*0.62*min(1,max(0,(26-n)/6))
            z=z.float().lerp(own,(hold*strength)[None,None])
            own=base.lerp(eps.float(),sigma)
            hold=keep
            return z.float().lerp(own,(hold*strength)[None,None]).to(DT)
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            z=guide(z,n,t0)
            p=forward(pos)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(neg)
                p=q+j['cfg_scale']*(p-q)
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
    return dict(resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
