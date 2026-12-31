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
    assert src.size==(724,543)
    def resize(im,side):
        ratio=im.width/im.height
        target=math.sqrt(side**2*ratio)
        return im.resize((round(target/32)*32,round(target/ratio/32)*32))
    def clear():
        gc.collect()
        for i in range(len(dev)):torch.cuda.synchronize(i)
        torch.cuda.empty_cache()
    # Match the frozen white-box list edit path, including edit auto-resize before text.
    im=src.resize((1280,960),Image.Resampling.BICUBIC)
    pipeline=(native.vendor/'pipelines/qwen_image.py').read_bytes()
    assert sha(pipeline)=='9559248bb78eedd8230c8203c6874f475497e43bdf874792b8f6c743d36ad7db'
    tpl=ast.literal_eval(pipeline.decode().split('def encode_prompt_edit_multi(')[1].split('template =')[1].splitlines()[0].strip())
    measure=dict(edit_pixels=list(im.size),text_pixels=list(resize(im,384).size))
    def encode(text,proc,caption):
        ins=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(im,384)],padding=True,return_tensors='pt').to('cuda:0')
        measure.update(vision_grid=ins['image_grid_thw'].tolist(),vision_tensor=list(ins['pixel_values'].shape))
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
        measure.update(edit_shape=list(edit.shape))
        controls=[]
        noise_shape=list(z.shape)
        def fingerprint(v):
            return sha(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        assert edit.shape==z.shape
        import torch.nn.functional as F
        origin=edit.float()
        H,W=origin.shape[-2:]
        y,x=torch.meshgrid((torch.arange(H,device=z.device)+.5)*543/H,(torch.arange(W,device=z.device)+.5)*724/W,indexing='ij')
        def sample(a,b):
            return F.grid_sample(origin,torch.stack([a/362-1,b/271.5-1],-1)[None],mode='bicubic',padding_mode='border',align_corners=False)
        def soft(a,w=4.5):
            return (a/w+.5).clamp(0,1)
        def panes(x,y):
            outer=(x-362).abs()
            side=302+.012*y
            return soft(y-16)*soft(279-y)*soft(outer-9.4+.005*y)*soft((outer-side).abs()-21+.017*y)
        win=panes(x,y)
        ang=math.radians(30-20)
        c,s=math.cos(ang),math.sin(ang)
        th=math.radians(5)
        f=365.
        u=(x-362)*c-(y-162)*s
        v=(x-362)*s+(y-162)*c
        den=math.cos(th)+math.sin(th)*v/f
        a=362+u/den
        b=162+(v*math.cos(th)-f*math.sin(th))/den
        # Reflect unseen slivers, interpolate across missing columns from the original latent.
        a=724-(724-a.abs()).abs()
        b=24+(b-24).abs()
        b=267-(b-267).abs()
        aa=a.clamp(4,720)
        remap=sample(aa,b)
        for left,right in [(30,89),(345,379),(635,694)]:
            alpha=((aa-left)/(right-left)).clamp(0,1)
            cross=sample(torch.full_like(aa,left),b)*(1-alpha)+sample(torch.full_like(aa,right),b)*alpha
            remap=torch.lerp(remap,cross,soft(torch.minimum(aa-left,right-aa),3))
        anchor=torch.lerp(origin,remap,win)
        # Same screen rotation in each attitude sphere, preserving the bezels and tapes.
        for cx,cy,w,h,drop in [(241.5,438.5,34,36,6.3),(482.5,438.5,34,36,6.3),(362,414.5,13,14,2.55)]:
            dx=x-cx
            dy=y-cy
            fx=(c*dx-s*dy).clamp(-w+1,w-1)
            fy=(s*dx+c*dy-drop).clamp(-h+2,h-2)
            inside=soft(w-dx.abs(),3)*soft(h-dy.abs(),3)
            anchor=torch.lerp(anchor,sample(cx+fx,cy+fy),inside)
        measure.update(projected_condition=fingerprint(anchor),optical_f=f)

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
            coord=float(t0.item())/1000
            if not 0<coord<1.01:raise ValueError('time')
            start=time.monotonic()
            before=fingerprint(p)
            retain=0.96*min(1,max(0,(coord-0.30)/0.49))
            p=torch.lerp(p.float(),(z.float()-anchor)/coord,retain).to(DT)
            after=fingerprint(p)
            controls.append(dict(step=n+1,kind='prediction',sigma=coord,before=before,after=after,seconds=time.monotonic()-start,retain=retain))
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

    return dict(noise_shape=noise_shape,encoder=measure,controls=controls,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
