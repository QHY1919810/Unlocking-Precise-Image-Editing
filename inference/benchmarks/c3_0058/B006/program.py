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
    im=resize(src,1024)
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
        full=torch.tensor(np.array(src),device='cuda',dtype=DT)*(2/255)-1
        orig=vae.encode(full.permute(2,0,1).unsqueeze(0),tiled=False)
        assert orig.shape==z.shape
        eps=z.float().clone()
        event('source-latent',extra_encode=1)
        del full,x,vae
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
        birdtext=encode(text,proc,j['bird'])
        detail=encode(text,proc,j['detail'])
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
        # RA01-24R: operate only on native-grid latents.
        import torch.nn.functional as F
        Y,X=torch.meshgrid(torch.arange(120,device=z.device)*8.+4,torch.arange(160,device=z.device)*8.+4,indexing='ij')
        def ramp(d,w=10):
            return (.5+d/w).clamp(0,1)
        def rect(a,b,c,d,w=10):
            return ramp(torch.minimum(torch.minimum(X-a,c-X),torch.minimum(Y-b,d-Y)),w)
        def oval(cx,cy,u,v,w=10):
            return ramp((1-(((X-cx)/u)**2+((Y-cy)/v)**2).sqrt())*min(u,v),w)
        def union(*args):
            return torch.stack(args).amax(0)
        inside=rect(-50,120,1320,840,6)
        arch=ramp(Y-250-.00127*(X-559)**2-.000000003*(X-559)**4,20)
        tower=union((1-arch)*ramp(650-Y,16)*ramp(X-136-.04*(Y-120),14),
                    rect(440,212,469,658),rect(512,150,555,678),rect(730,136,779,659),
                    ramp(X-918-.27*(Y-186),14)*ramp(647-Y,18)*ramp(1275+.245*(Y-650)-X,16),
                    ramp(X-830-.94*(Y-155),16)*ramp(425-Y,12))*inside
        tower=tower*(1-oval(169,357,15,14))*(1-rect(975,649,1280,715,10))
        person=union(oval(452,741,51,37,14),oval(420,784,30,51,14),oval(477,789,34,53,14),oval(457,782,53,36,16))
        bird=union(rect(666,700,773,817,12),oval(721,720,62,88,15),oval(695,675,42,44,16))
        balloons=union(rect(555,251,729,447,12),oval(839,407,57,82,20))
        focus=union(person,bird,balloons)*inside
        keep=1-union(tower,focus)

        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            p=forward(pos)
            if n<28:
                pb=forward(birdtext if n<11 else detail)
                p=torch.lerp(p,pb,bird[None,None].to(p.dtype))
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(neg)
                p=q+j['cfg_scale']*(p-q)
            z=scheduler.step(p,t0,z)
            if n<=26:
                sigma=float(scheduler.timesteps[n+1])/1000
                ref=sigma*eps+(1-sigma)*orig.float()
                strength=.22 if n<15 else (.31 if n<26 else .97)
                gate=keep*strength + tower*(1-focus)*(.001 if n<26 else .055)
                if n>=7:
                    # Allow the elbows to join the original sleeves.
                    gate=gate*(1-union(oval(503,820,25,45,12),oval(425,823,20,40,12))*inside)
                if n>=15:
                    sky=rect(559,359,610,414,8)
                    wire=rect(654,817,800,840,14)
                    gate=union(gate,sky*.94,wire*(.19 if n<26 else .86))
                if n>=12:
                    neighbor=rect(766,719,818,794,10)
                    gate=union(gate,neighbor*.90)
                if n>=24:
                    fence=union(rect(662,786,801,794,6),rect(730,795,740,840,8),rect(671,788,683,840,8))
                    gate=union(gate,fence*(.11 if n<26 else .42))
                z=torch.lerp(z.float(),ref,gate[None,None]).to(z.dtype)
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
                forwards=28+len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
