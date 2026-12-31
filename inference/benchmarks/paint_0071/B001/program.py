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
        # All geometry and regression below operate at the VAE's latent sites.
        # Use orientation-matched vectors from this input, since rotating
        # the lattice alone would leave within-token edge directions wrong.
        assert edit.shape == z.shape
        def geometry_guide(ref):
            field=ref[0].permute(1,2,0).float()
            Y,X=torch.meshgrid(torch.arange(120,device=z.device,dtype=torch.float32)+.5,
                               torch.arange(160,device=z.device,dtype=torch.float32)+.5,indexing='ij')
            P=torch.stack((X,Y),dim=-1)
            pivot=P.new_tensor([859.5,341.0])/8
            a=math.radians(246)
            c,s=math.cos(a),math.sin(a)
            inv=P.new_tensor([[c,-s],[s,c]])
            def dist(p):
                # Measurements of the four arcs and straight joins in source units / 8.
                u,v=p.unbind(-1)
                def arc(h,k,r):
                    return ((u-h/8).square()+(v-k/8).square()).sqrt()-r/8
                def bridge(l,t,r,b):
                    return torch.maximum(torch.maximum(l/8-u,u-r/8),torch.maximum(t/8-v,v-b/8))
                return torch.stack([arc(859.35,409.65,68.85),arc(928.15,478.55,68.9),
                                    arc(756.05,513.0,34.45),arc(773.6,444.45,38.55),
                                    bridge(773.6,409.65,928.15,479.0),
                                    bridge(756.05,478.55,928.15,547.45)],-1).amin(-1)
            def pull(t):
                return (t-pivot)@inv+pivot
            old,new=dist(P),dist(pull(P))
            bank=(old<6.5)
            region=((old<4.8)|(new<3.15)) & (X<138.5)
            # Describe a local tangent and curvature at a latent site in output axes.
            offsets=P.new_tensor([[0.,0.],[.68,0],[-.68,0],[0,.68],[0,-.68],
                                  [1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.],
                                  [1.65,0],[-1.65,0],[0,1.65],[0,-1.65]])
            weight=P.new_tensor([2.4,1,1,1,1,.5,.5,.5,.5,.32,.32,.32,.32])
            def descriptor(t):
                return torch.tanh(dist(t)/.83)*weight
            A=descriptor(P[bank].unsqueeze(1)+offsets)
            B=descriptor(pull(P[region].unsqueeze(1)+offsets))
            values=field[bank]
            # Weighted local linear estimate of the 16-dimensional VAE vector.
            out=[]
            for b in B.split(256):
                dd,idx=torch.cdist(b,A).topk(24,largest=False)
                delta=A[idx]-b[:,None,:]
                scale=dd[:,6:7].clamp_min(.24)
                prior=torch.exp(-.85*(dd/scale).square()).clamp_min(.003)
                G=delta@delta.transpose(1,2)+torch.diag_embed(.034/prior)
                w=torch.linalg.solve(G,torch.ones_like(dd).unsqueeze(-1))
                w=w/w.sum(1,keepdim=True)
                out.append((values[idx]*w).sum(1))
            guide=field.clone()
            guide[region]=torch.cat(out)
            return guide.permute(2,0,1).unsqueeze(0).contiguous()
        guide=geometry_guide(edit)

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
            # Blend the CFG and geometry velocities before the one scheduled update.
            if n>=3:
                sigma=float(t0.item())/1000.
                gain=min(.96,(n-2)*.12)
                direction=(z.float()-guide)/sigma
                p=torch.lerp(p.float(),direction,gain).to(DT)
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
