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
        # Single-track estimation and latent guidance. Decoder output is read-only.
        def guide(h, vae):
            import torch.nn.functional as F
            start=time.monotonic()
            raw=torch.from_numpy(np.asarray(src).copy()).to(h.device).permute(2,0,1)
            # Original source, full native resolution. No changes to image content.
            ref=vae.encode((raw.to(DT)*(2/255)-1).unsqueeze(0),tiled=False)
            pred=vae.decode(h,tiled=False)
            avg=F.avg_pool2d(pred.float(),8,8)[0]
            confidence=torch.minimum(avg[0],avg[1])-avg[2]
            ids=F.avg_pool2d(confidence[None,None],5,1,2).flatten().topk(480).indices
            flat=h[0].float().flatten(1).index_select(1,ids).mean(1)[None,:,None,None]
            del avg,pred,confidence
            # The supplied percentages refer to the original square, offset by 160.
            yy=torch.arange(120,device=h.device)[:,None]*8+4
            xx=torch.arange(160,device=h.device)[None,:]*8+4
            cx,cy=160+960*.9152,960*.4129
            radius=960*math.hypot(.9152-.0591,.4129-.5449)
            dist=torch.hypot(xx-cx,yy-cy)
            area=((radius-dist)/8+.5).clamp(0,1)*(xx<1120)
            ink=(raw.amin(0)<238)
            occupied=F.avg_pool2d(ink[None,None].float(),8,8)
            mix=area*(1-occupied)
            base=ref.float().lerp(flat,mix)
            u=base.clone()
            # Native-scale, overlapping decoder windows for the gradient of one
            # latent. No local diffusion, no image targets rendered or encoded.
            def loss_fn(values,y0,y1,x0,x1):
                rows=torch.arange(y0,y1,device=h.device)[:,None]+.5
                cols=torch.arange(x0,x1,device=h.device)[None,:]+.5
                d=torch.hypot(cols-cx,rows-cy)
                fg=ink[y0:y1,x0:x1]
                choose=(d<radius)&(cols<1120)&~fg
                red,green,blue=values.unbind(0)
                paint=(F.relu(1.035-red).square()+F.relu(1.035-green).square()
                       +F.relu(blue+1.035).square())
                same=(values-raw[:,y0:y1,x0:x1].float().div(127.5).sub(1)).square().sum(0)
                return (paint*choose).sum()+(same*(~choose)*(1+fg.float()*.5)).sum()
            def gradients(u):
                g=torch.zeros_like(u)
                for y0,y1 in ((0,40),(40,80),(80,120)):
                    for x0,x1 in ((0,40),(40,80),(80,120),(120,160)):
                        a,b=max(0,y0-5),min(120,y1+5)
                        c,d=max(0,x0-5),min(160,x1+5)
                        with torch.inference_mode(False),torch.enable_grad():
                            var=u[:,:,a:b,c:d].clone().requires_grad_(True)
                            dec=vae.decode(var.to(DT),tiled=False)
                            if not dec.requires_grad:return None
                            val=dec[0,:,8*(y0-a):8*(y1-a),8*(x0-c):8*(x1-c)].float()
                            obj=loss_fn(val,8*y0,8*y1,8*x0,8*x1)
                            grad=torch.autograd.grad(obj,var)[0]
                        g[:,:,a:b,c:d]+=grad
                        del dec,var,val,grad,obj
                return g
            m,v=torch.zeros_like(u),torch.zeros_like(u)
            count=0
            for k in range(48):
                g=gradients(u)
                if g is None or not torch.isfinite(g).all().item():break
                g=g+.012*(u-base)
                m.lerp_(g,.15)
                v.lerp_(g.square(),.05)
                rate=.082*(.10+.90*math.cos(k/48*math.pi/2)**2)
                u=u-rate*(m/(1-.85**(k+1)))/((v/(1-.95**(k+1))).sqrt()+.018)
                count+=1
            torch.cuda.synchronize()
            cost=dict(iterations=count,guideSeconds=time.monotonic()-start,
                      extraEncodes=1,extraDecodes=1+12*count+int(count==0),
                      decoderBackwards=12*count,guideStep=27)
            return u.to(DT),cost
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
                # Approximate the guided velocity using the refined prior from
                # step 27. The final scheduler update and VAE are unchanged.
                p=p*.08+velocity*.92
            z=scheduler.step(p,t0,z)
            if n==26:
                sigma=float(scheduler.timesteps[27])/1000
                clean=z-sigma*p
                guider=native.newnet('vae').cuda()
                tuned,guidance=guide(clean,guider)
                del guider
                velocity=(clean+p-tuned).to(DT)
                z=(tuned+sigma*velocity).to(z.dtype)
                del tuned,clean
                clear()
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
    return dict(**guidance,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
