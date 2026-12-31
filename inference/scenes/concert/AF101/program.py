import os,gc,time,ast,hashlib,math
NOISE='c4c16a5d9410c2c97dc443d6ad3761487266c618ada3fb7c799ba89fda96bd76'
def sha(b):return hashlib.sha256(b).hexdigest()
def generate(source,j,target,event):
    dev=[0,1]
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
    im=resize(src,1024)
    pipeline=(native.vendor/'pipelines/qwen_image.py').read_bytes()
    assert sha(pipeline)=='9559248bb78eedd8230c8203c6874f475497e43bdf874792b8f6c743d36ad7db'
    tpl=ast.literal_eval(pipeline.decode().split('def encode_prompt_edit_multi(')[1].split('template =')[1].splitlines()[0].strip())
    spans=[]
    def encode(text,proc,caption):
        ins=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(im,384)],padding=True,return_tensors='pt').to('cuda:0')
        features=text(**{k:ins[k] for k in ('input_ids','attention_mask','pixel_values','image_grid_thw')},output_hidden_states=True,use_cache=False)[-1]
        rep=features[ins['attention_mask'].bool()][64:].unsqueeze(0).contiguous().clone().to(DT)
        if caption==j['prompt']:
            ids=ins['input_ids'][ins['attention_mask'].bool()][64:]
            start=int(ids.eq(proc.tokenizer.convert_tokens_to_ids('<|vision_end|>')).nonzero()[-1].item())+1
            left=start+len(proc.tokenizer.encode(caption[:caption.index('音乐厅')],add_special_tokens=False))
            right=start+len(proc.tokenizer.encode(caption[:caption.index('玻璃')],add_special_tokens=False))
            spans.append([left,right,proc.tokenizer.decode(ids[left:right].tolist())])
            rep=torch.cat((rep[:,:right],rep[:,left:right].repeat(1,2,1),rep[:,right:]),1)
        return rep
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
        del x
        torch.cuda.synchronize()
        aux_start=time.monotonic()
        aligned=src.resize((1280,960),Image.Resampling.LANCZOS)
        raw=torch.tensor(np.array(aligned),device='cuda',dtype=DT)*(2/255)-1
        glyph=vae.encode(raw.permute(2,0,1).unsqueeze(0),tiled=False).reshape_as(z)
        torch.cuda.synchronize()
        aux_sec=time.monotonic()-aux_start
        del raw,aligned,vae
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
        press=encode(text,proc,j['press'])
        avoid=encode(text,proc,j['avoid'])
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
            def __init__(self,b,end):
                super().__init__()
                self.block=b;self.end=end
            def forward(self,*args,**kw):
                with torch.cuda.device(1):
                    y=self.block(*move(args,'cuda:1'),**move(kw,'cuda:1'))
                    return move(y,'cuda:0') if self.end else y
        for i,b in enumerate(group):
            d=1 if len(dev)>1 and i>=30 else 0
            room=min(int(os.environ['SL60_CAP_'+str(d)])*1048576-torch.cuda.memory_reserved(d),torch.cuda.mem_get_info(d)[0])
            if i in native.bank or room>sum(x.nbytes for x in b.parameters())+((7300 if d==0 else 2900)*1048576):
                native.pin(b,i,'cuda:'+str(d))
                if d:group[i]=Peer(b,True)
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
        interventions=[]
        moves=[]
        def sign_detail(current,estimate,weight,step):
            begin=time.monotonic()
            def digest(v):return sha(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            x=(torch.arange(160,device=z.device).float()[None,:]+.5)*(724/160)
            y=(torch.arange(120,device=z.device).float()[:,None]+.5)*(543/120)
            def band(l,u,r,b):
                dx=torch.minimum(x-l,r-x)
                dy=torch.minimum(y-u,b-y)
                return ((torch.minimum(dx,dy)+4)/7).clamp(0,1)
            mask=band(92,318,173,366)
            delta=glyph.float()-estimate
            avg=torch.nn.functional.avg_pool2d
            high=delta-avg(delta,7,1,3)
            if step==27:
                out=(current.float()+weight*(high*mask+(band(223,307,246,320)+band(512,305,534,317))*(.91*high+.32*(delta-high))+(band(467,359,505,384)+band(580,239,665,253)+band(582,312,664,357)+band(588,267,657,282)+band(89,238,175,254))*(.79*high+.26*(delta-high))+(band(622,427,676,443)+band(622,456,676,471))*(.78*high+.14*(delta-high))+(band(424,340,439,354)+band(275,379,297,393))*(.85*high+.35*(delta-high)))).to(current.dtype)
            else:
                ref=glyph.float()
                sl=(slice(None),slice(None),slice(55,71),slice(69,85))
                r=(ref-avg(ref,7,1,3))[sl]
                q=(estimate-avg(estimate,7,1,3))[sl]
                src=estimate[sl]
                scores=[]
                shifts=[]
                for i in range(-2,3):
                    for jx in range(-2,3):
                        vv=q.roll((i,jx),(-2,-1))
                        s=torch.nn.functional.cosine_similarity(r,vv,dim=1,eps=.001).unsqueeze(1)
                        scores.append(avg(s,3,1,1)*24-.35*(i*i+jx*jx))
                        shifts.append(src.roll((i,jx),(-2,-1))-src)
                dist=torch.cat(scores,1).softmax(1)
                local=sum(dist[:,k:k+1]*v for k,v in enumerate(shifts))
                area=band(331,264,363,301)[sl[2:]]
                change=weight*area*local
                out=current.clone()
                out[sl]=(out[sl].float()+change).to(current.dtype)
                # Couple the source high-frequency gap shape to the current lighting.
                gap=band(393,220,403,235)
                gapdelta=delta-avg(delta,9,1,4)
                # Restrict cloth control to source jacket-like features.
                base=ref[:,:,68:74,82:86].mean((2,3),keepdim=True)
                diff=(avg(ref,3,1,1)-base).square().mean(1,keepdim=True)
                cloth=band(342,289,406,355)*torch.exp(-3*diff)
                low=avg(delta,5,1,2)
                update=weight*(gap*2.25*(.89*gapdelta+.11*delta)+cloth*.42*low)
                out=(out.float()+update).to(current.dtype)
                moves.append(dict(gap=gap.max().item(),cloth=cloth.max().item(),step=step,rms=change.square().mean().sqrt().item(),confidence=dist.max(1).values[:,4:-4,4:-4].mean().item()))
            interventions.append(dict(kind='latent',step=step,weight=weight,before=digest(current),after=digest(out),reference=digest(glyph),seconds=time.monotonic()-begin))
            return out
        contacts=[]
        def contact(current,estimate,weight,step):
            begin=time.monotonic()
            def digest(v):return sha(v.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            def pool(v,k):return torch.nn.functional.avg_pool2d(v,k,1,k//2,count_include_pad=False)
            def center(v):return v[:,:,111:118,55:104].flatten(2).median(2).values[:,:,None,None]
            ref=pool(glyph.float(),3)
            dist=(ref-center(ref)).square().mean(1,keepdim=True)
            ratio=dist/center(dist).clamp_min(.001)
            occupied=(ratio/(ratio+18)).square()
            floor=1/(1+(ratio/4.5).square())
            row=torch.arange(120,device=z.device)[None,None,:,None]
            near=pool(occupied,5).roll(2,2)
            far=pool(occupied,11).roll(3,2)
            gate=pool(floor*(near*1.4+far*.8),3)*((row-87)/4).clamp(0,1)
            axis=center(ref)-center(pool(estimate,3))
            offset=weight*gate*axis
            out=(current.float()+offset).to(current.dtype)
            contacts.append(dict(step=step,weight=weight,gate=gate.max().item(),avg=gate[:,:,92:].mean().item(),peak=offset.abs().max().item(),before=digest(current),after=digest(out),seconds=time.monotonic()-begin))
            return out
        holds=[]
        def stabilize(current,estimate,anchor,weight,step):
            begin=time.monotonic()
            def digest(v):return sha(v.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            x=(torch.arange(160,device=z.device).float()[None,:]+.5)*8
            y=(torch.arange(120,device=z.device).float()[:,None]+.5)*8
            def window(cx,cy,w,h):
                return ((1.25-((x-cx)/w).square()-((y-cy)/h).square())*2).clamp(0,1)
            gate=window(613,492,28,29)+window(929,593,26,16)
            drift=anchor-estimate
            change=weight*gate*drift
            out=(current.float()+change).to(current.dtype)
            holds.append(dict(step=step,weight=weight,anchor=digest(anchor),peak=change.abs().max().item(),before=digest(current),after=digest(out),seconds=time.monotonic()-begin))
            return out
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            p=forward(press if 12<=n<25 else pos)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(avoid if 12<=n<25 else neg)
                p=q+j['cfg_scale']*(p-q)
            weight={10:.40,13:.51,16:.53,19:.40,22:.31,27:1.20}.get(n+1,0)
            shade={15:.52,18:.55,21:.56,24:.57,26:.50}.get(n+1,0)
            hold={14:.55,17:.58,20:.56,23:.50,25:.38}.get(n+1,0)
            if shade or weight or hold or n==11:estimate=z.float()-float(t0.item())/1000*p.float()
            z=scheduler.step(p,t0,z)
            if n==11:anchor=estimate.clone()
            if hold:
                z=stabilize(z,estimate,anchor,hold*(1-float(scheduler.timesteps[n+1].item())/1000),n+1)
                del estimate
            if shade:
                z=contact(z,estimate,shade*(1-float(scheduler.timesteps[n+1].item())/1000),n+1)
                del estimate
            if weight:
                z=sign_detail(z,estimate,weight*(1-float(scheduler.timesteps[n+1].item())/1000),n+1)
                del estimate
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
    return dict(holds=holds,contacts=contacts,spans=spans,moves=moves,aux_encode=1,aux_sec=aux_sec,events=interventions,text_forward=4,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
