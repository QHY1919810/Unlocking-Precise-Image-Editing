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
        vae_im=src.resize((1280,960),Image.Resampling.BICUBIC)
        x=torch.tensor(np.array(vae_im),device='cuda',dtype=DT)*(2/255)-1
        edit=vae.encode(x.permute(2,0,1).unsqueeze(0),tiled=False)
        encoder=dict(image=vae_im.size,latent=list(edit.shape),vl=resize(im,384).size)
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
        pos=encode(text,proc,j['scene_prompt'])
        neg=encode(text,proc,j['negative_prompt']) if j['cfg_scale']!=1 else None
        torch.cuda.synchronize()
        tick=time.monotonic()
        late=encode(text,proc,j['late_prompt'])
        rock=encode(text,proc,j['rock_prompt'])
        directional=encode(text,proc,j['prompt'])
        torch.cuda.synchronize()
        extra_text_sec=time.monotonic()-tick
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
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[condition],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        import torch.nn.functional as F
        assert edit.shape==z.shape
        yy,xx=torch.meshgrid((torch.arange(120,device=z.device)+0.5)*(543/120),(torch.arange(160,device=z.device)+0.5)*(724/160),indexing='ij')
        def region(l,t,r,b,s):
            return (torch.minimum(torch.minimum(xx-l,r-xx),torch.minimum(yy-t,b-yy))/s).sigmoid()
        person=region(555,255,590,308,3)
        shop=region(0,230,115,330,4)+region(575,236,724,336,4)
        words=region(81,259,164,344,3)+region(190,282,278,367,3)+region(492,245,520,263,2)
        floor=region(0,322,724,388,6)
        focus=(0.09*person+0.074*shop+0.058*words+0.025*floor).clamp(max=0.2)
        ridge=region(128,151,285,225,5)+region(395,176,496,231,5)
        edge=region(703,265,750,345,4)
        events=[]
        def digest(a):
            return sha(a.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        def mean(a,k):
            return F.avg_pool2d(a,k,1,k//2,count_include_pad=False)
        texture=mean((edit.float()-mean(edit.float(),5)).square().mean(1,keepdim=True),3)
        support=region(339,323,425,363,4)
        left=region(-10,356,94,421,7)*(0.25+0.75*torch.exp(-texture*3.0))
        blank=support*(0.25+0.75*torch.exp(-texture*3.0))
        labels=region(9,291,81,312,1.8)+region(674,280,707,298,1.8)
        labels=labels+region(96,262,159,283,2)
        def edges(v):
            return v-mean(v,5)
        def rms(v):
            return (mean(v.square().mean(1,keepdim=True),5)+0.003).sqrt()
        guide=edges(edit.float())
        base=rms(guide)
        tire=region(286,288,348,349,3)
        fin=region(498,247,515,261,1.3)
        rock_zone=region(128,184,285,225,4)+region(395,176,496,231,5)
        tip=region(244,217.6,250.25,223,0.71)
        paint_area=region(466.4,306.8,501.7,319.5,1.08)
        shade_wall=region(549,219,569,252,1.35)
        lit_wall=region(632,219,662,241,1.35)
        neck=region(569,267,576.25,273.4,0.75)
        sleeve=region(572.8,276,578.8,282.2,1.15)
        cloth=region(565.7,280,574,300.2,1.2)
        fabric=(sleeve+0.47*cloth).clamp(max=1)
        back=region(566,282.5,572,298,0.68)
        wrist=region(577.1,297.9,583.0,303.3,0.74)
        forearm=region(575,288,579.2,296,0.75)
        nose=region(263.4,236,283,294,1.18)*(0.23+0.77*((260-yy)/5.5).sigmoid())
        steel=region(-4,254,82,289,1.15)+region(581,257,708,280,1.15)
        steel=steel*((264.5-yy)/2.5).sigmoid()*(0.24+2.36*((300-xx)/12.).sigmoid())
        def bands(points):
            return sum(torch.exp(-((xx-a)/2.7).square()) for a in points)*region(-3,264,81,278,0.83)
        shafts=bands((5.5,20.5,35.,49.,62.,74.))
        boards=bands((12.,27.,41.,56.,68.))
        sl2=region(50.4,292.4,76.8,305.45,0.9)
        labels=labels*(1.-sl2)
        left_plate=region(15.2,294.8,41.6,307.85,0.9)
        wing_area=region(285,136,419,225,4)
        center_tags=region(599,283,618.9,292.9,0.85)+region(623.3,284,646.6,294,0.85)+region(650.2,284.6,672.9,294.75,0.85)
        skylit=region(330,477,412,522,2.1)
        muted=region(280,10,388,39,1.8)
        achro=(edit.float()*skylit).sum((2,3),keepdim=True)/skylit.sum()-(edit.float()*muted).sum((2,3),keepdim=True)/muted.sum()
        achro=achro/(achro.square().sum(1,keepdim=True)+0.001).sqrt()
        rings=region(583.1,256.5,708,267,0.86)*((262.5-yy)/1.6).sigmoid()
        local=[]
        club_end=region(469.1,239.5,474.4,246.35,0.67)
        club_band=((xx-430.0)/1.1).sigmoid()*((466.0-xx)/1.1).sigmoid()
        soft_regions=[(289,299,346,347,3),(437,204.5,492.5,229.4,1.3)]
        images=[]
        condition_steps=[]
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            condition=edit
            if 4<=n+1<=17:
                ict=time.monotonic()
                if n==3:
                    soft=sum(region(*box) for box in soft_regions).clamp(max=1)
                    edit_edges=edit.float()-mean(edit.float(),5)
                    src_hash=digest(edit)
                gain=0.79*min(1.,(n-2)/3.,(17-n)/3.)
                condition=(edit.float()-gain*soft*edit_edges).to(DT)
                images.append(dict(step=n+1,before=src_hash,after=digest(condition),gain=gain,seconds=time.monotonic()-ict))
            use_late=n+1>=12
            p=forward(late if use_late else pos)
            if 3<=n+1<=11:
                for i in dev:torch.cuda.synchronize(i)
                tick_local=time.monotonic()
                pr=forward(rock)
                weight=0.94
                p=(p.float()+weight*rock_zone*(pr.float()-p.float())).to(DT)
                for i in dev:torch.cuda.synchronize(i)
                local.append([n+1,'rock_prompt',weight,time.monotonic()-tick_local])
            if 10<=n+1<=17:
                for i in dev:torch.cuda.synchronize(i)
                tick_local=time.monotonic()
                pd=forward(directional)
                weight=0.82
                p=(p.float()+weight*wing_area*(pd.float()-p.float())).to(DT)
                for i in dev:torch.cuda.synchronize(i)
                local.append([n+1,'prompt',weight,time.monotonic()-tick_local])
            condition_steps.append([n+1,'late_prompt' if use_late else 'scene_prompt',bool(neg is not None and 4<=n<=20)])
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None and 4<=n<=20:
                q=forward(neg)
                guided=q+j['cfg_scale']*(p-q)
                p=guided if n<16 else (p.float()+tire*(guided.float()-p.float())).to(DT)
            if 3<=n+1<=27:
                start=time.monotonic()
                residual=edit.float()-(z.float()-float(t0.item())*0.001*p.float())
            z=scheduler.step(p,t0,z)
            if 3<=n+1<=27:
                before=digest(z)
                gain=min(1.0,(n+1)/9,(21-n)/6) if n<20 else 0.0
                delta=residual-mean(residual,9)
                correction=gain*focus*delta.clamp(-2.5,2.5)
                if n<16:
                    mid=mean(residual,3)-mean(residual,17)
                    factor=min(1.0,(n+1)/5,(16-n)/4)
                    correction=correction+factor*((0.062*min(1.,max(0.,(10-n)/4)))*ridge+0.17*edge)*mid.clamp(-1.5,1.5)
                if 5<=n<=17:
                    fine=residual-mean(residual,7)
                    correction=correction+(0.15*left+(0.064 if n<=13 else 0.0)*blank)*fine.clamp(-1.25,1.25)
                if 15<=n+1<=26:
                    current=edges(edit.float()-residual)
                    ratio=(rms(current)/base).clamp(0.70,1.34)
                    match=ratio*guide-current
                    strength=0.46*min(1.,(n-13)/3.,(27-n)/3.)
                    correction=correction+strength*labels*match.clamp(-2.0,2.0)
                if 19<=n+1<=27:
                    alpha=0.80*min(1.,(n-17)/6.)
                    if n==18:
                        fin_bias=(residual*fin).sum((2,3),keepdim=True)/fin.sum()
                    correction=correction+alpha*fin*(residual-fin_bias).clamp(-1.8,1.8)
                if 17<=n+1<=27:
                    tip_delta=residual-0.78*mean(residual,5)
                    correction=correction+0.68*min(1.,(n-15)/4)*tip*tip_delta.clamp(-1.5,1.5)
                if 17<=n+1<=27:
                    cross=F.avg_pool2d(residual,(5,1),1,(2,0),count_include_pad=False)
                    paint_delta=(residual-cross).clamp(-1.2,1.2)
                    correction=correction+0.48*min(1.,(n-15)/4)*paint_area*paint_delta
                plate_sha=None
                if 17<=n+1<=27:
                    bias=(residual*left_plate).sum((2,3),keepdim=True)/left_plate.sum()
                    common=(residual*center_tags).sum((2,3),keepdim=True)/center_tags.sum()
                    plate_sha=digest(torch.cat([bias,common],dim=1))
                    correction=correction+0.88*min(1.,(n-15)/4)*center_tags*(residual-0.94*common).clamp(-1.85,1.85)
                    correction=correction+0.91*min(1.,(n-15)/4)*sl2*(residual-0.82*bias).clamp(-1.9,1.9)
                nose_sha=None
                if 15<=n+1<=26:
                    slow=mean(residual,5).clamp(-1.2,1.2)*nose
                    nose_sha=digest(slow)
                    correction=correction+0.046*min(1.,(n-13)/3.,(27-n)/3.)*slow
                hue_sha=None
                if 14<=n+1<=26:
                    row_cast=(residual*club_band).sum(3,keepdim=True)/club_band.sum(1,keepdim=True)
                    hue_sha=digest(row_cast)
                    dot=(row_cast*residual).sum(1,keepdim=True)
                    ortho=residual-row_cast*(dot/(row_cast.square().sum(1,keepdim=True)+0.008))
                    correction=correction+0.36*min(1.,(n-12)/4.,(27-n)/3.)*club_end*ortho.clamp(-1.3,1.3)
                shine_sha=None
                light_sha=None
                cloth_sha=None
                if 16<=n+1<=26:
                    light=(residual*shade_wall).sum((2,3),keepdim=True)/shade_wall.sum()-(residual*lit_wall).sum((2,3),keepdim=True)/lit_wall.sum()
                    light_sha=digest(light)
                    clean=edit.float()-residual
                    across=clean-F.avg_pool2d(clean,(1,5),1,(0,2),count_include_pad=False)
                    material=(clean*shafts).sum((2,3),keepdim=True)/shafts.sum()-(clean*boards).sum((2,3),keepdim=True)/boards.sum()
                    axis=material/(material.square().sum(1,keepdim=True)+0.001).sqrt()
                    shine=steel*axis*(across*axis).sum(1,keepdim=True).clamp(0,1.8)
                    contrast=clean-mean(clean,3)
                    highlight=(contrast*achro).sum(1,keepdim=True).clamp(0,1.25)
                    lit_rings=rings*achro*highlight
                    shine_sha=digest(torch.cat([shine,lit_rings],dim=1))
                    correction=correction+0.115*min(1.,(n-14)/3,(27-n)/3)*lit_rings
                    correction=correction+0.041*min(1.,(n-14)/3,(27-n)/3)*shine
                    correction=correction+0.125*min(1.,(n-14)/3,(27-n)/3)*(neck+0.18*fabric)*light.clamp(-0.85,0.85)
                    cloth_bias=(residual*back).sum((2,3),keepdim=True)/back.sum()
                    cloth_sha=digest(cloth_bias)
                    correction=correction+0.19*min(1.,(n-14)/3,(27-n)/3)*sleeve*cloth_bias.clamp(-0.85,0.85)
                wrist_sha=None
                if 17<=n+1<=26:
                    arm_bias=(residual*forearm).sum((2,3),keepdim=True)/forearm.sum()
                    wrist_sha=digest(arm_bias)
                    correction=correction+0.31*min(1.,(n-15)/4,(28-n)/3)*wrist*(residual-arm_bias).clamp(-1.,1.)
                z=(z.float()+correction).to(DT)
                after=digest(z)
                events.append(dict(step=n+1,plate_sha256=plate_sha,shine_sha256=shine_sha,nose_sha256=nose_sha,hue_sha256=hue_sha,light_sha256=light_sha,cloth_sha256=cloth_sha,wrist_sha256=wrist_sha,fin_bias_sha256=digest(fin_bias) if n>=18 else None,kind='latent',before=before,after=after,seconds=time.monotonic()-start))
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
    return dict(conditions=dict(image_condition=images,condition_regions=soft_regions,schedule=condition_steps,region=dict(steps_5_16='full',steps_17_21=[286,288,348,349,3]),local=local,rock_areas=[[128,184,285,225,4],[395,176,496,231,5]],direction_area=[285,136,419,225,4],text_calls=5,extra_text_seconds=extra_text_sec,shapes=[list(u.shape) for u in (pos,neg,late,rock,directional)]),events=events,encoder=encoder,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)+17+len(local),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
