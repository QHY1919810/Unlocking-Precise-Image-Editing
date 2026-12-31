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
    im=src.resize((1280,960))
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
        torch.cuda.synchronize()
        toc=time.monotonic()
        detail=encode(text,proc,j['detail_prompt'])
        zone=encode(text,proc,j['zone_prompt'])
        local_text=encode(text,proc,j['local_prompt'])
        fabric_text=encode(text,proc,j['fabric_prompt'])
        grass_text=encode(text,proc,j['grass_prompt'])
        torch.cuda.synchronize()
        extra_text_seconds=time.monotonic()-toc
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
        # Geometry is in normalized source coordinates. No pixel masks or reference trajectories.
        assert edit.numel()==z.numel() and tuple(edit.shape[-2:])==(120,160)
        guide=edit.reshape_as(z).float()
        yy=(torch.arange(120,device=z.device)[:,None]+0.5)*543/120
        xx=(torch.arange(160,device=z.device)[None,:]+0.5)*724/160
        weight=torch.zeros_like(xx+yy)
        def area(l,t,r,b,strength,fade):
            border=torch.minimum(torch.minimum(xx-l,r-xx),torch.minimum(yy-t,b-yy))
            return ((border+fade)/(2*fade)).clamp(0,1)*strength
        for rect in [(192,63,224,79,.69,4),(54,242,253,274,.62,4),(281,245,444,279,.57,5),
                     (470,243,679,280,.62,6),(87,311,244,329,.91,3),(40,388,111,407,.93,3),
                     (116,384,181,404,.94,3),(192,361,240,377,.93,2),(191,386,236,399,.90,2),
                     (190,407,239,423,.92,2),(296,283,358,300,.94,3),(367,282,429,300,.94,3),
                     (266,300,320,344,.95,3),(333,308,392,323,.94,3),(238,375,301,395,.90,3),
                     (414,375,478,395,.90,3),(431,333,467,373,.95,3),(467,319,527,394,.96,4),
                     (472,420,523,437,.94,3),(536,313,597,376,.90,4),(540,385,681,410,.94,4),
                     (627,314,712,397,.92,5),(2,411,84,475,.35,12),(631,407,723,475,.35,12)]:
            weight=torch.maximum(weight,area(*rect))
        for cx in [265,302,341,385,425]:
            weight=torch.maximum(weight,area(cx-6,362,cx+6,374,.87,2))
        # Reference features only; aligned grid geometry computed for this run.
        corridor=((yy-395)/118).clamp(0,1)
        center=77+30*corridor
        strip=((24-(torch.abs(xx-356)-center).abs())/7).clamp(0,1)*((yy-392)/6).clamp(0,1)*((523-yy)/11).clamp(0,1)
        balloons=torch.maximum(area(2,258,75,355,.98,6),area(44,307,84,340,.9,4))
        strength=torch.maximum(balloons,strip*.98)
        foliage=torch.maximum(area(0,147,76,245,.27,14),area(652,141,724,238,.30,14))
        strength=torch.maximum(strength,foliage)
        def blend_area(l,t,r,b,f):
            return area(l,t,r,b,1.,f)
        dist=(yy-391).clamp(0,121)
        width=23.-.058*dist
        left=(xx-(282-.255*dist)).abs()
        right=(xx-(437+.174*dist)).abs()
        ropes=((width+4.-torch.minimum(left,right))/8.).clamp(0,1)*blend_area(212,394,487,520,4)
        heads=torch.maximum(blend_area(329,332,385,360,4),blend_area(351,355,377,389,4))
        mix=torch.maximum(heads,ropes)
        original=guide
        field=original
        for _ in range(72):
            near=torch.nn.functional.avg_pool2d(field,3,1,1,count_include_pad=False)
            field=torch.lerp(original,near,mix)
        bands=torch.maximum(area(188,348,245,361,1.,2),area(188,376,244,386,1.,2))
        bands=torch.maximum(bands,area(189,398,240,408,1.,2))
        tails=torch.maximum(area(248,394,301,425,1.,3),area(415,395,458,417,1.,3))
        field=field*(1.-foliage*.84)*(1.-bands*.97)*(1.-tails*.75)
        weight=weight*(1.-bands*.99)
        edit=(field*(1.-strength*.55)*(1.-balloons*.95)).to(DT)
        for rect in [(195,67,221,238,.57,7),(47,128,169,177,.22,11),(184,107,223,180,.52,9),(344,45,392,99,.24,10),
                     (170,180,195,222,.23,7),(580,62,630,105,.17,9)]:
            weight=torch.maximum(weight,area(*rect))

        weight=torch.maximum(weight,area(357,61,381,88,.48,5))
        cleanup=torch.maximum(area(-11,255,244,417,1.,20),area(254,328,441,399,1.,15))
        cleanup=torch.maximum(cleanup,strip*.12)
        canvas=torch.maximum(area(37,278,263,317,.60,19),area(463,276,696,321,.60,19))
        cleanup=torch.maximum(cleanup,canvas)
        # Differential release in latent coordinates, using source layout only.
        sides=torch.minimum((xx-(323-.40*(yy-421))).abs(),(xx-(399+.264*(yy-421))).abs())
        road=((8-sides)/5).clamp(0,1)*((yy-415)/8).clamp(0,1)*((527-yy)/5).clamp(0,1)
        weight=torch.maximum(weight,road*.25)
        for rect in [(194,64,222,239,.76,6),(356,58,383,89,.69,6),(428,178,450,194,.69,3),
                     (232,87,252,104,.69,4),(313,59,333,75,.70,4),(396,91,414,108,.65,4)]:
            weight=torch.maximum(weight,area(*rect))
        release=torch.maximum(area(-3,241,725,281,.86,7),torch.maximum(area(-1,402,93,489,1.,5),area(618,411,730,486,1.,4)))
        release=torch.maximum(release,area(45,125,173,179,1.,8))
        release=torch.maximum(release,area(173,35,453,222,.55,6))
        release=torch.maximum(release,area(226,412,480,543,.79,12))
        cleanup=torch.maximum(cleanup,torch.maximum(area(0,118,81,256,.9,19),area(640,119,724,259,.9,19)))
        finials=torch.maximum(area(283,366,299,379,.99,2),area(422,364,438,378,.99,2))
        edit=(edit.float()*(1.-finials)).to(DT)
        weight=weight*(1.-finials)
        cleanup=cleanup*(1.-area(275,324,439,399,.68,9))
        cleanup=cleanup*(1.-area(0,118,724,246,.48,12))
        slope=((xx-(422-.61*(yy-305)))/4.).clamp(0,1)*area(390,307,426,337,.47,3)
        weight=torch.maximum(weight,slope)
        upper=area(172,36,454,239,1.,5)
        openfloor=torch.maximum(area(350,356,377,395,1.,3),area(310,358,334,401,1.,3))
        openfloor=torch.maximum(openfloor,area(391,357,419,411,1.,3))
        openfloor=torch.maximum(openfloor,area(310,354,421,362,.94,2))
        delimb=area(388,361,395,378,1.,1.8)
        weight=weight*(1.-delimb)
        openfloor=torch.maximum(openfloor,delimb)
        openfloor=openfloor*(1.-weight)
        back=area(295,336,431,362,1.,3)
        obstruct=torch.maximum(openfloor,back)
        extra=torch.maximum(area(221,328,243,350,.97,2),area(25,337,40,407,.91,4))
        edit=(edit.float()*(1.-obstruct*.96)*(1.-extra)).to(DT)
        hue=torch.maximum(area(229,82,256,107,.75,4),area(272,60,298,87,.76,4))
        hue=torch.maximum(hue,area(353,59,383,89,.77,4))
        weight=torch.maximum(weight,hue)
        # One latent direction derived solely from current source cabin regions.
        blue=area(359,71,376,86,1.,2)
        ochre=area(393,95,410,109,1.,2)
        def pool_cabin(x,w):
            return (x*w).sum((-2,-1),keepdim=True)/w.sum().clamp_min(1.e-6)
        color=pool_cabin(guide,blue)-pool_cabin(guide,ochre)
        unit=color/color.norm().clamp_min(1.e-5)
        marking=area(193,64,222,77,.84,2)
        # Color/brightness subspaces from visible source landmarks.
        foot=area(345,350,355,360,1.,1.4)
        shirt=area(313,349,326,369,1.,2)
        plaza=area(345,398,379,416,1.,3)
        base=pool_cabin(guide,foot)
        tile=pool_cabin(guide,plaza)
        chroma=base-pool_cabin(guide,shirt)
        axis=chroma/chroma.norm().clamp_min(1.e-5)
        dim=tile-base
        skyward=dim/dim.norm().clamp_min(1.e-5)
        foundation=area(345,345,365,359,.82,3)
        rear=torch.maximum(area(306,353,331,386,.57,3),area(395,347,417,385,.57,3))
        rear=torch.maximum(rear,area(352,364,375,388,.50,3))*(1.-weight)
        # Same-source repeated numerals in the VAE grid. No previous trajectory.
        face1=area(380,361,393,377,1.,1.9)
        face2=area(418,362,431,375,1.,2)
        face2a=area(297,362,309,375,1.,1.9)
        plates=torch.maximum(face1,face2)
        replacement=torch.lerp(guide.roll(10,-1),guide.roll(27,-1),face2)
        markings=torch.lerp(guide,replacement,plates)
        # Repeated plates have a blank edge to the left of the glyph.
        clean2=torch.maximum(area(293,363,299,375,1.,1.4),area(415,363,421,375,1.,1.4))
        cleanedge=torch.lerp(guide.roll(-9,-1),guide.roll(18,-1),area(405,355,431,380,1.,3))
        markings=torch.lerp(markings,cleanedge,clean2)
        plates=torch.maximum(clean2,plates)
        arm=area(347,362,357,383,0.,1.6)
        leg=area(345,351,354,373,.91,1.8)
        frame=torch.maximum(area(346,379,357,383,.86,1.7),area(352,364,356,381,.67,1.5))
        frame=torch.maximum(frame,area(346,361,356,365,.90,1.5))
        structure=torch.maximum(leg,frame)
        edit=torch.lerp(edit.float(),markings,plates*.87).to(DT)
        plate_gain=torch.maximum(arm,torch.maximum(plates,face2a)*.96)
        # Only the visible lamp positions from the current source image.
        lamps=torch.zeros_like(xx+yy)
        for cx,cy in [(459,124),(468,144),(478,161),(490,178),(503,193),(518,206),(551,226),
                      (445,143),(454,161),(464,177),(474,192),(499,217),(514,227),(529,236)]:
            lamps=torch.maximum(lamps,torch.exp(-((xx-cx)**2+(yy-cy)**2)/16.))
        rim=torch.nn.functional.max_pool2d(lamps[None,None],3,1,1)[0,0]-lamps
        light=pool_cabin(guide,lamps.square())-pool_cabin(guide,rim)
        bulb_unit=light/light.norm().clamp_min(1.e-5)
        # Extend only the visible left edge steelwork in the source latent grid.
        col=torch.arange(160,device=z.device)
        extension=guide.index_select(-1,col.remainder(3))
        rail_left=area(-12,260,12,279,.90,2.5)
        rail_right=area(26,262,54,279,.76,3.2)
        rail=torch.maximum(rail_left,rail_right)
        edit=torch.lerp(edit.float(),extension,rail).to(DT)
        trace=[]
        zone_trace=[]
        local_trace=[]
        fabric_trace=[]
        grass_trace=[]
        region=torch.maximum(area(-12,248,48,334,.85,10),area(305,325,427,358,.50,9))
        def digest(x):
            return sha(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            active=j['schedule'][n]
            p=forward(pos if active=='prompt' else detail)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if n+1 in j['local_steps']:
                prev=digest(p)
                at=time.monotonic()
                nearby=forward(local_text)
                timber=torch.maximum(area(-15,408,92,454,1.,5.),area(626,408,738,454,1.,5.))
                joint=area(20,406,38,429,.97,3.)
                timber=timber*(1.-joint)
                ratio=min(1.,(n-9)/4.,(28.-n)/4.)
                p=torch.lerp(p.float(),nearby.float(),timber*ratio*.94).to(DT)
                local_trace.append(dict(step=n+1,before=prev,after=digest(p),seconds=time.monotonic()-at))
                del nearby
            if n+1 in j['fabric_steps']:
                prev=digest(p)
                at=time.monotonic()
                spread=forward(fabric_text)
                fabric=area(464,282,691,311,1.,4.)
                cloth_mix=min(1.,(n-3)/3.,(18.-n)/4.)
                p=torch.lerp(p.float(),spread.float(),fabric*cloth_mix*.86).to(DT)
                fabric_trace.append(dict(step=n+1,before=prev,after=digest(p),seconds=time.monotonic()-at))
                del spread
            if n+1 in j['grass_steps']:
                prev=digest(p)
                at=time.monotonic()
                leaves=forward(grass_text)
                tufts=area(437,488,478,535,1.,5.)
                grass_mix=min(1.,(n-5)/4.,(23.-n)/4.)
                p=torch.lerp(p.float(),leaves.float(),tufts*grass_mix*.47).to(DT)
                grass_trace.append(dict(step=n+1,before=prev,after=digest(p),seconds=time.monotonic()-at))
                del leaves
            if neg is not None:
                q=forward(neg)
                if n+1 in j['zone_steps']:
                    prev=digest(q)
                    at=time.monotonic()
                    other=forward(zone)
                    q=torch.lerp(q.float(),other.float(),region).to(DT)
                    post=digest(q)
                    zone_trace.append(dict(step=n+1,before=prev,after=post,seconds=time.monotonic()-at))
                    del other
                early=1.67+1.61*min(1.,max(0.,(n-8)/11.))
                cfgfield=early+(j['cfg_scale']-early)*cleanup
                if 10<=n<=26:
                    # Reach weathered surfaces during the detail condition, avoiding small signs.
                    wooden=torch.maximum(area(-13,410,91,463,1.,7.),area(623,409,739,464,1.,7.))
                    cloth=torch.maximum(area(42,285,249,308,1.,5.),area(470,284,686,310,1.,5.))
                    paving=area(-8,438,734,554,.73,19.)
                    weather=torch.maximum(wooden,torch.maximum(cloth,paving))*(1.-weight).clamp(0.,1.)
                    fade_in=min(1.,(n-9)/4.,(27.-n)/3.)
                    cfgfield=cfgfield+weather*fade_in*(6.25-cfgfield)
                if 10<=n<=25:
                    far_right=area(462,88,632,184,1.,10.)
                    far_top=area(395,79,522,115,.86,9.)
                    machinery=torch.maximum(far_top,far_right)
                    rise=min(1.,(n-9)/4.,(26.-n)/3.)
                    cfgfield=cfgfield+(6.45-cfgfield)*rise*machinery*(1.-weight).clamp(0.,1.)
                p=(q.float()+cfgfield*(p.float()-q.float())).to(DT)
            # Pre-update velocity guidance in native latent units.
            sigma=float(t0.item())/1000.
            if n>=3:
                start=time.monotonic()
                prev=digest(p)
                gain=min(1.,(n-2)/8.)
                towards=(z.float()-guide)/max(.009,sigma)
                correction=weight*gain*(1.-release*min(1.,max(0.,(n-17)/8.)))
                diff=towards-p.float()
                local=(diff.square().mean(dim=1,keepdim=True)+1.e-6).sqrt()
                limit=(.55*max(0.,(24.-n)/7.)/local).clamp(0.,1.)
                if n>=17:
                    retain=torch.maximum(hue*.54,area(190,63,225,81,.86,3))
                    correction=correction*(1.-upper*(1.-limit)*(1.-retain))
                correction=correction*(1.-upper*min(1.,max(0.,(n-13.)/7.))*.97)
                emphasis=weight*area(30,50,720,440,1.,7)
                adjust=correction*diff
                if n>=11:
                    # One common-mode shift per sign instead of sliding across letter contours.
                    blend=min(1.,(n-10)/6.)
                    for x0,y0,x1,y1 in [(56,245,250,275),(283,249,442,278),(473,245,677,278),
                                        (91,313,244,328),(298,284,427,297),(332,308,392,323),
                                        (469,342,524,393),(536,314,596,374),(628,315,714,398),
                                        (237,376,301,395),(414,376,478,395),(45,388,109,406),(120,386,180,404)]:
                        board=area(x0,y0,x1,y1,1.,3.)
                        dc=pool_cabin(diff,board*weight)
                        adjust=adjust-.87*blend*board*correction*dc
                if 19<=n<=26:
                    estimate=z.float()-sigma*p.float()
                    hi=estimate-torch.nn.functional.avg_pool2d(estimate,3,1,1,count_include_pad=False)
                    adjust=adjust-.075*emphasis*hi.clamp(-1.3,1.3)/max(sigma,.08)
                if n>=12:
                    adjust=adjust+marking*(diff-adjust)*min(1.,(n-11)/5.)
                    residual=pool_cabin(diff-adjust,blue)
                    along=(residual*unit).sum(dim=1,keepdim=True)
                    adjust=adjust+.89*blue*unit*along.clamp(-9.,9.)
                    digits=torch.maximum(area(358,69,374,81,.97,2),area(431,179,448,191,.94,2))
                    adjust=adjust+digits*(diff-adjust)*min(1.,(n-11)/4.)
                if 6<=n<=24:
                    est=z.float()-sigma*(p.float()+adjust)
                    def directional(target,unitvec):
                        return (((est-target)*unitvec).sum(1,keepdim=True)).clamp(-3.,3.)*unitvec
                    scale=min(1.,(n-5.)/4.,(25.-n)/5.)/max(sigma,.08)
                    live=pool_cabin(est,area(336,406,385,476,1.,6))
                    exposure=torch.lerp(tile,live,min(1.,max(0.,(n-14.)/5.)))
                    adjust=adjust+scale*(foundation*directional(base,axis)+rear*directional(exposure,skyward))
                if n>=9:
                    match=(z.float()-markings)/max(.009,sigma)
                    adjust=adjust+plate_gain*(match-p.float()-adjust)*min(1.,(n-8.)/5.)
                if 4<=n<=20:
                    # Estimate sky from the same current prediction, away from the ride.
                    est=z.float()-sigma*(p.float()+adjust)
                    sky=pool_cabin(est,area(15,13,112,53,1.,5))
                    clear_sky=torch.maximum(area(-16,42,51,132,.64,9),area(38,68,99,119,.60,8))
                    clear_sky=torch.maximum(clear_sky,area(674,58,744,137,.52,9))
                    ramp=min(1.,(n-3)/5.,(21.-n)/6.)
                    adjust=adjust+clear_sky*ramp*(est-sky)/max(sigma,.08)
                if 7<=n<=26:
                    delta=diff-adjust
                    align=(delta*bulb_unit).sum(dim=1,keepdim=True)
                    strength_lamp=min(1.,(n-6)/6.,(28.-n)/3.)
                    adjust=adjust+lamps*strength_lamp*(.83*bulb_unit*align+.14*delta)
                if 4<=n<=22:
                    target_rail=(z.float()-extension)/max(.009,sigma)
                    ramp_rail=min(1.,(n-3)/5.,(23.-n)/7.)
                    adjust=adjust+rail*ramp_rail*(target_rail-p.float()-adjust)
                if 6<=n<=22:
                    # Keep the opening under the visible steelwork in diffuse skylight.
                    est=z.float()-sigma*(p.float()+adjust)
                    skylight=pool_cabin(est,area(38,206,53,239,1.,3.))
                    gap=torch.maximum(area(-7,282,12,306,.62,3),area(22,282,43,319,.64,4.))
                    amp=min(1.,(n-5)/6.,(23.-n)/6.)/max(sigma,.08)
                    adjust=adjust+gap*amp*(est-skylight)
                    # Use the source support and clothing contrast to target the red cast.
                    footmask=area(342,340,370,353,.88,3.)
                    cast=((est-base)*axis).sum(1,keepdim=True).clamp(-4.,4.)
                    adjust=adjust+amp*footmask*cast*axis
                if n>=16:
                    broad=area(49,242,687,278,1.,5.)
                    fine=area(35,283,725,440,1.,7.)*weight*(1.-area(250,354,432,375,1.,3.))
                    tower=area(191,59,225,80,1.,3.)
                    window=max(0.,min(1.,(n-16)/3.,(26.-n)/4.))
                    small=torch.maximum(.68*tower,.77*fine)*window
                    free=torch.maximum(broad*min(1.,(n-15)/5.),small)
                    adjust=adjust*(1.-free)
                if n>=12:
                    sub=min(1.,(n-11.)/5.)
                    adjust=adjust+structure*sub*(diff-adjust)
                if 6<=n<=25:
                    # Follow the projected lean of the visible pier within this state's clean estimate.
                    clean=z.float()-sigma*(p.float()+adjust)
                    pier=clean.roll((2,1),(-2,-1))
                    run=xx-(346.+.46*(yy-342.))
                    near=((7.2-run.abs())/2.5).clamp(0.,1.)*area(334,337,358,350,1.,1.8)
                    ramp=min(1.,(n-5)/5.,(26.-n)/4.)
                    axis_right=xx-(363.+.415*(yy-342.))
                    outside=((9.5-axis_right.abs())/3.).clamp(0.,1.)*area(350,335,380,354,1.,2.)
                    near=torch.maximum(near,outside)
                    adjust=adjust+.81*near*ramp*(clean-pier)/max(sigma,.08)
                if n>=15:
                    # Shift local exposure in common, preserving contrasts in the bottom frame.
                    clean=z.float()-sigma*(p.float()+adjust)
                    beneath=area(348,375,358,383,1.,1.7)
                    around=area(361,374,372,385,1.,1.9)
                    tint=pool_cabin(clean,beneath)-pool_cabin(clean,around)
                    ramp=min(1.,(n-14.)/5.)
                    adjust=adjust+.79*ramp*beneath*tint/max(sigma,.009)
                if 17<=n<=26:
                    # Retain the cloud-lit local mean and avoid full color replacement.
                    zone_arm=area(345,362,358,384,1.,1.8)
                    contour=torch.maximum(area(346,379,357,383,1.,1.6),area(352,365,357,382,1.,1.6))
                    est=z.float()-sigma*(p.float()+adjust)
                    difference=est-guide
                    detail_only=difference-pool_cabin(difference,zone_arm)
                    ramp=min(1.,(n-16.)/4.,(27.-n)/4.)
                    bias=detail_only.clamp(-.55,.55)*contour
                    balanced=bias-pool_cabin(bias,zone_arm)
                    adjust=adjust+.33*ramp*zone_arm*balanced/max(.08,sigma)
                if 6<=n<=27:
                    estimated=z.float()-sigma*(p.float()+adjust)
                    sign_edge=area(61.,314.,76.,327.,1.,1.2)
                    plain=torch.maximum(area(61.,312.5,74.,315.6,1.,1.3),area(61.,326.1,74.,328.6,1.,1.4))
                    plain=torch.maximum(plain,area(60.,314.,64.,327.,1.,1.3))
                    surface=pool_cabin(estimated,plain)
                    edge_ramp=min(1.,(n-5.)/5.)
                    adjust=adjust+.90*edge_ramp*sign_edge*(estimated-surface)/max(.009,sigma)
                if n==27:
                    current=z.float()-sigma*(p.float()+adjust)
                    dull=pool_cabin(current,area(201,78.8,221,86,1.,1.6))
                    haze=pool_cabin(current,area(152,49,183,76,1.,3.))
                    face=area(192,63,223,79,1.,2.6)
                    scale_t=min(1.,(n-14.)/6.)
                    adjust=adjust+face*(haze-dull)*.14*scale_t/max(.009,sigma)
                if n==27:
                    brace_est=z.float()-sigma*(p.float()+adjust)
                    brace_bottom=area(346,376,357,384,1.,2.)
                    brace_side=area(350,366,358,381,1.,1.6)
                    brace_gap=guide-brace_est
                    brace_x=brace_gap-.5*(brace_gap.roll(1,-1)+brace_gap.roll(-1,-1))
                    brace_y=brace_gap-.5*(brace_gap.roll(1,-2)+brace_gap.roll(-1,-2))
                    brace_move=torch.lerp(brace_x,brace_y,brace_bottom)
                    brace_bias=pool_cabin(brace_move,torch.maximum(brace_bottom,brace_side))
                    brace_corr=(brace_move-brace_bias).clamp(-.74,.74)
                    brace_shadow=area(345,379.8,358,384.7,1.,1.65)
                    brace_ink=torch.maximum(brace_shadow,.14*brace_side)
                    brace_ink=torch.minimum(brace_ink,torch.maximum(brace_bottom,brace_side))
                    adjust=adjust-.76*brace_ink*brace_corr/max(.009,sigma)
                if n==27:
                    oak_est=z.float()-sigma*(p.float()+adjust)
                    oak_shade=pool_cabin(oak_est,area(61,315,73,325,1.,1.8))
                    oak_plain=pool_cabin(oak_est,area(113.5,315,118,325,1.,1.7))
                    oak_face=area(57.8,312.5,84.6,328.2,1.,2.65)
                    oak_diff=(oak_plain-oak_shade).clamp(-.85,.85)
                    adjust=adjust-.71*oak_face*oak_diff/max(.009,sigma)
                p=(p.float()+adjust).to(DT)
                post=digest(p)
                trace.append(dict(step=n+1,kind='prediction',before=prev,after=post,seconds=time.monotonic()-start,sigma=sigma,gain=gain))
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
    return dict(text_schedule=j['schedule'],extra_text_count=5,grass_trace=grass_trace,grass_role=j['grass_role'],fabric_trace=fabric_trace,fabric_role=j['fabric_role'],local_trace=local_trace,local_role=j['local_role'],zone_trace=zone_trace,extra_text_seconds=extra_text_seconds,embedding_hashes=[digest(v) for v in (pos,detail,neg,zone,local_text,fabric_text,grass_text)],detail_shape=list(detail.shape),encoder=[list(im.size),list(edit.shape),list(pos.shape)],prediction_trace=trace,image_condition_hash=digest(edit),reference_hash=digest(guide.to(DT)),resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(zone_trace)+len(local_trace)+len(fabric_trace)+len(grass_trace)+len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
