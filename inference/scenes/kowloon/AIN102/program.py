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
        x=torch.tensor(np.array(im),device='cuda',dtype=DT)*(2/255)-1
        edit=vae.encode(x.permute(2,0,1).unsqueeze(0),tiled=False)
        del x
        reference=src.resize((1280,960),Image.Resampling.LANCZOS)
        x=torch.tensor(np.array(reference),device='cuda',dtype=DT)*(2/255)-1
        aligned=vae.encode(x.permute(2,0,1).unsqueeze(0),tiled=False)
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
        # Action-01: preserve each sign carrier and light all but both matte fascias.
        matte=encode(text,proc,j['matte_prompt'])
        photo=encode(text,proc,j['photo_prompt'])
        left_photo=encode(text,proc,j['left_photo_prompt'])
        preserve=encode(text,proc,j['preserve_prompt'])
        composition=encode(text,proc,j['composition_prompt'])
        flat_sign=encode(text,proc,j['flat_sign_prompt'])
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
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[edit if n<13 else aligned],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        times=[]
        # Normalized latent token positions in source coordinates.
        u=(torch.arange(z.shape[-1],device=z.device)+.5)*724/z.shape[-1]
        v=(torch.arange(z.shape[-2],device=z.device)[:,None]+.5)*543/z.shape[-2]
        def ramp(t):return (t/6+.5).clamp(0,1)
        left=ramp(257-u)*ramp(v-239-.055*u)*ramp(288+.041*u-v)
        left*=1-ramp(u-214)*ramp(v-270)
        right=ramp(u-473)*ramp(v-259+.042*(u-473))*ramp(302-.019*(u-473)-v)
        right*=1-ramp(17-((u-507)**2+(v-273)**2).sqrt())
        right*=1-ramp(524-u)*ramp(v-291)
        off=torch.maximum(left,right)[None,None].to(DT)
        regional=[]
        import torch.nn.functional as F
        ref=aligned.reshape_as(z).float()
        def smooth(a):return F.avg_pool2d(a,7,1,3,count_include_pad=False)
        def regions(rects):
            zone=torch.zeros_like(u+v)
            for x,y,r,b in rects:zone=torch.maximum(zone,ramp(u-x)*ramp(r-u)*ramp(v-y)*ramp(b-v))
            return zone[None,None]
        letters=regions([(72,199,131,218),(266,229,312,245),(213,284,281,302),(166,320,252,341),(266,390,320,411),(416,226,463,241),(492,303,525,333),(620,367,724,385),(376,356,420,372)])
        minor=regions([(56,330,143,349),(172,394,239,412),(391,260,445,273),(441,69,495,83),(490,257,522,290),(610,337,724,356)])
        minor=torch.maximum(minor,ramp(u-436)*ramp(526-u)*ramp(v-107-.34*(u-436))*ramp(127+.34*(u-436)-v))
        letters=torch.maximum(letters,torch.maximum(.78*minor,.83*off.float()))
        people=regions([(-4,334,20,422),(168,337,194,365),(249,333,265,369),(437,333,470,389),(438,365,449,380)])
        # Infer a local achromatic contrast direction from the scene itself.
        def mean_zone(f,mask):return (f*mask).sum((-2,-1),keepdim=True)/mask.sum().clamp(min=1)
        white=mean_zone(ref,regions([(298,476,315,522),(358,476,372,522)]))
        road=mean_zone(ref,regions([(326,476,341,522)]))
        axis=white-road
        def unit_brightness(f):return ((f-road)*axis).sum(1,keepdim=True)/axis.square().sum().clamp(min=1e-6)
        def diffuse(f):return F.avg_pool2d(f,3,1,1,count_include_pad=False)
        hot=regions([(299,29,325,55),(299,99,316,131),(285,146,318,168),(265,148,283,187),(289,173,311,193),(268,244,316,268),(282,267,320,284),(290,286,322,299),(395,32,413,64),(366,101,397,116),(380,162,409,182),(412,144,428,203),(366,199,392,230),(362,231,380,259),(433,15,454,44),(535,99,629,120)])
        small=regions([(53,330,143,347),(170,376,241,411),(168,321,249,339),(217,274,279,299),(76,196,128,216),(265,229,311,244),(413,225,461,240),(391,259,446,271),(440,66,497,81),(494,261,521,331),(614,332,717,352),(626,369,724,385),(628,388,724,404)])
        small=torch.maximum(small,ramp(u-436)*ramp(525-u)*ramp(v-106-.34*(u-436))*ramp(124+.34*(u-436)-v))
        light=torch.maximum(hot,small*.85)
        light=(light*.75+diffuse(light)*.25)*(1-off.float())
        desired=diffuse(unit_brightness(ref)).clamp(-.65,.45)*.70+.45
        far=regions([(299,28,326,55),(395,31,414,64),(365,99,398,117),(290,286,322,299),(285,267,324,284)])
        desired=desired-.035*hot-.10*far+.025*small
        light*=1-regions([(215,390,224,413)])
        detail=far
        numbers=regions([(268,391,319,409),(378,358,418,370),(625,368,724,385)])
        exposure=[]
        cross=regions([(298,476,315,522),(358,476,372,522)])
        tar=regions([(326,476,341,522)])
        street=((v-378)/65).clamp(0,1)[None,None]
        walkers=regions([(467,337,495,417),(525,337,559,410),(-5,340,18,407)])
        neutral=torch.maximum(street,walkers*.38)*(1-light)
        tint=[]
        glass=regions([(253,362,344,380),(282,383,301,392),(373,372,416,381)])
        background=regions([(433,334,469,370),(248,333,267,365),(325,333,361,350),(171,339,190,354)])
        turning=regions([(468,336,494,357)])
        recovery=[]
        dim=regions([(640,7,671,37),(448,165,475,191),(394,182,409,229),(365,313,393,328),(497,333,523,356),(52,330,144,347),(169,321,249,339),(170,397,239,411),(217,272,278,301),(615,332,715,349),(626,368,724,384)])*(1-off.float())
        bright=regions([(657,129,696,206),(365,99,398,117),(300,30,325,56)])
        disks=regions([(640,7,671,37),(448,165,475,191)])
        light=torch.maximum(light,dim*.78)
        desired=desired+.18*dim-.14*bright
        detail=torch.maximum(detail,bright*.25)
        glyphs=regions([(284,56,326,82),(268,243,318,269),(282,268,324,285),(389,244,447,272),(362,311,430,328)])
        footnotes=regions([(-4,325,54,338),(146,326,162,338),(308,343,331,348),(322,332,332,344)])
        light=torch.maximum(light,footnotes*.39)
        desired=desired+-.108*footnotes+.052*glyphs+.056*regions([(365,100,398,116)])
        glyphs*=(1-off.float())
        density=smooth(glyphs).clamp(min=.06)
        accents=[]
        metering=[]
        balance=[]
        rear=regions([(254,359,343,379)])
        portrait=regions([(464,332,497,462),(523,334,563,464)])*(1-letters)*(1-light)
        soft=regions([(394,182,409,229),(365,313,393,328),(497,333,523,356),(217,272,278,301)])
        light*=1-.44*soft
        desired=desired-.145*soft-.061*dim-.106*disks
        light*=1-.19*disks
        bright=torch.maximum(bright,disks*.36)
        red_person=torch.maximum(regions([(465,326,493,354)]),.60*regions([(460,326,499,466)]))
        red_steps=[]
        spans=regions([(265,244,320,268),(283,268,322,284),(285,284,319,307),(386,242,448,274),(366,102,398,117),(263,193,324,211),(312,217,324,250),(54,331,145,346),(0,294,40,309),(159,300,244,315),(539,302,596,316),(674,298,715,310)])
        cards=regions([(214,272,280,300),(166,321,248,339),(491,260,522,328),(497,332,519,355),(614,333,720,352),(626,368,725,384)])
        spans=spans*(1-off.float())
        cards=cards*(1-off.float())
        ref_luma=unit_brightness(ref)
        emission=[]
        clear_glass=regions([(289,355,343,379)])
        guidance_trace=[]
        photo_steps=[]
        actors=regions([(433,329,496,459),(522,332,564,463),(-6,330,21,423),(167,338,192,364),(250,332,272,380)])
        vehicles=regions([(248,347,364,431),(353,278,432,382),(552,357,613,424)])
        local_photo=torch.maximum(actors,torch.maximum(.68*vehicles,.76*street))*(1-letters)*(1-light)
        margin=regions([(460,463,500,478)])
        margins=[]
        press=regions([(36,306,153,329)])
        daily=regions([(55,330,143,347)])
        red_lamp=regions([(513,68,584,89),(103,105,153,130)])
        jade_lamp=regions([(585,185,613,222),(148,174,207,194)])
        lamp_log=[]
        transfer=regions([(304,329,336,351)])
        preserve_steps=[]
        torso_bands=[
            regions([(463,327,496,359)]),regions([(459,358,499,409)]),regions([(462,408,499,443)]),
            regions([(520,330,557,359)]),regions([(511,358,561,410)]),regions([(511,409,567,444)])]
        alignment=[]
        # Per-panel metering for the smaller stacked adverts.
        back_panels=[regions([b]) for b in [(366,101,397,116),(269,245,317,267),(283,269,321,284),(290,285,322,298),(391,246,446,271)]]
        # Match each distant board to a better resolved light of a similar palette.
        back_lamps=[regions([b]) for b in [(237,13,262,65),(106,110,190,135),(150,171,223,196),(543,145,612,162),(110,45,178,67)]]
        # Meter the higher signs inside their own visible margins.
        back_panels.extend(regions([b]) for b in [(396,32,414,63),(381,65,419,89),(391,118,436,141),(285,146,319,168),(266,149,284,188)])
        back_lamps.extend(regions([b]) for b in [(443,52,489,74),(523,19,586,35),(110,45,178,67),(28,65,72,148),(443,52,489,74)])
        back_panels.extend(regions([b]) for b in [[293,173,311,195],[379,163,410,182],[412,145,429,204],[394,183,409,230],[367,199,392,211],[371,212,392,231],[360,219,370,236],[363,237,379,245],[364,247,380,258],[384,235,402,242],[373,260,387,271],[361,265,370,273],[354,260,360,272],[444,301,457,316],[462,297,470,310]])
        back_lamps.extend(regions([b]) for b in [[237,13,262,65],[168,322,239,338],[27,60,72,142],[237,13,262,65],[27,60,72,142],[106,110,190,135],[112,6,178,20],[150,171,223,196],[150,171,223,196],[27,60,72,142],[110,45,178,67],[110,45,178,67],[81,185,129,213],[106,110,190,135],[106,110,190,135]])
        lamp_stats=[]
        back_ev=[]
        high_neon=regions([(0,2,321,153),(7,152,257,222),(265,145,319,289),(379,24,470,215),(432,3,724,238),(361,214,455,272)])
        high_neon*=1-off.float()
        high_neon*=1-.7*regions([(363,96,414,185),(289,150,312,193)])
        flat_steps=[]
        # Regions of masonry, metal supports and windows between sign faces.
        flat_area=regions([(80,139,134,168),(138,224,257,249),(195,214,249,225),
                           (482,155,517,186),(543,181,574,190),(490,242,577,253),
                           (571,182,581,225),(605,186,620,215)])
        flat_area*=1-off.float()
        flat_area*=1-torch.maximum(light,letters).clamp(0,1)
        neon_log=[]
        # Decompose the edit within each distant board along its own light shift.
        fascia=[regions([(435,17,453,45)])]
        def slant(x,y,r,b,k):
            return (ramp(u-x)*ramp(r-u)*ramp(v-y-k*(u-x))*ramp(b+k*(u-x)-v))[None,None]
        fascia.append(slant(537,104,630,122,-.09))
        emblem=slant(146,195,161,210,-.08)
        band=slant(145,195,231,209,-.08)
        fascia_log=[]
        corrections=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            p=forward(composition)
            if 8<=n<=21:
                neon_p=forward(pos)
                rate_neon=.97*min(1.,(n-7)/3.,(22-n)/3.)
                p=torch.lerp(p,neon_p,(rate_neon*high_neon).to(DT))
                neon_log.append([n+1,rate_neon])
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(neg)
                if 1<=n<=14:
                    flat_q=forward(flat_sign)
                    flat_rate=.88*min(1.,(15-n)/4.)
                    q=torch.lerp(q,flat_q,(flat_rate*flat_area).to(DT))
                    flat_steps.append([n+1,flat_rate])
                if n<17 or n%3==0:
                    m=forward(matte)
                    regional.append(n+1)
                    p=torch.lerp(p,m,off)
                if 2<=n<19:
                    h=forward(photo)
                    if n<14:
                        red_h=forward(left_photo)
                        h=torch.lerp(h,red_h,red_person.to(DT))
                        red_steps.append(n+1)
                    mix=torch.maximum(portrait*(.6 if n<6 else .85),local_photo*max(0.,min(1.,(n-5)/4.)))
                    photo_steps.append(n+1)
                    p=torch.lerp(p,h,mix.to(DT))
                    cfg=j['cfg_scale']-.8*mix
                else:
                    cfg=torch.full_like(local_photo,j['cfg_scale'])
                if 4<=n<16:
                    base_p=forward(preserve)
                    p=torch.lerp(p,base_p,(.76*transfer).to(DT))
                    preserve_steps.append(n+1)
                if n<18:
                    suppression=-.58*clear_glass*min(1.,(18-n)/4.)
                    cfg=1+(cfg-1)*(1-suppression)
                    guidance_trace.append([n+1,float(mean_zone(cfg,clear_glass))])
                if n>=6:
                    delta=(p-q).float()
                    latent=z.float()-float(t0.item())*.001*p.float()
                    approx=diffuse(latent)
                    along=(diffuse(delta)*approx).sum(1,keepdim=True)/approx.square().sum(1,keepdim=True).clamp(min=1)
                    blocked=approx*along.clamp(max=0)
                    rate=min(1.,(n-5)/6.)
                    guided=(cfg-1.)*((1-.21*rate)*delta-.47*rate*blocked)
                    balance.append([n+1,float(delta.square().mean().sqrt()),float(blocked.square().mean().sqrt())])
                    p=(p.float()+guided).to(DT)
                else:
                    p=q+cfg.to(DT)*(p-q)
            if 5<=n<=17:
                # Match spatial departures from the local mean in each band,
                # keeping the scene's predicted contrast and the DC per channel.
                x0=z.float()-(float(t0.item())/1000.)*p.float()
                change_pose=torch.zeros_like(x0)
                for zone in torso_bands:
                    source=ref-mean_zone(ref,zone)
                    current=x0-mean_zone(x0,zone)
                    ratio=((.06+mean_zone(current.square(),zone).mean())/(.06+mean_zone(source.square(),zone).mean())).sqrt().clamp(.68,1.35)
                    shift=(source*ratio-current).clamp(-1.6,1.6)
                    change_pose+=zone*(shift-mean_zone(shift,zone))
                pose_gain=.107*min(1.,(n-4)/3.,(18-n)/4.)
                displacement=change_pose*pose_gain
                alignment.append([n+1,pose_gain,float(displacement.abs().max()),float(displacement.square().mean().sqrt())])
            if 8<=n<=26:
                sigma=float(t0.item())/1000.
                clean=z.float()-sigma*p.float()
                diff=ref-clean
                base=smooth(diff)
                anchor=(diff-.73*base).clamp(-1.9,1.9)
                strength=people*(.04 if n<19 else 0.)+letters*(.075 if n<18 else .245)
                dz=anchor*strength
                # Remove the smoothed component along the inferred luminance axis.
                high=diff-.62*diffuse(diff)
                high=high-axis*((diffuse(high)*axis).sum(1,keepdim=True)/axis.square().sum().clamp(min=1e-6))
                extra=detail*(.012 if n<18 else .055)+numbers*(.025 if n<19 else .16)
                dz=dz+high.clamp(-1.55,1.55)*extra
                if n>=13:
                    level=diffuse(unit_brightness(clean))
                    change=(desired-level).clamp(0,.92)*light
                    bump=axis*change*(.115 if n<20 else .205)
                    exposure.append([n+1,float(change.mean()),float(bump.square().mean().sqrt()),float((level*light).sum()/light.sum())])
                    over=(level-.37).clamp(0,.76)*bright
                    reduce=axis*over*(.031 if n<19 else .055)
                    metering.append([n+1,float(over.max()),float((change*dim).sum()/dim.sum())])
                    dz=dz+bump-reduce
                    if 15<=n<=25:
                        # Directional local contrast about each predicted, lit surface.
                        fine_luma=unit_brightness(clean)
                        source_detail=(ref_luma-diffuse(ref_luma)).clamp(-.42,.42)
                        lit_detail=(fine_luma-level).clamp(-.5,.5)
                        contrast=(1.18*source_detail-lit_detail).clamp(-.30,.30)
                        a_gain=(.39-level).clamp(0,.30)*.072+.075*contrast
                        headroom=((.72-fine_luma)/.48).clamp(0,1)
                        pale=((source_detail+.14)/.25).clamp(0,1)
                        b_gain=(.66-level).clamp(0,.28)*.049*headroom*pale+.036*contrast
                        lift=spans*a_gain+cards*b_gain
                        dz=dz+axis*lift
                        emission.append([n+1,float((spans*a_gain).sum()/spans.sum()),float((cards*b_gain).sum()/cards.sum()),float(lift.abs().max())])
                    if 14<=n<=25:
                        # Only channel means from illuminated signs in this step, no spatial transfer.
                        for panel, exemplar in ((press,red_lamp),(daily,jade_lamp)):
                            gap=mean_zone(clean,exemplar)-mean_zone(clean,panel)
                            ev=(gap*axis).sum()/axis.square().sum().clamp(min=1.e-6)
                            chromatic=(gap-axis*ev).clamp(-.86,.86)
                            positive=(ev+.075).clamp(.015,.38)
                            add=panel*(axis*.138*positive+chromatic*.084)
                            dz=dz+add
                            lamp_log.append([n+1,float(ev),float(positive),float(add.abs().max())])
                    beam=.63*(white-mean_zone(clean,cross))+.37*(road-mean_zone(clean,tar))
                    chroma=beam-axis*(beam*axis).sum()/axis.square().sum().clamp(min=1e-6)
                    shift=chroma.clamp(-.66,.66)*neutral*(.021 if n<19 else .048)-axis*.017*street*(1-light)
                    tint.append([n+1,float(chroma.norm()),float(shift.square().mean().sqrt())])
                    dz=dz+shift
                if n>=10:
                    # Separate the shape error from the local illumination shift.
                    def structure(area):
                        local=smooth(diff*area)/smooth(area).clamp(min=.035)
                        return (diff-.88*local-.10*base).clamp(-1.7,1.7)
                    fade=max(0.,min(1.,(26-n)/6))
                    peak=(unit_brightness(clean)-diffuse(unit_brightness(clean))-.082).clamp(0,.55)
                    fixed=structure(glass)*glass*(1-rear)*(.095 if n<18 else .205)*fade
                    fixed=fixed-.19*axis*rear*peak
                    if n<21:
                        fixed=fixed+structure(background)*background*(.086 if n<17 else .042)
                        # No separate face alignment.
                    if n>=14:
                        excess=(diffuse(unit_brightness(clean))-diffuse(unit_brightness(ref))-.12).clamp(0,.74)
                        fixed=fixed-.132*axis*excess*background
                    recovery.append([n+1,float(fixed.square().mean().sqrt()),float((fixed*glass).abs().max())])
                    dz=dz+fixed
                if n>=12:
                    # Normalize source microcontrast to the predicted exposure per sign.
                    def local_avg(x):return smooth(x*glyphs)/density
                    a=ref-local_avg(ref)
                    b=clean-local_avg(clean)
                    gain=((local_avg(b.square().mean(1,keepdim=True))+.04)/(local_avg(a.square().mean(1,keepdim=True))+.04)).sqrt().clamp(.91,1.34)
                    error=(gain*a-b).clamp(-1.9,1.9)
                    repair=glyphs*(error-local_avg(error)*.75)*(.077 if n<18 else .285)
                    accents.append([n+1,float(repair.square().mean().sqrt()),float((gain*glyphs).sum()/glyphs.sum())])
                    dz=dz+repair
                if n<=17:
                    outline=(diff-.87*base).clamp(-1.45,1.45)*margin
                    pull=.143*min(1.,(18-n)/4.)*outline
                    dz=dz+pull
                    margins.append([n+1,float(pull.square().mean().sqrt()),float(pull.abs().max())])
                if 15<=n<=26:
                    # Measure local relative luminance in native latent coordinates only.
                    # Limit glare over printed ground before increasing stroke contrast.
                    l_after=unit_brightness(clean+dz)
                    for ix,panel in enumerate(back_panels):
                        center=mean_zone(ref_luma,panel)
                        ground=ref_luma-center
                        width=mean_zone(ground.square(),panel).clamp(min=.012).sqrt()
                        expected=(ground/width).clamp(-1.25,1.35)
                        current_ev=mean_zone(l_after,panel)
                        above=(current_ev-(.26 if ix==0 else .31)).clamp(0,.52)
                        hollow=(-expected).clamp(0,1)
                        guard=(l_after+.20).clamp(0,.6)/.6
                        drop=(.060+.100*hollow)*above*guard
                        gap=(.195*expected-(l_after-current_ev)).clamp(-.30,.22)
                        adjustment=(.068*gap-drop)*panel
                        if ix>=10:adjustment=adjustment*.64
                        if ix==11:adjustment=adjustment*.58
                        if ix==20:adjustment=adjustment-.012*panel
                        if ix in (6,8):adjustment=.45*adjustment+.012*panel
                        dz=dz+axis*adjustment
                        if n>=17:
                            # Keep the learned mean illumination per board, move its local
                            # shape and color fluctuations toward the VAE reference.
                            r_bar=mean_zone(ref,panel)
                            q=clean+dz
                            q_bar=mean_zone(q,panel)
                            ref_centered=ref-r_bar
                            pred_centered=q-q_bar
                            ev_gap=((q_bar-r_bar)*axis).sum()/axis.square().sum().clamp(min=1e-6)
                            chroma_gap=q_bar-r_bar-axis*ev_gap
                            donor=back_lamps[ix]
                            d0=mean_zone(ref,donor)
                            d1=mean_zone(clean,donor)
                            amp0=mean_zone((ref-d0).square(),donor)
                            amp1=mean_zone((clean-d1).square(),donor)
                            transfer_gain=((amp1+.065)/(amp0+.065)).sqrt().clamp(.97,1.60)
                            target_gain=(.37+.74*transfer_gain)
                            # Share only board averages and channel-wise spread.
                            offset=d1-d0
                            donor_ev=(offset*axis).sum()/axis.square().sum().clamp(min=1e-6)
                            donor_color=offset-axis*donor_ev
                            residual=(donor_color*.87-chroma_gap).clamp(-.62,.62)
                            shift=(target_gain*ref_centered-pred_centered).clamp(-1.4,1.4)
                            lamp_stats.append([n+1,ix,float(target_gain.mean()),float(residual.norm()),float(donor_ev)])
                            kept=shift-mean_zone(shift,panel)
                            force=(.125 if n<22 else .395)
                            # Limit panel exposure against this step's nearby matched sign.
                            ceiling=(.175+.72*donor_ev).clamp(.15,.335)
                            if ix>=5:
                                ceiling=ceiling.clamp(min=.235,max=.3)
                                force=force*.79
                                if ix in (6,8):
                                    force=force*.38
                                    ceiling=ceiling.clamp(min=.41)
                            if ix>=10:
                                force=force*.72
                                ceiling=ceiling.clamp(min=.335 if ix in (11,12,22) else .28)
                            if ix==11:
                                force=force*.42
                                ceiling=ceiling.clamp(min=.445)
                            if ix==20:
                                force=force*1.62
                                ceiling=ceiling.clamp(max=.202)
                            if ix==0:ceiling=ceiling.clamp(min=.355)
                            glare=(mean_zone(unit_brightness(q),panel)-ceiling).clamp(0,.29)
                            lamp_stats[-1].extend([float(ceiling),float(glare)])
                            dz=dz+force*panel*(kept+.35*residual-.78*axis*glare)
                        back_ev.append([n+1,ix,float(current_ev),float(above),float(mean_zone(adjustment,panel))])
                if 16<=n<=26:
                    for index_f,area_f in enumerate(fascia):
                        shift_f=clean+dz-ref
                        lamp_f=mean_zone(shift_f,area_f)
                        changed_f=shift_f-lamp_f
                        along_f=(changed_f*lamp_f).sum(1,keepdim=True)/(lamp_f.square().sum(1,keepdim=True)+.045)
                        retain_f=lamp_f*along_f.clamp(-.72,1.32)
                        strokes_f=ref-mean_zone(ref,area_f)
                        correct_f=(.14*strokes_f+.85*retain_f-changed_f).clamp(-1.25,1.25)
                        step_f=(.13 if n<21 else .38)*area_f*(correct_f-mean_zone(correct_f,area_f))
                        dz=dz+step_f
                        fascia_log.append([n+1,index_f,float(lamp_f.norm()),float(step_f.abs().max())])
                if 16<=n<=26:
                    # Recover the small logo from its original aligned encoding under
                    # the illumination of the rest of this sign's caption strip.
                    change_e=clean+dz-ref
                    glow_e=mean_zone(change_e,band*(1-emblem))
                    pull_e=(.76*glow_e-change_e).clamp(-1.7,1.7)
                    dz=dz+(.23 if n<22 else .62)*emblem*pull_e
                corrections.append((n+1,sigma,float(dz.square().mean().sqrt())))
                z=(scheduler.step(p,t0,z).float()+dz).to(DT)
            else:
                z=scheduler.step(p,t0,z)
            if 5<=n<=17:
                z=(z.float()+displacement).to(DT)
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
    return dict(fascia_log=fascia_log,lamp_stats=lamp_stats,back_ev=back_ev,alignment=alignment,lamp_log=lamp_log,margins=margins,guidance_trace=guidance_trace,emission=emission,edit_switch=14,late_edit_px=list(reference.size),accents=accents,balance=balance,metering=metering,recovery=recovery,tint=tint,exposure=exposure,axis_norm=float(axis.norm()),vae_encodes=2,reference_shape=list(aligned.shape),latent_deltas=corrections,regional=regional,encodes=8,flat_steps=flat_steps,neon_log=neon_log,preserve_steps=preserve_steps,red_steps=red_steps,photo_steps=photo_steps,edit_shape=list(edit.shape),input_px=list(im.size),resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1)+len(regional)+len(photo_steps)+len(red_steps)+len(preserve_steps)+len(neon_log)+len(flat_steps),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
