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
    resample_start=time.monotonic()
    hash_in=sha(src.tobytes())
    im=src.resize((1280,960),Image.Resampling.BICUBIC)
    samples=[dict(step=0,kind='input_resample',before=hash_in,after=sha(im.tobytes()),seconds=time.monotonic()-resample_start)]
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
        torch.cuda.synchronize(0)
        extra_start=time.monotonic()
        late=encode(text,proc,j['late_prompt'])
        torch.cuda.synchronize(0)
        extra_time=time.monotonic()-extra_start
        def digest(tensor):
            return sha(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        condition=dict(switched_at=j['switch'],space='regional',regional=[],extra_seconds=extra_time,
                       embeddings=[digest(e) for e in (pos,late,neg)],applied=[])
        torch.cuda.synchronize(0)
        tail_tick=time.monotonic()
        finish=encode(text,proc,j['finish_prompt'])
        torch.cuda.synchronize(0)
        condition['finish']=dict(seconds=time.monotonic()-tail_tick,embedding=digest(finish),start=j['finish_at'],steps=[])
        color_tick=time.monotonic()
        color=encode(text,proc,j['color_prompt'])
        torch.cuda.synchronize(0)
        condition['color']=dict(seconds=time.monotonic()-color_tick,embedding=digest(color),steps=[])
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
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[local_edit],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        assert edit.shape==z.shape
        ref=edit.float()
        import torch.nn.functional as F
        def smooth(x):
            return F.avg_pool2d(x,5,1,2,count_include_pad=False)
        yy=(torch.arange(120,device=z.device)[:,None]+.5)*543/120
        xx=(torch.arange(160,device=z.device)[None,:]+.5)*724/160
        def box(l,t,r,b,fade=5.):
            return ((torch.minimum(torch.minimum(xx-l,r-xx),torch.minimum(yy-t,b-yy))/fade+.5).clamp(0,1))
        # Source-coordinate regions only; all samples come from current image condition.
        areas=[(25,211,185,275),(533,220,695,279),(335,199,386,212),(275,238,444,267),
               (12,296,66,314),(0,319,22,363),(16,323,107,344),(22,364,100,404),
               (624,295,671,313),(608,326,699,347),(617,364,700,402),
               (146,299,222,319),(133,334,176,353),(144,363,219,399),
               (476,297,553,316),(472,328,510,346),(484,353,552,387),
               (244,452,291,471),(242,482,290,501),(267,376,296,389),(421,376,451,389),
               (266,278,453,299)]
        mask=torch.stack([box(*b,7.) for b in areas]).amax(0)
        mask=torch.maximum(mask,box(25,195,185,217,6.))
        mask=torch.maximum(mask,box(536,202,694,224,6.))
        mask=torch.maximum(mask,box(505,345,524,356,5.))
        car=box(554,286,724,415,19.)
        crowd=box(298,305,411,372,10.)
        left=box(300,333,324,401,9.)
        edge=box(699,291,745,419,10.)
        middle=box(365,355,392,439,9.)
        fronts=box(325,370,379,492,10.).maximum(box(388,359,448,472,10.))
        locked=torch.maximum(crowd,torch.maximum(left,middle))
        detail=torch.stack([box(*b,5.) for b in [(124,353,146,381),(217,361,239,389),(457,355,484,379),(546,355,568,379),
                   (153,352,213,361),(480,348,549,355),(334,471,366,496),(333,390,359,400),(361,426,376,447)]]).amax(0)
        face=box(301,330,323,348,6.)
        shape=torch.stack([box(*b,8.) for b in [(227,425,294,459),(226,455,301,503),(418,412,447,469),(303,330,323,356),(349,314,364,345),
               (358,323,382,351),(554,309,610,352),(331,367,362,392)]]).amax(0)
        luggage=box(210,412,310,541,14.)
        equipment=torch.stack([luggage,box(18,320,111,421,12.),box(608,319,706,422,12.),
            box(263,361,301,420,10.),box(418,362,456,422,10.)]).amax(0)
        orange=box(339,347,361,383,7.)
        support=torch.stack([box(321,406,339,450,9.),box(332,471,363,498,9.),
                     box(369,396,391,441,7.),box(363,323,383,360,8.)]).amax(0)
        release=torch.stack([.84*box(302,332,323,351,8.),.94*box(354,486,371,497,6.),
                             .47*box(335,370,359,391,8.)]).amax(0)
        torch.cuda.synchronize(0)
        edit_tick=time.monotonic()
        diffuse=torch.maximum(box(213,497,308,539,12.),box(224,442,300,503,10.))*(1-mask)
        rail=box(0,398,724,550,14.)*((((xx-362.).abs()-.94*(yy-395)-110)/14.+.5).clamp(0.,1.))
        wall=box(570,394,727,536,12.)*((.68*(xx-570.)+430.-yy)/10.+.5).clamp(0.,1.)
        rail=rail*(1.-wall)
        cloth=torch.stack([box(*b,8.) for b in [(395,377,427,412),(399,414,421,458)]]).amax(0)
        stalls=torch.stack([box(*b,6.) for b in [(18,402,42,419),(679,399,704,420)]]).amax(0)
        diffuse=torch.stack([diffuse,.67*rail,.68*cloth,.90*stalls]).amax(0)*(1-mask*(1-luggage))
        softened=(ref+.78*diffuse*(F.avg_pool2d(ref,3,1,1,count_include_pad=False)-ref)).to(DT)
        assert softened.shape==edit.shape and torch.isfinite(softened).all()
        mod=dict(before=digest(edit),after=digest(softened),region=digest(diffuse),applied=[])
        torch.cuda.synchronize(0)
        mod['seconds']=time.monotonic()-edit_tick
        condition['edit_filter']=mod
        controls=[]
        ground=box(329,468,362,516,9.)
        condition['ground']=dict(region=digest(ground),steps=[])
        stance=torch.stack([box(329,365,363,401,10.),box(320,391,370,449,10.),
                            box(328,443,363,516,9.)]).amax(0)
        ends=torch.stack([box(322,405,338,448,7.),box(330,472,364,499,8.),
                          box(362,374,396,406,7.),box(370,398,391,437,7.)]).amax(0)
        stance=stance+ends
        lamp=torch.maximum(box(20,126,105,181,26.),box(644,123,658,175,9.))
        glass=box(223,298,238,322,9.)*(1.-mask)
        condition['catchlight']=dict(region=digest(torch.stack([lamp,glass])),steps=[])
        condition['stance']=dict(region=digest(stance),steps=[])
        center=box(290,299,451,504,23.)
        spectrum=(1-mask)*(1-center)
        condition['bands']=dict(region=digest(spectrum),steps=[])
        color_weight=torch.stack([box(324,413,338,447,8.),box(68,341,100,359,6.)]).amax(0)*(1.-mask)
        finish_weight=torch.stack([box(395,448,446,475,14.),box(406,463,491,523,22.),
                                   box(22,341,66,360,7.)]).amax(0)*(1.-mask)*(1.-color_weight)
        trend_region=torch.stack([box(335,369,358,393,7.),box(301,330,323,351,7.),
             box(324,411,338,448,7.),box(358,412,377,444,7.),box(332,469,362,495,8.),
             box(333,397,359,468,8.)]).amax(0)*(1.-mask)
        condition['trend']=dict(region=digest(trend_region),steps=[])
        self_region=torch.stack([box(326,393,338,410,6.),box(356,393,366,410,6.),
                    box(335,447,345,469,5.),box(348,445,358,466,5.)]).amax(0)*(1.-mask)
        self_region=torch.maximum(self_region,box(189,319,229,351,8.)*(1.-mask))
        condition['self_edit']=dict(region=digest(self_region),steps=[])
        orth_zone=torch.stack([box(335,370,357,391,5.),box(325,426,336,445,5.),
            box(362,420,374,440,5.),box(333,474,361,494,6.)]).amax(0)*(1.-mask)
        condition['orth']=dict(region=digest(orth_zone),steps=[])
        wheel_floor=box(292,520,299,529,4.)
        condition['wheel_floor']=dict(region=digest(wheel_floor),steps=[])
        previous_clean=None
        heel_weight=finish_weight*box(365,430,510,550,10.)
        assert torch.all(finish_weight+color_weight<=1.00001)
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            use_late=n+1>=j['switch']
            adjust=13<=n<=24
            local_edit=softened if adjust else edit
            mod['applied'].append(int(adjust))
            if 13<=n<=24:
                assert previous_clean is not None
                torch.cuda.synchronize(0)
                self_tick=time.monotonic()
                alpha=.59*min(1.,(n-12)/3.,(25-n)/3.)
                pull=(previous_clean-local_edit.float()).clamp(-1.5,1.5)
                local_edit=(local_edit.float()+alpha*self_region*pull).to(DT)
                assert torch.isfinite(local_edit).all()
                signature=digest(local_edit)
                del pull
                torch.cuda.synchronize(0)
                condition['self_edit']['steps'].append([n+1,alpha,signature,time.monotonic()-self_tick])
            p=forward(late if use_late else pos)
            if n+1 in j['regions']:
                torch.cuda.synchronize(0)
                extra_tick=time.monotonic()
                alternate=forward(finish)
                selected=heel_weight if n+1<j['color_at'] else finish_weight
                delta_finish=(alternate.float()-p.float())*selected
                del alternate
                torch.cuda.synchronize(0)
                condition['regional'].append([n+1,time.monotonic()-extra_tick,digest(selected)])
                condition['finish']['steps'].append(n+1)
                if n+1<j['color_at']:
                    p=(p.float()+delta_finish).to(DT)
                    del delta_finish
                else:
                    torch.cuda.synchronize(0)
                    color_tick=time.monotonic()
                    color_result=forward(color)
                    mixed=torch.lerp(p.float(),color_result.float(),color_weight)
                    p=(mixed+delta_finish).to(DT)
                    del color_result,mixed,delta_finish
                    torch.cuda.synchronize(0)
                    condition['color']['steps'].append([n+1,time.monotonic()-color_tick,digest(color_weight)])
            condition['applied'].append(int(use_late))
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(neg)
                if 6<=n<=23:
                    guidance=j['cfg_scale']+1.25*equipment*(1-mask)-.85*orange
                    contrast=p-q
                    p=q+guidance.to(q.dtype)*contrast
                    if 7<=n<=21:
                        torch.cuda.synchronize(0)
                        band_tick=time.monotonic()
                        delta=contrast.float()
                        d3=F.avg_pool2d(delta,3,1,1,count_include_pad=False)
                        d9=F.avg_pool2d(delta,9,1,4,count_include_pad=False)
                        envelope=min(1.,(n-6)/3.,(22-n)/4.)
                        correction=spectrum*envelope*(1.30*(d3-d9)+.75*(delta-d3))
                        p=(p.float()+correction).to(p.dtype)
                        rms=float(correction.square().mean().sqrt())
                        torch.cuda.synchronize(0)
                        condition['bands']['steps'].append([n+1,envelope,rms,time.monotonic()-band_tick])
                        del delta,d3,d9,correction
                    del contrast
                else:
                    p=q+j['cfg_scale']*(p-q)
            if n>=3:
                sig=float(scheduler.sigmas[n])
                assert 0<sig<=1.01
                clean=z.float()-sig*p.float()
                residual=ref-clean
                base=smooth(residual)
                strength=max(0.,min(1.,(n-10)/8))
                shift=strength*mask*(.80*(residual-base)+.10*base)
                early=max(0.,min(1.,(20-n)/6))
                shift+=early*.48*car*(.65*base+.35*residual)
                avg3=F.avg_pool2d(residual,3,1,1,count_include_pad=False)
                fine=residual-avg3
                decay=max(0.,min(1.,(19-n)/5))
                shift+=decay*(.60*locked+.25*fronts*(1-locked))*(.78*avg3+.22*base+.20*fine)*(1-.55*face)
                shift+=max(.0,min(1.,(25-n)/6))*.52*detail*(residual-.25*base)*(1-mask)
                seal=max(0.,min(1.,(23-n)/7))*shape
                shift=shift*(1-seal)+seal*(.64*residual+.08*base)
                blend=luggage*(1-mask)*seal
                shift=shift*(1-blend)+blend*(.42*avg3+.08*fine)
                anchor=orange*max(0.,min(1.,(23-n)/6))
                shift=shift*(1-anchor)+anchor*(.63*avg3+.19*fine)
                if n in (4,6,8):
                    torch.cuda.synchronize(0)
                    stance_tick=time.monotonic()
                    ds=sig-float(scheduler.sigmas[n+1])
                    assert 0<ds<sig
                    displacement=(.38*residual+.62*avg3).clamp(-1.4,1.4)
                    push=stance*displacement*((1.-sig)*(.31 if n<8 else .18)*sig/ds)
                    shift+=push
                    stance_rms=float((push*ds/sig).square().mean().sqrt())
                    torch.cuda.synchronize(0)
                    condition['stance']['steps'].append([n+1,stance_rms,time.monotonic()-stance_tick])
                    del push,displacement
                if n in (8,10,12):
                    torch.cuda.synchronize(0)
                    foot_tick=time.monotonic()
                    ds=sig-float(scheduler.sigmas[n+1])
                    assert 0<ds<sig
                    bounded=(.52*residual+.48*avg3).clamp(-1.,1.)
                    impulse=ground*bounded*(.38*(1.-sig)*sig/ds)
                    shift+=impulse
                    foot_rms=float((impulse*ds/sig).square().mean().sqrt())
                    torch.cuda.synchronize(0)
                    condition['ground']['steps'].append([n+1,foot_rms,time.monotonic()-foot_tick])
                    del impulse,bounded
                if n in (13,16,19):
                    # Bounded correction to current clean prediction before scheduler integration.
                    ds=sig-float(scheduler.sigmas[n+1])
                    assert 0<ds<sig
                    move_clean=(.72*residual+.28*avg3).clamp(-1.2,1.2)
                    scale=(1.-sig)*(.25 if n<19 else .14)
                    shift+=support*move_clean*(scale*sig/ds)
                    del move_clean
                if n>=10:
                    shift*=1.-release*min(1.,(n-9)/3)
                if n in (9,13,17,21):
                    torch.cuda.synchronize(0)
                    catch_tick=time.monotonic()
                    ds=sig-float(scheduler.sigmas[n+1])
                    assert 0<ds<sig
                    shape_error=(residual-base).clamp(-1.2,1.2)
                    color_error=base.clamp(-1.,1.)
                    local=lamp*(.47*shape_error+.145*color_error)+glass*(.49*shape_error+.22*color_error)
                    step_push=(1.-sig)*local*(.55 if n==21 else 1.)
                    shift+=step_push*(sig/ds)
                    catch_rms=float(step_push.square().mean().sqrt())
                    torch.cuda.synchronize(0)
                    condition['catchlight']['steps'].append([n+1,catch_rms,time.monotonic()-catch_tick])
                    del shape_error,color_error,local,step_push
                if 16<=n<=24:
                    torch.cuda.synchronize(0)
                    orth_tick=time.monotonic()
                    guide=ref-F.avg_pool2d(ref,3,1,1,count_include_pad=False)
                    detail_gain=-fine
                    axis=guide.square().sum(1,keepdim=True).clamp_min(1.e-6)
                    novel=detail_gain-guide*((detail_gain*guide).sum(1,keepdim=True)/axis)
                    envelope=min(1.,(n-15)/3.,(25-n)/3.)
                    fraction=sig/(sig-float(scheduler.sigmas[n+1]))
                    boost=.086*envelope*orth_zone*novel.clamp(-.48,.48)
                    shift+=boost*fraction
                    orth_rms=float(boost.square().mean().sqrt())
                    del guide,detail_gain,axis,novel,boost
                    torch.cuda.synchronize(0)
                    condition['orth']['steps'].append([n+1,orth_rms,time.monotonic()-orth_tick])
                if 18<=n<=25:
                    torch.cuda.synchronize(0)
                    floor_tick=time.monotonic()
                    across=.5*(clean.roll(2,3)+clean.roll(-2,3))
                    ds=sig-float(scheduler.sigmas[n+1])
                    assert 0<ds<sig
                    damp=wheel_floor*.27*(across-clean).clamp(-.70,.70)
                    shift+=damp*(sig/ds)
                    rms=float(damp.square().mean().sqrt())
                    del damp,across
                    torch.cuda.synchronize(0)
                    condition['wheel_floor']['steps'].append([n+1,rms,time.monotonic()-floor_tick])
                del avg3,fine
                if 12<=n<=25:
                    torch.cuda.synchronize(0)
                    trend_tick=time.monotonic()
                    if previous_clean is not None:
                        trend=clean-previous_clean
                        trend_detail=trend-F.avg_pool2d(trend,3,1,1,count_include_pad=False)
                        ds=sig-float(scheduler.sigmas[n+1])
                        assert 0<ds<sig
                        increment=.29*trend_region*trend_detail.clamp(-.23,.23)*min(1.,(n-12)/3.,(26-n)/3.)
                        shift+=increment*(sig/ds)
                        trend_rms=float(increment.square().mean().sqrt())
                        del trend,trend_detail,increment
                    else:
                        trend_rms=0.
                    previous_clean=clean.detach()
                    torch.cuda.synchronize(0)
                    condition['trend']['steps'].append([n+1,trend_rms,time.monotonic()-trend_tick])
                shift+=.68*edge*(.5*base+.5*residual)
                p=(p.float()-shift/sig).to(p.dtype)
                controls.append([n+1,sig,float(shift.square().mean().sqrt())])
                del clean,residual,base,shift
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
    return dict(condition_policy=condition,events=samples,velocity_adjustments=controls,condition_shape=list(edit.shape),resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1)+len(condition['regional'])+len(condition['color']['steps']),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
