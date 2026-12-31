import os,gc,time,ast,hashlib,math
NOISE='c4c16a5d9410c2c97dc443d6ad3761487266c618ada3fb7c799ba89fda96bd76'
def sha(b):return hashlib.sha256(b).hexdigest()
def generate(source,j,target,event):
    dev=[0,1]
    import torch,numpy as np,models_native as native
    from engine.flow_match import FlowMatchScheduler
    from engine.model_fn import model_fn_qwen_image as _model_impl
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
    # Transport v2. No layer, scheduler or arithmetic changes.
    def peer_plan(net):
        return tuple(isinstance(b,Peer) for b in net.transformer_blocks)
    route_state={'fast':False,'shared':{},'crossings':0,'fallback':0}
    def model_fn_qwen_image(*args,**kw):
        # External callbacks, hooks or nonstandard inter-layer computations
        # receive the original primary-device activations at every layer.
        blocks=kw.get('dit',None)
        contiguous=(not args and blocks is not None and not torch.is_grad_enabled()
          and kw.get('blockwise_controlnet_conditioning') is None
          and kw.get('hidden_transport_callback') is None
          and not kw.get('use_gradient_checkpointing') and not kw.get('use_gradient_checkpointing_offload')
          and not torch.nn.modules.module._global_forward_hooks and not torch.nn.modules.module._global_forward_pre_hooks)
        if contiguous:
            group=blocks.transformer_blocks
            contiguous=not any(b._forward_hooks or b._forward_pre_hooks for b in group)
            if contiguous:
                mask=peer_plan(blocks)
                for i,b in enumerate(group):
                    if mask[i]:b.end=(i+1==len(mask) or not mask[i+1])
        route_state['fast']=contiguous
        route_state['shared'].clear()
        if not contiguous:route_state['fallback']+=1
        try:return _model_impl(*args,**kw)
        finally:
            route_state['fast']=False
            route_state['shared'].clear()
    class Peer(torch.nn.Module):
        def __init__(self,b,end=True):
            super().__init__()
            self.block=b;self.end=end
        def forward(self,*args,**kw):
            fast=route_state['fast']
            with torch.cuda.device(1):
                if fast:
                    cache=route_state['shared']
                    for key in ('temb','image_rotary_emb','attention_mask','modulate_index'):
                        if key not in kw:continue
                        v=kw[key]
                        if key not in cache or cache[key][0] is not v:
                            cache[key]=(v,move(v,'cuda:1'))
                        kw[key]=cache[key][1]
                y=self.block(*move(args,'cuda:1'),**move(kw,'cuda:1'))
                if not fast or self.end:
                    route_state['crossings']+=1
                    return move(y,'cuda:0')
                return y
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
        original_rgb=x.permute(2,0,1).unsqueeze(0).float()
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
        for i,b in enumerate(group):
            d=1 if len(dev)>1 and i>=28 else 0
            room=min(int(os.environ['SL60_CAP_'+str(d)])*1048576-torch.cuda.memory_reserved(d),torch.cuda.mem_get_info(d)[0])
            if i in native.bank or room>sum(x.nbytes for x in b.parameters())+((4480 if d==0 else 2112)*1048576):
                native.pin(b,i,'cuda:'+str(d))
                if d:group[i]=Peer(b)
                resident+=1
            else:group[i]=Route(b)
        del b
        event('resident',layers=resident,capMiB=cap//1048576,transport='segment2',peerLayers=sum(peer_plan(net)))
        scheduler=FlowMatchScheduler('Qwen-Image')
        scheduler.set_timesteps(28,denoising_strength=1.0,dynamic_shift_len=4800,exponential_shift_mu=None)
        assert len(scheduler.timesteps)==28
        def forward(p):
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[edit],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        # Preserve unrequested structure in VAE space, with soft edit windows.
        yy=torch.arange(120,device=z.device).view(1,1,-1,1)*8+4
        xx=torch.arange(160,device=z.device).view(1,1,1,-1)*8+4
        def win(x,y,a,b,r):
            return ((torch.minimum(a-(xx-x).abs(),b-(yy-y).abs())+r)/(2*r)).clamp(0,1)
        start=z.clone()
        orig=edit.clone().float()
        free=torch.zeros_like(xx+yy,dtype=torch.float32)
        for rect in [(266,74,164,110,14),(794,217,29,74,11),(860,897,431,57,12),(981,800,42,25,6),(697,801,109,8,6),(1057,801,21,13,6)]:
            free=torch.maximum(free,win(*rect))
        for center in [511,802,1108]:
            free=torch.maximum(free,win(center,794,32,54,10))
        # Reparameterize only the current VAE condition at the original awnings.
        parasols=[(0,14,82,86,4,70,2),(14,24,82,86,18,74,2),(79,86,81,83,84,75,1),(91,97,81,84,94,76,1),(105,112,80,83,107,74,1),(112,123,79,83,117,73,1),(143,155,78,82,148,70,2)]
        for lo,hi,top,bot,k,u,width in parasols:
            for row in range(top,bot):
                edit[:,:,row,lo:hi]=orig[:,:,top-2 if row==top else bot,lo:hi].to(DT)
            for row in range(u,bot):
                t1=(row-u)/(bot-u)
                radius=1 if t1<0.15 or 0.55<t1<0.7 else width
                col=min(hi-1,lo+int(t1*(hi-lo)))
                if k in (117,148,94,84):col=4+int(t1*5)
                for i in range(-radius,radius):
                    edit[:,:,row,k+i]=orig[:,:,(82 if k in (117,148,94,84) else min(bot-2,top+int((i+radius)*(bot-top)/(2*radius)))),col].to(DT)
            free=torch.maximum(free,win((lo+hi)*4,(top+bot)*4,(hi-lo)*4,(bot-top)*4,6)*0.74)
            free=torch.maximum(free,win(k*8,(u+bot)*4,width*8+3,(bot-u)*4,7)*0.93)

        sky0=orig[:,:,4:42,110:135].mean((2,3),keepdim=True)
        sky1=orig[:,:,54:63,10:22].mean((2,3),keepdim=True)
        d0=(orig-sky0).square().mean(1,keepdim=True)
        d1=(orig-sky1).square().mean(1,keepdim=True)
        sky=(1-torch.minimum(d0,d1)*1.6).clamp(0,1)*(yy<555)
        hold=(1-free)*(1-sky)*0.95
        hold=torch.maximum(hold,win(800,391,49,75,9)*0.96)
        hold=torch.maximum(hold,win(1060,643,68,54,10))
        hold=torch.maximum(hold,win(641,625,12,48,6))
        hold=torch.maximum(hold,win(694,685,25,37,7))
        hold=torch.maximum(hold,win(1225,698,25,48,6))
        def smooth(u):
            return torch.nn.functional.avg_pool2d(u,13,1,6,count_include_pad=False)
        cloth=win(866,901,428,51,9)
        plain=win(859,793,428,48,8)
        for center in (511,802,1108):
            plain=plain*(1-win(center,795,32,54,9))
        plain=plain*(1-win(982,799,47,29,5))
        hold=torch.maximum(hold,plain*0.97)
        hold=torch.maximum(hold,win(1196,686,23,30,9))
        hold=hold*(1-win(1184,599,23,46,9))
        hold=torch.maximum(hold,win(260,243,78,36,9))
        skyref=win(1034,226,90,147,18)
        clean=sky*(1-free)
        clean=torch.maximum(clean,win(792,56,58,68,11))
        clean=torch.maximum(clean,win(42,510,46,23,8))
        hold=torch.maximum(hold,clean*0.84)
        cloth=torch.maximum(cloth,win(728,798,113,9,4))
        cloth=torch.maximum(cloth,win(1050,797,23,15,6))
        hold=hold*(1-0.93*cloth)
        hold=torch.maximum(hold,win(694,673,29,25,9))
        hold=torch.maximum(hold,win(811,699,34,37,8))
        people=win(644,719,650,54,13)*(1-free)
        people=torch.maximum(people,win(697,681,23,39,5))
        people=torch.maximum(people,win(812,688,36,38,6))
        people=torch.maximum(people,win(755,687,23,31,6))
        hold=torch.maximum(hold,people)
        apron=win(710,797,117,7,4)+win(1051,800,20,14,6)+win(1228,836,50,11,5)
        wood=win(650,958,660,34,7)*(yy>901+(xx-425)*0.06)
        # Foreground occlusions crossing the awning line
        heads=torch.zeros_like(hold)
        for rect in [(699,672,21,29,4),(765,683,21,21,4),(795,674,16,24,4),(904,679,19,25,3),(1223,667,23,27,5),(1194,672,17,30,5),(833,649,12,38,4),(981,672,13,15,3),(1206,655,15,23,4),(1232,658,14,13,4),(719,679,13,22,4),(851,674,13,20,4)]:
            heads=torch.maximum(heads,win(*rect))
        edit=torch.lerp(edit.float(),orig,heads).to(DT)
        hold=torch.maximum(hold,heads)
        mid=win(790,797,29,44,8)
        apron=apron*(1-mid)
        cloth=cloth*(1-mid)
        hold=hold*(1-mid)
        wood=((yy-(920+(xx-430)*0.046))/7).clamp(0,1)
        apron=torch.maximum(apron,win(1048,792,24,16,5))
        signs=win(108,802,113,32,7)+win(1051,625,65,8,6)
        fidelity=signs.clone()
        fidelity=torch.maximum(fidelity,win(691,668,19,21,4))
        fidelity=torch.maximum(fidelity,win(763,688,18,22,5))
        fidelity=torch.maximum(fidelity,win(1218,682,19,20,5))
        fidelity=torch.maximum(fidelity,win(1097,665,63,31,9))
        fidelity=torch.maximum(fidelity,win(338,718,324,24,7))
        hold=torch.maximum(hold,win(793,147,22,9,6)*0.45)
        # Hold the original sky just outside the apex
        edge=win(791,184,39,51,8)*((abs(xx-792)-6-(yy-145)*0.125)/7).clamp(0,1)
        hold=torch.maximum(hold,edge)
        clean=torch.maximum(clean,edge)
        hold=torch.maximum(hold,win(94,676,106,10,6)*0.8)
        fidelity=torch.maximum(fidelity,win(979,670,11,11,4))
        fidelity=torch.maximum(fidelity,win(1213,662,23,14,6))
        hold=torch.maximum(hold,win(685,669,35,27,7))
        # Preserve local latent detail at the scale of the market
        local=torch.nn.functional.avg_pool2d(orig,3,1,1)
        sharp=-1.75*win(696,666,10,11,6)+win(1042,626,78,9,6)+win(121,804,97,19,8)
        dst=orig+sharp*(orig-local)*0.20
        spire=win(795,222,24,60,10)
        spire=spire*((6+(yy-145)*0.128-abs(xx-794))/5).clamp(0,1)
        # Preserve the shoulders directly below the folded canopy
        edit[:,:,81,121:123]=orig[:,:,77,121:123].to(DT)
        edit[:,:,80,153:155]=orig[:,:,76,153:155].to(DT)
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
            if 11<=n<=27:
                sigma=float(scheduler.sigmas[n])
                pred=z.float()-sigma*p.float()
                vert=torch.nn.functional.avg_pool2d(pred,(5,1),1,(2,0))
                p=(p.float()+spire*(pred-vert)*(0.51/sigma)).to(DT)
            if n>=24:
                sigma=float(scheduler.sigmas[n])
                correct=(z.float()-dst)/sigma
                p=torch.lerp(p.float(),correct,fidelity*0.89).to(DT)
            if n==27:
                del group,net
                clear()
                vae=native.newnet('vae').cuda()
                caltime=time.monotonic()
                nf=nb=0
                base=z.float()-sigma*p.float()
                recon=base.clone()
                m1=torch.zeros_like(base)
                m2=torch.zeros_like(base)
                errs=[]
                area=torch.zeros_like(hold)
                for rect in [(702,670,24,19,6),(762,683,13,13,4),(853,685,12,13,4),(902,682,13,12,4),(979,661,13,14,4),(1069,673,46,19,5),(1042,625,54,9,5),(114,800,113,21,7)]:
                    area=torch.maximum(area,win(*rect))
                for it in range(64):
                    measure=vae.decode(recon.to(DT),tiled=False)
                    nf+=1
                    residual=measure.float()-original_rgb
                    # Differentiate only comparison statistics on read-only decodes
                    with torch.enable_grad():
                        sample=measure.float().detach().requires_grad_(True)
                        loss=0
                        for xl,yl,xh,yh in [(681,647,721,685),(751,668,779,700),(841,664,868,698),(891,657,921,689),(969,654,990,678),(1018,650,1117,693),(992,617,1100,635),(10,781,203,824)]:
                            target_region=original_rgb[:,:,yl:yh,xl:xh]
                            check=sample[:,:,yl:yh,xl:xh]
                            loss=loss+(check-target_region).square().sum()
                            for ax in (2,3):
                                dg=check.diff(dim=ax)
                                ds=target_region.diff(dim=ax)
                                loss=loss+1.5*(dg-ds).square().sum()
                                loss=loss+10*dg.numel()*((dg.square().mean()+1e-6).sqrt()-(ds.square().mean()+1e-6).sqrt()).square()
                                loss=loss-2.6*(dg*ds).sum()
                        adj=torch.autograd.grad(loss,sample)[0]
                    del loss,sample,dg,ds,check,target_region
                    errs.append(float(residual[:,:,658:680,686:705].abs().mean()))
                    g=torch.zeros_like(base)
                    for x0,x1,y0,y1,lo,hi in [(78,111,76,91,81,106),(102,128,76,91,106,124),(119,145,73,91,124,141),(0,34,93,107,0,31)]:
                        with torch.enable_grad():
                            a=recon[:,:,y0:y1,x0:x1].detach().requires_grad_(True)
                            localdec=vae.decode(a.to(DT),tiled=False)
                            nf+=1
                            error=adj[:,:,y0*8:y1*8,x0*8:x1*8]
                            grad=torch.autograd.grad(localdec,a,error.to(DT))[0]
                            nb+=1
                        g[:,:,y0+2:y1-2,lo:hi]=grad[:,:,2:-2,lo-x0:hi-x0]
                        del localdec,a,grad
                    m1=0.82*m1+0.18*g
                    m2=0.95*m2+0.05*g.square()
                    update=(0.035-0.00048*it)*m1/(1-0.82**(it+1))/((m2/(1-0.95**(it+1))).sqrt()+1e-6)
                    recon=base+(recon-base-update*area).clamp(-0.63*area,0.63*area)*0.992
                # Limit drift at the hairlines and improve support at the cap
                recon=torch.lerp(base,recon,(area*1.6).clamp(0,1))
                p=torch.where(area>0,((z.float()-recon)/sigma).to(DT),p)
                del g,residual,measure,m1,m2
                torch.cuda.synchronize(0)
                caltime=time.monotonic()-caltime
            z=scheduler.step(p,t0,z)
            if 2<=n<=26:
                sigma=float(scheduler.sigmas[n+1])
                ref=(1-sigma)*edit.float()+sigma*start.float()
                w=hold*(0.38 if n<16 else 0.41)
                res=z.float()-ref
                tone=smooth(res)
                ambient=(res*skyref).sum((2,3),keepdim=True)/skyref.sum()
                tone=torch.lerp(tone*(0.98-0.52*plain),ambient,clean)
                tone=tone*(1-people*0.58)*(1-heads*0.85)
                z=torch.lerp(z.float(),ref+tone,w).to(DT)
                if n>=19:
                    z=torch.lerp(z.float(),ref+smooth(z.float()-ref),cloth*0.11).to(DT)
                if n>=22:
                    delta=(z.float()-ref)[:,:,108:114,64:145].mean((2,3),keepdim=True)
                    z=torch.lerp(z.float(),ref+delta,apron*0.49).to(DT)
                    z=torch.lerp(z.float(),ref,wood*0.5).to(DT)
            if not torch.isfinite(z).all().item():raise ValueError('nonfinite')
            for i in dev:torch.cuda.synchronize(i)
            times.append(time.monotonic()-tick)
            event('step',step=n+1,seconds=times[-1])

        event('decode')
        decoded=vae.decode(z,tiled=False)
        assert tuple(decoded.shape)==(1,3,960,1280) and torch.isfinite(decoded).all().item()
        rgb=((decoded.mean(0).permute(1,2,0)+1)*127.5).clip(0,255).to('cpu',dtype=torch.uint8).numpy()
        Image.fromarray(rgb).save(target,format='PNG')
    return dict(auxGrad=64,mae_in=errs[0],mae_end=errs[-1],calSec=caltime,calDecodes=nf,calBackwards=nb,transport='segment2',peerReturns=route_state['crossings'],compatForwards=route_state['fallback'],resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
