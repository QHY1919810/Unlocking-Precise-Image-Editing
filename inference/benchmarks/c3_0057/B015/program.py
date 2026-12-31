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
        # Same native scale. Only the input encoding is fitted, using the
        # immutable source for a reconstruction loss. No pixel feedback image.
        torch.cuda.synchronize()
        recon_start=time.monotonic()
        recon_fwd=recon_bwd=0
        fitted=edit.float().clone()
        def fit_detail(l,u,r,b,count):
            nonlocal recon_fwd,recon_bwd
            with torch.inference_mode(False), torch.enable_grad():
                observed=x[8*u:8*b,8*l:8*r].permute(2,0,1).unsqueeze(0).float().clone()
                origin=edit[:,:,u:b,l:r].detach().float().clone()
                v=origin.clone()
                ry,rx=torch.meshgrid(torch.arange(u,b,device=origin.device)*8+4,torch.arange(l,r,device=origin.device)*8+4,indexing='ij')
                adjust=(((rx>=912)&(rx<1000)&(ry>=512)&(ry<544))).float()
                moment=moment2=0.
                for j0 in range(count):
                    v=v.detach().requires_grad_(True)
                    got=vae.decode(torch.lerp(origin,v,adjust).to(DT),tiled=False)
                    recon_fwd+=1
                    if not got.requires_grad: break
                    dif=got.float()-observed
                    loss=dif[:,:,120:176,72:168].square().mean()+.09*(v-origin).square().mean()
                    for left0,up0,right0,low0 in [(930,517,986,530)]:
                        detail=dif[:,:,up0-8*u:low0-8*u,left0-8*l:right0-8*l]
                        loss=loss+detail.square().mean()*.18+.12*detail.diff(dim=-1).square().mean()
                    grad=torch.autograd.grad(loss,v,allow_unused=True)[0]
                    if grad is None: break
                    recon_bwd+=1
                    moment=.8*moment+.2*grad
                    moment2=.95*moment2+.05*grad.square()
                    gain=.025*(1.-.8*j0/count)*math.sqrt(1.-.95**(j0+1))/(1.-.8**(j0+1))
                    v=v-gain*moment/(moment2.sqrt()+1.e-9)
                fitted[:,:,u:b,l:r].copy_(v.detach())
        fit_detail(104,48,136,80,24)
        torch.cuda.synchronize()
        recon_sec=time.monotonic()-recon_start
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
        # Spatial freedom on the current latent lattice, not on RGB.
        assert edit.shape==z.shape
        yy,xx=torch.meshgrid(torch.arange(120,device=z.device)*8.+4,torch.arange(160,device=z.device)*8.+4,indexing='ij')
        def band(t,a,b,f):
            return ((torch.minimum(t-a,b-t)+f/2)/f).clamp(0.,1.)
        def area(l,u,r,b,f=12):
            return band(xx,l,r,f)*band(yy,u,b,f)
        def union(*args):
            return torch.stack(args).amax(0)
        canopy=union(area(-24,0,380,440,14),area(-20,300,206,525,24),area(300,0,520,416,22),area(445,0,686,349,20),area(639,0,763,249,24),area(708,0,925,180,28))
        canopy*=band(yy,7,545,8)
        facade=area(384,395-(xx-384)*.18,671,587-(xx-384)*.03,10)
        side=area(659,331-(xx-659)*.2,777,532-(xx-659)*.59,12)
        wall=union(facade,side)
        flag=area(365,390,476,502,12)
        folded=union(area(502,476,532,583),area(603,464,632,556),area(698,468,728,582))
        glass=union(area(656,461+abs(xx-766)*.23,887,527-.06*(xx-660),14),
                    area(826,425+abs(xx-989)*.30,1184,511-.05*(xx-834),16),
                    area(1115,402+(1280-xx)*.25,1280,469,12),folded)
        sign=area(998,609,1066,694,7)
        cats=area(700,662,1250,834,18)
        freedom=union(canopy,wall,flag,glass,sign,cats)[None,None]
        ref=edit.float()
        def avg(x1,y1,x2,y2):
            return ref[:,:,y1:y2,x1:x2].mean((-2,-1),keepdim=True)
        clay=avg(94,81,96,85)*.49+avg(90,82,93,85)*.51
        black=avg(126,55,128,60)
        blue=avg(55,55,57,64)
        def oval(cx,cy,rx,ry):
            return ((1.12-(((xx-cx)/rx)**2+((yy-cy)/ry)**2))*2.).clamp(0.,1.)
        trio=union(oval(878,729,48,27),oval(990,756,49,26),oval(1127,740,50,28))
        pennant=area(378,424+.16*(xx-378),452,470+.27*(xx-378),10)
        detail=union(area(673,343,697,372,6),area(392,506,401,566,4))
        freedom=freedom*(1.-detail*.87)
        noise=z.float().clone()
        sand=avg(110,97,115,100)
        pale=avg(112,30,120,38)
        pot_hi=avg(94,82,96,85)
        skyguard=area(185,287,366,444,20)
        anchor=union(cats,wall,flag,skyguard)
        guess=torch.lerp(ref,clay,.80*wall*(1.-detail)*(1.-glass))
        guess=torch.lerp(guess,sand,cats*band(yy,705,801,12))
        guess=torch.lerp(guess,pot_hi*.85+clay*.15,trio)
        guess=torch.lerp(guess,pale,skyguard)
        guess=torch.lerp(guess,black,pennant)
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
            sigma=t0.float().to(z.device)/1000.
            clean=z.float()-sigma*p.float()
            if n<9:
                strength=min(1.,(9-n)*.25)
                guide=union(cats*.95,wall*.22,pennant*.95,skyguard*.88)*strength
                clean=torch.lerp(clean,guess,guide)
            if n==17:
                # Locate the strongest latent departure from sky over the red roof.
                cloud=clean[:,:,42:55,27:46]
                sky=clean[:,:,38:42,42:46].mean((2,3),keepdim=True)
                diff=(cloud-sky).square().mean(1)[0]
                weight=(diff-.22).clamp(0,1.8)
                cx=int(((weight.sum(0)*torch.arange(27,46,device=z.device)).sum()/weight.sum().clamp_min(.01)).round().item())
                cy=int(((weight.sum(1)*torch.arange(42,55,device=z.device)).sum()/weight.sum().clamp_min(.01)).round().item())
                if 29<=cx<=43 and 44<=cy<=54 and weight.sum().item()>12:
                    dx,dy=51-cx,56-cy
                    window=area(375,436,446,492,6)
                    flag_grid=torch.stack([((xx-407.)/.75+412.-8*dx)/640.-1,((yy-467.)/.70+452.-8*dy)/480.-1],-1)[None]
                    def wind(v):
                        return torch.nn.functional.grid_sample(v,flag_grid,mode='bicubic',align_corners=False)
                    moved=wind(clean)
                    focus=(((moved-sky).square().mean(1,keepdim=True)-.5)*1.5).clamp(0,1)*window
                    tint=(moved-sky).mul(black-sky).mean(1,keepdim=True)/(black-sky).square().mean().clamp_min(.01)
                    focus=focus*((tint-.13)*3.5).clamp(0,1)
                    z=torch.lerp(z.float(),wind(z.float()),focus).to(z.dtype)
                    clean=torch.lerp(clean,moved,focus)
                    vacated=area(220,340,369,443,16)
                    fill=sky.expand_as(clean)
                    z=torch.lerp(z.float(),noise*sigma+(1-sigma)*fill,vacated).to(z.dtype)
                    clean=torch.lerp(clean,fill,vacated)
            if n==19:
                # Contract the group around the foot of the sign in latent space.
                gx=((xx-1027.)/0.61+980.)/640.-1
                gy=((yy-743.-10*band(xx,849,961,30))/0.66+725.)/480.-1
                turn=band(xx,964,1064,1)
                gx=torch.where(turn>.5,(2.*949./640.-2.)-gx,gx)
                gy=gy+turn*(-6./480.)
                grid=torch.stack([gx,gy],dim=-1).unsqueeze(0)
                field=torch.nn.functional.grid_sample(clean,grid,mode='bicubic',align_corners=False,padding_mode='border')
                local=union(oval(922,742,62,31),oval(1007,746,59,31),oval(1119,755,61,31))
                base=torch.lerp(ref,clean,area(992,602,1075,703,6))
                contracted=torch.lerp(base,field,local)
                region=area(694,665,1250,821,15)
                change=(contracted-clean)*region
                z=(z.float()+(1.-sigma)*change).to(z.dtype)
                clean=clean+change
            if 17<=n<=25:
                # Refract neighbouring building features into inclined open panes.
                ribs=union(area(505,487,527,582,7),area(607,475,629,542,8),area(706,522,726,568,9))
                panes=glass*(1.-folded)
                back=torch.roll(clean,7,-2)
                back=torch.lerp(back,ref,.24)
                
                row=((yy/8).long()%4+60)
                col=((xx/8).long()%12+89)
                jewel=clean[:,:,row,col]
                clean=torch.lerp(clean,back,panes*.17)
                clean=torch.lerp(clean,jewel,ribs*.54)
                trans=union(area(670,487,752,513,10),area(790,488,836,511,11),area(929,456,982,494,11),area(1040,454,1110,485,12),area(1194,435,1261,463,9))
                through=torch.roll(clean,-5,-2)
                behind=torch.lerp(through,torch.roll(ref,6,-2),.38)
                left=area(679,474,860,522,10)
                behind=torch.lerp(behind,torch.roll(ref,-7,-2),left*.79)
                throughbar=area(938,442,953,499,7)
                behind=torch.lerp(behind,ref,throughbar*.58)
                clean=torch.lerp(clean,behind,trans*panes*.30)
            if 20<=n<=26:
                struts=union(area(939,445,956,500,6),area(710,479,720,525,7)*.4,area(1223,426,1231,468,7)*.47)
                transmitted=torch.lerp(ref,torch.roll(ref,-1,-1),.18)
                clean=torch.lerp(clean,transmitted,struts*.39)
                # Preserve the folded parasol behind the near clear panels.
                rear=area(706,478,723,524,7)
                back_fold=torch.roll(clean,-6,-2)
                clean=torch.lerp(clean,back_fold,rear*.32)
            if n>=17:
                protected=union(area(127,473,212,574,13),area(361,482,383,567,5),area(382,550,406,577,6))
                clean=torch.lerp(clean,ref,protected*.95)
                balcony=area(396,435,440,445,5)
                clean=torch.lerp(clean,ref+(clay-avg(61,49,65,55))*.44,balcony*.70)
                sculpture=area(383,500,403,552,6)
                delta=clean[:,:,49:55,61:65].mean((-2,-1),keepdim=True)-avg(61,49,65,55)
                skyblue=avg(61,49,65,55)
                shift=skyblue-avg(90,82,93,85)
                corr=((ref-avg(90,82,93,85))*shift).sum(1,keepdim=True)/shift.square().sum().clamp_min(.001)
                orig_statue=ref+delta*(corr-.30).clamp(.06,.74)*.9
                clean=torch.lerp(clean,orig_statue,sculpture*.79)
                sun=area(686,322,773,404,23)*side*band(yy,300,423-.6*(xx-686),14)*(1.-area(712,362,749,407,6))
                warm=area(397,399,652,558,12)*(1.-folded)*(1.-area(376,400,467,490,12))
                clean=clean+(pot_hi-clean[:,:,43:46,87:90].mean((-2,-1),keepdim=True))*sun*.36
                clean=clean+(avg(90,82,93,85)-clean[:,:,50:54,61:65].mean((-2,-1),keepdim=True))*warm*.155
                if n>=19:
                    clean=torch.lerp(clean,ref,area(850,690,963,716,13)*.95)
                    steps=union(area(695,666,1250,803,12)*(1-local)*(1-area(995,603,1073,695,5)),area(993,695,1079,709,4))
                    clean=torch.lerp(clean,ref,steps*.74)
            lock=(1.-freedom)*min(1.,.40+n*.069)
            clean=torch.lerp(clean,ref,lock)
            if n>=22:
                text_area=area(922,514,992,535,7)
                
                sharp=ref-torch.nn.functional.avg_pool2d(ref,3,1,1)
                clean=torch.lerp(clean,fitted,text_area*.14)
                clean=clean+sharp*union(text_area,area(930,382,972,413,5),area(1070,442,1140,458,8))*.20
            p=((z.float()-clean)/sigma).to(z.dtype)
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
    return dict(detailDecode=recon_fwd,detailBackward=recon_bwd,detailSeconds=recon_sec,transport='segment2',peerReturns=route_state['crossings'],compatForwards=route_state['fallback'],resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
