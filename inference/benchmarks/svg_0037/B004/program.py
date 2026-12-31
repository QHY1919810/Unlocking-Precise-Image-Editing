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
    def guide(clean,anchor,vae):
        # One latent. Differentiate the scalar error in overlapping windows
        # of this same grid, accumulating dL/dz; no generated pixels are written.
        start=time.monotonic()
        s=torch.from_numpy(np.asarray(src,dtype=np.float32).copy()).cuda()
        navy=s.new_tensor([0,34,68])
        red=s.new_tensor([231,76,60])
        wing=(s-navy).abs().amax(-1)<=2
        occupancy=wing.view(120,8,160,8).float().mean((1,3))[None,None]
        blend=(occupancy*1.32).clamp(0,1)
        latent=anchor.float()+blend*(clean.float()-anchor.float())
        best=latent
        cost=float('inf')
        m1=torch.zeros_like(latent)
        m2=torch.zeros_like(latent)
        history=[]
        probes=backwards=0
        count=184
        def prepare(y,x,h,w,pad):
            top=max(0,y-pad)
            left=max(0,x-pad)
            box=(slice(None),slice(None),slice(top,y+h+pad),slice(left,x+w+pad))
            core=(slice(8*(y-top),8*(y+h-top)),slice(8*(x-left),8*(x+w-left)))
            obs=s[8*y:8*(y+h),8*x:8*(x+w)].reshape(-1,3)
            paint=wing[8*y:8*(y+h),8*x:8*(x+w)].reshape(-1)
            # Use spatial and color evidence from source only. Exclude the antennae
            # and the blue-to-body junctions where no navy is present.
            ids=torch.arange(len(obs),device=s.device)
            row=8*y+ids//(w*8)
            col=8*x+ids%(w*8)
            side=torch.minimum(col,1279-col)
            root=(row>=502)&(row<=546)
            body_edge=root & (side>=627) & (obs[:,2]<68)
            wing_zone=(row>=220)&((side<550)|((side<600)&(row>=310))|((side<624)&(row>=375))|root)
            # Negative lobes from the source filter can give a wing sample
            # a green channel below 34 at both its inner and outer boundary.
            saturated=wing_zone & ~body_edge & (obs[:,0]<=6)&(obs[:,1]>=13)&(obs[:,1]<=36)&(obs[:,2]>=54)&(obs[:,2]<=75)
            paint=(paint & wing_zone & ~body_edge) | saturated
            fixed=~paint
            edges=[]
            for adjacent in ([0,24,51],[255,195,0],[0,85,164]):
                c=s.new_tensor(adjacent)
                u=navy-c
                inner=(obs-c)@u
                f=inner/u.square().sum()
                residual=(obs-c).square().sum(1)-f*inner
                if adjacent[1]==24:
                    hit=body_edge & (f>0) & (residual<10)
                elif adjacent[1]==195:
                    hit=wing_zone & (f>.006) & (residual<185) & (obs[:,0]>1)
                else:
                    hit=wing_zone & (f>.02) & (residual<130) & (obs[:,2]>=56) & ~body_edge
                idx=torch.where(fixed & hit)[0]
                fixed=fixed & ~hit
                if idx.numel():edges.append((idx,f[idx].clamp(0,1),c,red-c))
            wi=torch.where(paint)[0]
            ki=torch.where(fixed)[0]
            return box,core,wi,ki,obs[ki],edges
        def measure(z,window,back):
            nonlocal probes,backwards
            box,core,wi,ki,observed,edges=window
            x=z[box].contiguous().detach().requires_grad_(True)
            result=vae.decode(x.to(DT),tiled=False)
            probes+=1
            if not result.requires_grad:raise RuntimeError('decoder detached')
            v=result[0].permute(1,2,0)[core].reshape(-1,3).float()
            def rho(q):return (torch.sqrt(q.square()+.014**2)+.85*q.square()).sum()
            a=rho(v.index_select(0,wi)-(red+0.42)/127.5+1)
            b=rho(v.index_select(0,ki)-(observed+0.39)/127.5+1)
            edge=0.
            for idx,f,c,direction in edges:
                diff=v.index_select(0,idx)+1-c/127.5
                parallel=diff@direction
                scale=direction.square().sum()
                coverage=parallel/scale*127.5
                normal=(diff.square().sum(1)-parallel.square()/scale).clamp_min(0)
                e2=normal+((coverage-f)/127.5).square()*scale
                edge=edge+(torch.sqrt(e2+.012**2)+.85*e2).sum()
            loss=(1.5*a+b+1.5*edge)/1024
            if back:
                g,=torch.autograd.grad(loss,x)
                backwards+=1
            return loss.detach(),g if back else None
        def optimize(tile,pad):
            nonlocal latent,m1,m2,best,cost
            windows=[prepare(y,x,min(tile,120-y),min(tile,160-x),pad)
                     for y in range(0,120,tile) for x in range(0,160,tile)]
            for k in range(count):
                grad=torch.zeros_like(latent)
                total=0.
                for win in windows:
                    with torch.enable_grad():
                        value,g=measure(latent,win,k+1<count)
                    total=total+value
                    if g is not None:grad[win[0]].add_(g)
                value=total.item()
                if not math.isfinite(value):raise RuntimeError('nonfinite energy')
                if k%10==0 or k+1==count:
                    history.append([k,value])
                    event("fit-"+str(k),loss=value)
                if value<cost:
                    best=latent
                    cost=value
                if k+1==count:break
                if not torch.isfinite(grad).all().item():raise RuntimeError('nonfinite derivative')
                m1=.86*m1+.14*grad
                m2=.97*m2+.03*grad.square()
                rate=.00025+.085*(.5+.5*math.cos(math.pi*k/(count-1)))
                rate*=math.sqrt(1-.97**(k+1))/(1-.86**(k+1))
                latent=latent-rate*m1/(m2.sqrt()+1.e-7)
        failures=[]
        for tile,pad in [(160,0),(80,8),(40,6)]:
            exhausted=False
            try:
                event("latent-fit",tile=tile,pad=pad)
                optimize(tile,pad)
                break
            except torch.cuda.OutOfMemoryError:
                exhausted=True
                failures.append('memory at '+str(tile))
            except (RuntimeError,NotImplementedError) as err:
                failures.append(str(err)[:160])
                break
            if exhausted:
                clear()
                if backwards>0:break
        torch.cuda.synchronize()
        return best.detach(),dict(preStep=28,decodes=probes,backwards=backwards,loss=history,seconds=time.monotonic()-start,exceptions=failures,tile=tile,halo=pad)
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
                # Both CFG evaluations are complete. Keep the last scheduler update pending.
                # Temporarily stage frozen blocks on CPU to make room for decoder autograd.
                parked=[]
                for layer in group:
                    if not isinstance(layer,Route) and len(parked)<48:
                        layer.cpu()
                        parked.append(layer)
                clear()
                with torch.inference_mode(False),torch.no_grad():
                    observer=native.newnet('vae').cuda()
                    observer.requires_grad_(False)
                    sigma=float(t0.item())/1000.
                    estimate=z.float()-sigma*p.float()
                    proposal,study=guide(estimate,edit,observer)
                    z=(z.float()+(proposal-estimate)).to(DT)
                    del observer,estimate,proposal
                clear()
                study.update(parked=len(parked),peakOpt=torch.cuda.max_memory_reserved())
                for layer in parked:layer.cuda()
                del parked,layer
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
    return dict(study=study,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
