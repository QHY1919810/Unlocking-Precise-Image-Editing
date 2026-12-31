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

    # Read-only observations, scalar losses only. The only optimizer state is in latent space.
    def guide(u,vae):
        ref=torch.as_tensor(np.asarray(src).copy(),device='cuda').permute(2,0,1).float()
        y=torch.arange(960,device='cuda')[:,None]
        x=torch.arange(1280,device='cuda')[None,:]
        ticks=((x>=172)&(x<178)&(y>=255)&(y<680))|((y>=719)&(y<726)&(x>=212)&(x<1070))
        low,high=ref.amin(0),ref.amax(0)
        colored=high-low>5
        which=ref.argmax(0)
        # Identify source inks by their dominant channel. Only source coverage is measured.
        group=torch.where(colored,which+1,torch.where(ticks,4,0))
        mass=(255-low)/255
        ink=((0,0,0),(22,160,133),(142,68,173),(231,76,60),(243,156,18))
        axes=[]
        for c in ink:
            vector=torch.tensor([1-v/255 for v in c],device='cuda')
            axes.append((vector/vector.norm(),vector.norm()))
        def measure(output,idx,alpha,original):
            # Read the native decoder without altering its output or encoding it back.
            obs=output[0].float().flatten(1)
            value=0.
            for k,(direction,norm) in enumerate(axes):
                ii=idx[k]
                sample=obs[:,ii]
                if k==0:
                    value=value+((sample-(original[:,ii]/127.5-1))**2).sum()*.25
                else:
                    amt=(1-sample)*.5
                    along=(amt*direction[:,None]).sum(dim=0)
                    density=along/norm
                    angle=(amt.square().sum(dim=0)-along.square()).clamp_min(0)
                    strength=alpha[ii] if k!=4 else (alpha[ii]*2.008).clamp_max(1)
                    cost=(density-strength).square()*norm.square()+angle*2.0
                    if k!=4:
                        cost=cost*(1+0.65*strength**6)
                    if k==4:
                        cost=cost*(1+strength*6)
                    value=value+cost.sum()
            return value
        # Overlapping decoder views share a single latent and one set of Adam moments.
        # Boundary context is excluded from the local objective; no images are assembled.
        patches=[]
        for top,bottom in [(12,34),(34,62),(62,88),(88,104)]:
            for left,right in [(7,42),(42,78),(78,114),(114,146)]:
                a,b=top-6,bottom+6
                c,d=left-6,right+6
                roi=(slice(top*8,bottom*8),slice(left*8,right*8))
                if not bool((low[roi]<225).any()):continue
                cl=group[roi].flatten()
                idx=[(cl==k).nonzero().flatten() for k in range(5)]
                patches.append(((slice(a,b),slice(c,d)),idx,mass[roi].flatten(),ref[:,roi[0],roi[1]].flatten(1)))
        stats={'decodes':0,'backwards':0,'loops':0,'views':len(patches)}
        moving=torch.zeros_like(u)
        power=torch.zeros_like(u)
        start=time.monotonic()
        # Reduce optimization freedom in blank paper including the outer context.
        extent=torch.nn.functional.max_pool2d(mass[None,None],8,8)
        reach=torch.nn.functional.max_pool2d(extent,5,1,2)
        freedom=torch.nn.functional.avg_pool2d(reach,3,1,1).clamp(0,1)
        original_latent=u.clone()
        for it in range(90):
            grad=torch.zeros_like(u)
            for loc,idx,alpha,original in patches:
                with torch.enable_grad():
                    tile=u[...,loc[0],loc[1]].detach().contiguous().requires_grad_(True)
                    out=vae.decode(tile.to(DT),tiled=False)
                    stats['decodes']+=1
                    if not out.requires_grad:
                        stats['no_grad']=True
                        stats['elapsed']=time.monotonic()-start
                        return u,stats
                    loss=measure(out[:,:,48:-48,48:-48],idx,alpha,original)
                    g,=torch.autograd.grad(loss,tile)
                    stats['backwards']+=1
                grad[...,loc[0],loc[1]].add_(g)
                del loss,out,tile,g
            grad.nan_to_num_(0.,0.,0.)
            moving.mul_(.87).add_(grad,alpha=.13)
            power.mul_(.97).addcmul_(grad,grad,value=.03)
            rate=(.003+.075*math.cos(it*math.pi/180)**2)*math.sqrt(1-.97**(it+1))/(1-.87**(it+1))
            u.addcdiv_(moving,power.sqrt().add_(.003),value=-rate)
            u.lerp_(original_latent,1-freedom)
            stats['loops']+=1
        torch.cuda.synchronize()
        stats['elapsed']=time.monotonic()-start
        return u,stats
    with torch.no_grad():
        z=torch.randn((1,16,120,160),generator=torch.Generator(device='cpu').manual_seed(1216),dtype=DT)
        assert sha(z.view(torch.uint8).numpy().tobytes())==NOISE
        z=z.cuda()
        initial=z.clone()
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
            # Shift the clean prediction toward the aligned native image condition.
            sigma=float(t0)/1000
            if n<27:
                next_sigma=float(scheduler.timesteps[n+1])/1000
                ideal=next_sigma*initial.float()+(1-next_sigma)*edit.float()
                v=(z.float()-ideal)/(sigma-next_sigma)
                p=(p.float()*.12+v*.88).to(DT)
            else:
                clear()
                reader=native.newnet('vae').cuda()
                pred=z.float()-sigma*p.float()
                u=pred.lerp(edit.float(),.96)
                with torch.inference_mode(False):
                    clean,report=guide(u.clone(),reader)
                p=((z.float()-clean)/sigma).to(DT)
                del reader
                clear()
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
    return dict(guide=report,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
