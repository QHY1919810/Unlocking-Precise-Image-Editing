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
    im=src.resize((1280,960),Image.Resampling.BICUBIC)
    pipeline=(native.vendor/'pipelines/qwen_image.py').read_bytes()
    assert sha(pipeline)=='9559248bb78eedd8230c8203c6874f475497e43bdf874792b8f6c743d36ad7db'
    tpl=ast.literal_eval(pipeline.decode().split('def encode_prompt_edit_multi(')[1].split('template =')[1].splitlines()[0].strip())
    grids=[]
    def encode(text,proc,caption):
        ins=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(src,640) if caption in (j['sky'],j['documentary']) else resize(im,384)],padding=True,return_tensors='pt').to('cuda:0')
        grids.append(ins['image_grid_thw'].tolist())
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
        sky=encode(text,proc,j['sky'])
        documentary=encode(text,proc,j['documentary'])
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
        # Coordinates are in the original camera's field. No decoded imagery is used here.
        source_code=edit.reshape_as(z)
        start=z.clone()
        yy,xx=torch.meshgrid((torch.arange(120,device=z.device)+0.5)*(543/120),
                             (torch.arange(160,device=z.device)+0.5)*(724/160),indexing='ij')
        def ramp(distance,width):
            return (0.5+distance/width).clamp(0,1)
        edge=j['edge']-0.092*(xx-280)
        channel=ramp(xx-(271+.09*(yy-273)),12)*ramp((364+.42*(yy-274))-xx,12)
        shore=ramp(272-yy,22)*ramp(xx-242,19)*ramp(485-xx,20)
        sea=ramp(219-yy,28)
        freedom=torch.maximum(sea,torch.maximum(shore,channel))*ramp(edge-yy,j['width'])
        protect=ramp(yy-304,80)
        strength=((1-freedom)*(j['outer']+j['lower']*protect))[None,None,:,:]
        lat=xx-359.5-.40*(yy-302)
        tail=(ramp(9.3-lat.abs(),4)*ramp(yy-297,6)*ramp(308.25-yy-.15*lat,4.5))[None,None,:,:]
        rim=(ramp(xx-404,8)*ramp(485-xx,9)*ramp(yy-205.3+.066*(xx-412),5)*ramp(223-yy-.066*(xx-412),7))[None,None,:,:]
        fronds=torch.zeros_like(xx)
        for xc,yc,sl in ((363.,217.,.10),(393.,214.,.09)):
            mid=xx-xc+sl*(yy-yc)
            crown=ramp(10.6-mid.abs(),5)*ramp(6.4-(yy-yc).abs(),4.5)
            trunk=ramp(3.0-mid.abs(),3)*ramp(yy-yc,5)*ramp(234-yy,9)
            fronds=torch.maximum(fronds,torch.maximum(crown,trunk))
        palm_mid=xx-249.1-.175*(yy-225)
        rear=ramp(2.8-palm_mid.abs(),3.4)*ramp(yy-224,6)*ramp(254-yy,6)
        fan=ramp(14.7-(xx-257.4).abs(),6)*ramp(8.45-(yy-249.5).abs(),4.5)
        bole=ramp(3.4-(xx-258.1).abs(),3.4)*ramp(yy-249,6)*ramp(265-yy,7)
        left=torch.maximum(rear,torch.maximum(fan,bole))
        hood=(xx-288.4+.045*(yy-332))
        sedan=(ramp(7.7-hood.abs(),4.)*ramp(yy-325+.07*hood,4.5)*ramp(339.5-yy-.05*hood,4.5))[None,None,:,:]
        open_road=(ramp(yy-317,6)*ramp(342-yy,4)*ramp(xx-299,5)*ramp(316-xx,6))[None,None,:,:]
        front=channel*ramp(yy-317,13)*ramp(edge-1.5-yy,5)
        front=front*(1.-ramp(10-(xx-288).abs(),6)*ramp(yy-320,7)*ramp(340-yy,5))
        upper=ramp(yy-257,13)*ramp(318-yy,13)*ramp(xx-287,20)*ramp(370-xx,10)
        red_guard=ramp(11-(xx-310).abs(),5)*ramp(12-(yy-295).abs(),5)
        blue_guard=ramp(13-(xx-358-.4*(yy-300)).abs(),5)*ramp(13-(yy-300).abs(),5)
        front=torch.maximum(front,j['up']*upper*(1.-torch.maximum(red_guard,blue_guard)))
        brown=ramp(xx-281,7)*ramp(329-xx,7)*ramp(yy-247,6)*ramp(262-yy,6)
        bright=ramp(xx-310,6)*ramp(367-xx,6)*ramp(yy-333,5)*ramp(edge-3-yy,5)
        crossbeam=ramp(xx-335,5)*ramp(362-xx,5)*ramp(3.5-(yy-260+.067*(xx-341)).abs(),3)
        head1=ramp(3.1-(xx-338.5).abs(),4)*ramp(4.6-(yy-262).abs(),3.5)
        head2=ramp(3.0-(xx-354.3).abs(),4)*ramp(4.6-(yy-261).abs(),3.5)
        crossbeam=torch.maximum(.63*crossbeam,torch.maximum(head1,head2))
        placard=ramp(7.-(xx-361).abs(),4)*ramp(3.5-(yy-265.7).abs(),3)
        pole=ramp(2.4-(xx-361.8).abs(),3)*ramp(yy-257,4)*ramp(280-yy,7)
        signals=torch.maximum(torch.maximum(crossbeam,placard),pole)[None,None,:,:]
        interventions=[]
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
            if n<j['region_steps']:
                sky_velocity=forward(sky)
                blend=ramp(j['line']-yy,j['fade'])[None,None,:,:]
                p=torch.lerp(p.float(),sky_velocity.float(),blend).to(DT)
            if j['boats_start']<=n<j['boats_end']:
                second=forward(documentary)
                p=torch.lerp(p.float(),second.float(),ramp(83-yy,40)[None,None,:,:]).to(DT)
            if neg is not None:
                q=forward(neg)
                p=q+j['cfg_scale']*(p-q)
            z=scheduler.step(p,t0,z)
            if n<27:
                ts=time.monotonic()
                before=sha(z.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                target_code=torch.lerp(source_code.float(), start.float(), sigma)
                scale=j['early'] if n<j['cut'] else j['late']
                if n>=j['begin']:
                    gate=ramp(0.05-freedom,0.1)[None,None,:,:]
                    delta=torch.cat([(target_code-z.float())*gate,gate],dim=1)
                    rad=j['radius']
                    for _ in range(2):
                        delta=torch.nn.functional.avg_pool2d(delta,2*rad+1,stride=1,padding=rad,count_include_pad=False)
                    target_code=target_code-j['light']*delta[:,:-1]/delta[:,-1:].clamp_min(0.35)
                mix=strength*scale
                if j['rise']<=n<j['fall']:
                    offset=target_code-z.float()
                    patch=ramp(xx-305,4)*ramp(338-xx,4)*ramp(yy-211,4)*ramp(232-yy,4)
                    tint=(offset*patch[None,None,:,:]).sum((2,3),keepdim=True)/patch.sum().clamp_min(1.)
                    fraction=((offset*tint).sum(1,keepdim=True)/tint.square().sum(1,keepdim=True).clamp_min(1e-5)).clamp(0.,1.35)
                    target_code=target_code-tint*fraction*j['neutral']*ramp(left-.15,.30)[None,None,:,:]
                    weight=j['left']*min(1.,(j['fall']-n)/4.)
                    mix=torch.maximum(mix,weight*left[None,None,:,:])
                if j['on']<=n<j['off']:
                    mix=torch.maximum(mix,j['tail']*tail)
                    mix=torch.maximum(mix,j['palm']*rim)
                    strand=ramp(xx-305,4)*ramp(338-xx,4)*ramp(yy-211,4)*ramp(232-yy,4)
                    offset=target_code-z.float()
                    tint=(offset*strand[None,None,:,:]).sum((2,3),keepdim=True)/strand.sum().clamp_min(1.)
                    fraction=((offset*tint).sum(1,keepdim=True)/tint.square().sum(1,keepdim=True).clamp_min(1e-5)).clamp(0.,1.35)
                    target_code=target_code-tint*fraction*j['neutral']*ramp(fronds-.15,.30)[None,None,:,:]
                    mix=torch.maximum(mix,j['frond']*fronds[None,None,:,:])
                    asphalt=(offset*open_road).sum((2,3),keepdim=True)/open_road.sum().clamp_min(1.)
                    road_fraction=((offset*asphalt).sum(1,keepdim=True)/asphalt.square().sum(1,keepdim=True).clamp_min(1e-5)).clamp(0.,1.2)
                    target_code=target_code-j['wash']*asphalt*road_fraction*ramp(sedan-.15,.30)*(1.-.64*ramp(yy-328,4)*ramp(335-yy,4))[None,None,:,:]
                    mix=torch.maximum(mix,j['sedan']*sedan)
                    landmark=ramp(xx-301,5)*ramp(330-xx,5)*ramp(yy-265,6)*ramp(277-yy,6)
                    drift=(offset*landmark[None,None,:,:]).sum((2,3),keepdim=True)/landmark.sum().clamp_min(1.)
                    frac=((offset*drift).sum(1,keepdim=True)/drift.square().sum(1,keepdim=True).clamp_min(1e-5)).clamp(0.,1.15)
                    target_code=target_code-j['subtract']*drift*frac*ramp(signals-.12,.24)
                    mix=torch.maximum(mix,j['signal']*signals)
                if j['roll']<=n<27:
                    clean=z.float()-sigma*p.float()
                    def center(area):
                        return (clean*area[None,None,:,:]).sum((2,3),keepdim=True)/area.sum().clamp_min(1.)
                    neutral=center(brown)
                    difference=center(bright)-neutral
                    level=((clean-neutral)*difference).sum(1,keepdim=True)/difference.square().sum(1,keepdim=True).clamp_min(1e-5)
                    amount=(level-j['knee']).clamp(0.,1.25)*front[None,None,:,:]
                    z=z.float()-j['reduce']*(1.-sigma)*amount*difference
                if n>=25:
                    visor=yy-345.1-1.13*(xx-446.5)
                    along=xx-446.5+.82*(yy-345.1)
                    marker=(ramp(4.2-visor.abs(),4)*ramp(7.5-along.abs(),5))[None,None,:,:]
                    original=torch.lerp(source_code.float(),start.float(),sigma)
                    base=target_code
                    mix=torch.maximum(mix,j['emblem']*marker)
                    if n==26:
                        discrepancy=target_code-z.float()
                        fine=discrepancy-torch.nn.functional.avg_pool2d(discrepancy,3,stride=1,padding=1)
                        target_code=target_code+marker*j['relief']*fine
                    target_code=target_code+(original-base)*marker*j['glint']
                z=torch.lerp(z.float(),target_code,mix.clamp(0,1))
                if j['roll']<=n<27:
                    grey=center(ramp(xx-32,10)*ramp(124-xx,10)*ramp(yy-55,10)*ramp(86-yy,10))
                    silver=center(ramp(xx-427,10)*ramp(503-xx,10)*ramp(yy-3,6)*ramp(33-yy,6))
                    illum=silver-grey
                    expo=((clean-grey)*illum).sum(1,keepdim=True)/illum.square().sum(1,keepdim=True).clamp_min(1e-5)
                    tone=((expo-j['pivot']).clamp(0.,j['limit'])+.16*(expo+.45).clamp(-.75,0.))
                    dry=ramp(yy-168,204)*(.62+.38*ramp(yy-324,122))
                    z=z-j['exposure']*(1-sigma)*tone*illum*dry[None,None,:,:]
                z=z.to(DT)
                after=sha(z.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                interventions.append(dict(step=n+1,kind='latent',before=before,after=after,seconds=time.monotonic()-ts,sigma=sigma))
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
    return dict(visionGrids=grids,programmable=interventions,editShape=list(edit.shape),resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1)+min(len(times),j['boats_end'])+j['region_steps']-j['boats_start'],peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
