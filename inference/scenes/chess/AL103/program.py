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

        # Route source VAE tokens only, before the first denoiser call.
        eh,ew=edit.shape[-2:]
        prior=edit.clone()
        ly=(torch.arange(eh,device=edit.device)+.5)[:,None]
        lx=(torch.arange(ew,device=edit.device)+.5)[None,:]
        def route(cx,cy,rx,ry,sx,sy,alpha):
            dx=round((sx-cx)*ew/724)
            dy=round((sy-cy)*eh/543)
            ox=(lx-cx*ew/724).abs()-rx*ew/724
            oy=(ly-cy*eh/543).abs()-ry*eh/543
            gain=(.5-torch.maximum(ox,oy)).clamp(0,1)*alpha
            donor=prior.roll((-dy,-dx),dims=(-2,-1))
            return torch.lerp(edit,donor,gain.to(edit.dtype))
        # Return to moving b1 to c3.
        # Empty b1 from b3 and replace the obscured side of b2 from h2.
        edit=route(306,448,10,14,270,489,1.)
        # Taper the white knight transfer where the adjacent pawn's base overlaps.
        dx=lx*724/ew-306
        dy=ly*543/eh-448
        top=((dy+16)/5).clamp(0,1)
        side=((8.-dx)/4).clamp(0,1)
        neck=((10.-dx.abs())/4).clamp(0,1)
        taper=torch.where(dy<-1,top*side,torch.where(dy<5,neck,torch.ones_like(dx)))
        edit=torch.lerp(prior,edit,taper.to(DT))
        edit=route(271,496,12,11,281,456,1.)
        # Two identical white knight symbols. g1 provides the dark-square representation.
        edit=route(456,162,9,9,530,202,1.)
        edit=route(434,202,9,9,436,162,1.)
        edit=route(269,480,9,7,423,476,1.)
        # Extend the left-facing muzzle feature using the adjacent VAE token.
        muzzle=torch.maximum((1-(lx*724/ew-289).abs()/5).clamp(0,1),
                             (1-(lx*724/ew-386).abs()/5).clamp(0,1))
        muzzle=muzzle*(1-(ly*543/eh-374).abs()/6).clamp(0,1)
        edit=torch.lerp(edit,prior.roll(-1,dims=-1),(.95*muzzle).to(DT))
        # Widen the outer part of the supporting hand in the source latent.
        u=lx*724/ew
        v=ly*543/eh
        shift=((u-324)/9).clamp(0,1)*((355-u)/18).clamp(0,1)
        shift=shift*((v-253)/9).clamp(0,1)*((294-v)/16).clamp(0,1)
        edit=torch.lerp(edit,prior.roll(-1,dims=-1),(.97*shift).to(DT))
        del prior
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
        blank_tick=time.monotonic()
        blank=encode(text,proc,'')
        torch.cuda.synchronize()
        blank_seconds=time.monotonic()-blank_tick
        intro=encode(text,proc,'将画面拍成自然清晰的国际象棋公开赛现场纪实照片。窗外已是深蓝夜色，夜场灯光温和，中央木质棋盘和面部明亮，邻桌和背后观众稍暗但清晰，左侧黄衣棋手看左下，右侧纯棕色小立领棋手看右下。保持人物的原姿态、手势、发型、服饰、视线和体型。保持原机位、物件和全部文字。1号桌实盘与电子盘原向同步，同一匹白马从b1移到c3，格号不变，b1空，c3各一匹，两格无遮挡，其他棋子不动。')
        torch.cuda.synchronize()
        intro_seconds=time.monotonic()-blank_tick-blank_seconds
        light_tick=time.monotonic()
        light=encode(text,proc,'体育摄影记者在赛场抓拍的国际象棋公开赛决赛新闻照片，未经修饰的真实相机直出。夜晚，场内柔和顶灯重点照亮中央木棋盘和棋手的脸，深绿色桌布，邻桌棋手和观众稍暗仍清楚。三位参赛者各自全神贯注，目光锐利专注，放松的肩膀，肘弯处堆着一层层衣褶，能看见皮肤的小瑕疵和细碎的发丝。中间黑色短发略乱的青年低头凝视棋盘，身穿藏蓝毛衣，一手手指轻靠下颌，另一手平放桌沿。左边长发披在肩后的黄衣棋手略微皱眉望着左下方。右边棋手黑发束在脑后，穿棕色小立领上衣，前领口有一道短开衩，脸微向右转，双眼睁开注视右下方。皮肤保留细微的毛孔和面部阴影。人物各自的长相、动作、服装和体型不变。保持原机位和全部文字。1号实盘与转播盘朝向、格号不变，同一匹浅木色白马从b1走到c3，两盘b1空、c3各一匹，手和阴影避开两格，其他棋子不动。玻璃窗外，深蓝的夜色里树木和黄色汽车隐在暗处，楼上窗户和沿街橱窗亮着暖白灯，光线从橱窗底下洒到人行道上，在地砖上反射出淡淡的琥珀色。室内散射光柔和地照出观众侧脸的明暗起伏和衣服褶皱，中央棋手的黑色短发有细碎的自然反光。保留店面原有招牌文字与门窗格局。')
        torch.cuda.synchronize()
        light_seconds=time.monotonic()-light_tick
        probe_tick=time.monotonic()
        probe=encode(text,proc,'体育摄影记者在赛场抓拍的国际象棋公开赛决赛新闻照片，未经修饰的真实相机直出。夜晚，场内柔和顶灯重点照亮中央木棋盘和棋手的脸，深绿色桌布，邻桌棋手和观众稍暗仍清楚。三位参赛者各自全神贯注，眼睛低垂，放松的肩膀，肘弯处堆着一层层衣褶，能看见皮肤的小瑕疵和细碎的发丝。中间短发青年身穿藏蓝毛衣，一手手指轻靠下颌，另一手平放桌沿。左边长发黄衣棋手看左下，右边黑发向后束起的棋手看右下，穿棕色长袖上衣，棕色短立领两端在颈前自然分开。布料在肩膀和臂弯处有自然皱褶。后排的观众受到柔和的侧上方漫射光，眉骨、颧骨和鼻翼的明暗过渡细腻，眼睛有微弱的反光。人物各自的长相、动作、服装和体型不变。保持原机位和全部文字。1号实盘与转播盘朝向、格号不变，同一匹浅木色白马从b1走到c3，两盘b1空、c3各一匹，手和阴影避开两格，其他棋子不动。窗外深蓝夜幕下是树木和店铺。')
        torch.cuda.synchronize()
        probe_seconds=time.monotonic()-probe_tick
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
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[reference],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())

        gy=(torch.arange(z.shape[-2],device=z.device)+.5)[:,None]*543/z.shape[-2]
        gx=(torch.arange(z.shape[-1],device=z.device)+.5)[None,:]*724/z.shape[-1]
        def area(a,b,c,d,w):
            delta=torch.minimum(torch.minimum(gx-a,c-gx),torch.minimum(gy-b,d-gy))
            return ((delta/w+.5).clamp(0,1))
        lettering=torch.stack([area(*b,8) for b in [
            (15,331,90,366),(0,369,81,399),(459,397,537,434),(476,451,566,497),
            (76,44,250,219),(403,30,573,215),(626,360,724,397),(226,509,451,526)]]).amax(0)
        geometry=torch.stack([area(*b,13) for b in [
            (0,124,79,205),(646,175,717,236),(0,0,724,100),(252,476,290,511)]]).amax(0)
        board=area(248,383,427,508,14)
        bfile=area(258,471,285,506,5)
        foreground=torch.stack([area(*b,20) for b in [
            (0,170,115,316),(292,184,446,367),(593,170,724,312)]]).amax(0)
        posture=torch.stack([area(*b,14) for b in [
            (10,139,79,232),(603,123,704,232),(316,246,375,295),(344,350,419,384),
            (632,281,724,326),(642,164,708,220)]]).amax(0)
        structure=torch.maximum(lettering,board)
        highlight=area(267,408,361,469,28)
        shape=torch.stack([area(*b,10) for b in [
            (37,175,79,224),(321,247,365,293),(644,170,716,240),(593,264,697,325),
            (341,350,412,380),(0,168,68,237)]]).amax(0)
        def smooth(v):
            return torch.nn.functional.avg_pool2d(v,5,1,2,count_include_pad=False)
        fingers=torch.stack([area(*b,9) for b in [
            (320,249,378,302),(0,292,53,321),(347,351,413,380),
            (598,276,720,323),(38,199,73,222)]]).amax(0)
        def local(v):
            return torch.nn.functional.avg_pool2d(v,9,1,4,count_include_pad=False)
        edge=edit.float()-local(edit.float())
        contrast_ref=local(edge.square()).clamp_min(.008)
        chin=area(328,257,367,300,11)
        horse=area(293,435,318,464,10)
        neckline=area(649,229,696,247,11)
        digits=area(328,255,362,282,7)
        rear=torch.stack([area(*b,23) for b in [
            (-15,125,71,208),(332,124,369,198),(611,115,683,217),
            (86,222,611,358)]]).amax(0)*(1-foreground)*(1-lettering)
        protect=torch.stack([area(*b,11) for b in [
            (320,220,377,294),(652,187,714,242),(292,433,320,464)]]).amax(0)
        faces=[area(*b,8) for b in [(3,202,33,228),(333,224,369,252),(668,201,704,226)]]
        observers=[area(*b,9) for b in [(27,131,48,152),(339,133,355,152),(642,132,660,152)]]
        spectators=torch.stack([area(*b,16) for b in [
            (17,121,63,173),(332,120,372,177),(628,120,671,181)]]).amax(0)
        def means(features,m):
            return (features*m).sum((2,3),keepdim=True)/m.sum().clamp_min(.1)
        moved=area(299,438,312,462,6)
        fixed=area(402,478,415,502,6)
        # Release part of the low-poly image condition in the material pass.
        anchors=torch.stack([structure,fingers,neckline,bfile,protect]).amax(0)
        lock_pose=area(22,164,78,220,14)
        anchors=torch.maximum(anchors,lock_pose)
        wrist_edges=area(-9,288,34,324,10)+area(65,288,139,329,15)+area(634,282,738,327,10)
        car=area(592,173,627,205,8)+area(663,162,681,181,7)
        anchors=torch.maximum(anchors,torch.maximum(wrist_edges,car))
        drape=area(-6,244,36,290,11)
        placket=area(664,251,686,270,6)
        anchors=torch.maximum(anchors,torch.maximum(drape,placket))
        cloth_pairs=[(drape,area(39,250,66,285,7)),(placket,area(641,247,657,272,7)+area(692,247,710,272,7))]
        strength=.44+.17*spectators
        released=(edit.float()*(1.-strength*(1.-anchors))).to(DT)
        upper=area(655,17,696,30,5)+area(262,17,274,30,5)
        wall=area(650,39,698,64,8)+area(265,40,285,61,6)
        shop=area(270,106,391,175,16)+area(682,105,738,168,20)+area(-9,106,65,168,17)
        pavement=area(252,176,386,199,20)
        outside=(.89*shop+.55*pavement)*(1.-spectators)*(1.-foreground)*(1.-posture)
        outside=outside*(1.-area(326,87,365,197,18))*(1.-area(301,126,319,184,9))
        # The knight heads must project toward file a from the neck.
        noses=area(284,372,293,378,4)+area(381,372,390,378,4)
        car_panel=area(607,180,621,199,6)
        right_muzzle=area(381,366.5,395,376.5,4)
        margins=area(-8,293,24,321,9)+area(699,284,734,319,9)
        nearby=area(-12,243,138,340,8)+area(568,242,738,340,8)
        query=(margins.flatten()>0).nonzero().flatten()
        known=((margins.flatten()==0)&(nearby.flatten()>.5)).nonzero().flatten()
        points=torch.stack([gx.expand(eh,ew),gy.expand(eh,ew)]).reshape(2,-1)
        feat=torch.cat([edit.float().reshape(16,-1),points/79.],dim=0).T.contiguous()
        dist=torch.cdist(feat[query],feat[known]).square()
        affinity=torch.softmax(-dist/1.3,dim=1)
        near_faces=torch.stack([area(*b,8) for b in [
            (-5,198,47,231),(326,216,377,253),(664,192,715,232)]]).amax(0)*(1.-fingers)
        # Compare the signed distance from two material centres before and during the edit.
        seams=[]
        for region,skin,other in [
            (area(650,228,699,245,6),area(668,226,677,236,4),area(651,249,668,263,5)+area(690,249,706,263,5)),
            (area(50,203,66,219,5),area(31,210,38,218,4)+area(10,211,25,222,5),area(43,212,50,231,4))]:
            aa,bb=means(edit.float(),skin),means(edit.float(),other)
            unit=aa-bb
            coord=((edit.float()-bb)*unit).sum(1,keepdim=True)/unit.square().sum(1,keepdim=True).clamp_min(.05)
            seams.append((region,skin,other,((coord-.5)*1.3+.5).clamp(-.12,1.12)))
        front_seam=area(664,249,685,285,6)
        side_a=area(650,239,660,294,5)
        side_b=area(689,239,700,294,5)
        mix=((gx-655.)/39.).clamp(0.,1.)
        def avg_row(change,m):
            return (change*m).sum(-1,keepdim=True)/m.sum(-1,keepdim=True).clamp_min(.1)
        # Fit quadratic response in each local reference set.
        # Precompute the linear weights for ridge regression in source space.
        localfits=[]
        for roi,pool,limit in [
            (area(11,232,50,246,6), area(8,216,59,263,7), .83),
            (area(709,33,738,62,7), area(649,34,738,69,4), .94)]:
            roots=((pool>.45)&(roi<.05)).flatten().nonzero().flatten()
            sample=(roi>0).flatten().nonzero().flatten()
            raw=edit.float().reshape(16,-1)
            linear=raw[:,roots]
            center=linear.mean(1,keepdim=True)
            # A quadratic kernel captures source interactions across all latent channels.
            def quadratic(v):
                v=v-center
                return torch.cat([v,.24*(v[:,None,:]*v[None,:,:]).reshape(256,-1)])
            raw_ref=quadratic(linear)
            raw_sample=quadratic(raw[:,sample])
            x=raw_ref
            y=raw_sample-x.mean(1,keepdim=True)
            x=x-x.mean(1,keepdim=True)
            mat=x.T@x+torch.eye(x.shape[1],device=z.device)*1.25
            y=x.T@y
            # Convergent symmetric iteration, no custom CUDA kernels.
            alpha=1./mat.abs().sum(1).amax()
            beta=alpha*y
            for j in range(32):
                beta=beta+alpha*(y-mat@beta)
            localfits.append((roots,sample,beta,limit*roi.flatten()[sample]))
        # Preserve the narrow joins also in the middle part of image conditioning.
        joints=area(643,165,668,201,8)+area(11,230,49,247,6)+area(654,228,696,253,6)
        released=torch.lerp(released,edit,joints.to(DT))
        # Infer sub-token body movement from upper torso beside each neckline.
        collars=[(area(29,149,54,162,7),area(25,155,59,174,6)),
                 (area(636,147,661,164,6),area(629,151,667,172,6))]
        ref0=edit.float()
        grad=[.5*(ref0.roll(-1,i)-ref0.roll(1,i)) for i in (-1,-2)]
        robust_edges=[               (area(115,287,129,322,7),area(106,254,129,294,6)),
               (area(587,281,599,310,6),area(590,244,608,281,8))]
        main_sleeve=area(397,303,436,349,14)+area(297,317,325,356,13)
        crowns=[area(333,191,370,213,9),area(3,180,37,197,7),area(678,178,709,189,8)]
        jerseys=[area(303,288,422,351,21)*(1.-fingers), area(11,255,95,293,16),
                 area(608,251,701,294,19), area(26,159,58,190,10)*(1.-foreground),
                 area(344,154,360,179,9),area(630,157,657,199,12)*(1.-joints)]
        light_samples=[
            (area(406,303,426,318,6),area(302,283,310,310,5)),
            (area(38,248,78,270,6),area(16,282,54,301,5)),
            (area(676,194,703,205,4),area(665,222,683,229,4)),
            (area(358,220,366,231,4),area(332,223,338,233,4)),
            (area(193,406,220,434,6),area(40,461,57,492,5))]
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            reference=released if 6<=n<=20 else edit
            if 3<=n<=10:
                reference=torch.lerp(reference,edit*.20,(.78*main_sleeve).to(DT))
            p=forward(intro if n in (0,2,3) else probe if n==1 or 10<=n<=14 else light if 4<=n<=9 else pos)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(blank if n<8 else neg)
                guidance=2.65+1.35*foreground-(.4 if n<10 else -.55)*board-.55*lettering
                if 3<=n<=23:
                    guidance=guidance+1.8*spectators
                if 9<=n<=24:
                    guidance=guidance+near_faces*(1.15 if n<17 else -1.65)
                if 15<=n<=25:
                    # Keep the late guided signal from falling off at skin and hair.
                    natural=area(323,185,380,261,11)+area(329,261,364,299,11)+area(359,358,394,368,6)
                    guidance=guidance+(1.1 if n<17 else 2.65)*near_faces+.96*natural.clamp(0,1)+.52*spectators
                conditional=p
                p=q+guidance.to(DT)*(p-q)
                if 15<=n<=25:
                    # Remove constant and first spatial moments of the excess guide on each far face.
                    residual=p.float()-conditional.float()
                    for idx,region in enumerate(observers):
                        cx=means(gx.expand(eh,ew)[None,None],region)
                        cy=means(gy.expand(eh,ew)[None,None],region)
                        ux=gx-cx
                        uy=gy-cy
                        trend=means(residual,region)
                        for axis in (ux,uy):
                            slope=means(residual*axis,region)/means(axis.square(),region).clamp_min(.1)
                            trend=trend+slope*axis
                        attenuation=(.60,.38,.88)[idx]
                        p=(p.float()-attenuation*region*trend).to(DT)
                if 2<=n<=18:
                    tau=t0.float().item()/1000.
                    away=z.float()-tau*conditional.float()-edit.float()
                    extra=p.float()-conditional.float()
                    # Subtract the component of excess guidance that increases local deviation.
                    coef=(extra*away).sum(1,keepdim=True)/away.square().sum(1,keepdim=True).clamp_min(.02)
                    p=(p.float()-.92*protect*coef.clamp_max(0)*away).to(DT)

            # Flow velocity correction, before the native scheduler. No final-step override.
            if 0<=n<=26:
                sigma=(t0.float().item()/1000.)
                delta=z.float()-sigma*p.float()-edit.float()
                low=smooth(delta)
                correction=.08*geometry*delta if n<14 else 0.
                if n<12:
                    correction=correction+structure*(.48*delta-.22*low)+.32*posture*(delta-.30*low)
                if n>=12:
                    correction=correction+lettering*(.48*(delta-low)+.09*low)
                if 6<=n<=15:
                    correction=correction+.30*bfile*(delta-.75*low)
                if 4<=n<=15:
                    correction=correction+board*(.16*(delta-low)+.02*low)
                if 12<=n<=23:
                    correction=correction+.18*highlight*low+.17*shape*(delta-.63*low)
                if n<19:
                    edge_p=delta+edge-local(delta)
                    factor=(local(edge_p.square())/contrast_ref).sqrt().clamp(.67,1.45)
                    preserve=edge_p-factor*edge
                    hand=(.98 if n<10 else .62)*preserve+(.22 if n<10 else .06)*local(delta)
                    correction=torch.lerp(correction,hand,fingers)
                if 19<=n<=21:
                    correction=torch.lerp(correction,.42*(delta-.72*low),chin)
                if n<16:
                    correction=torch.lerp(correction,.58*delta-.34*low,neckline)
                if n<12:
                    correction=torch.lerp(correction,.97*delta-.54*low,digits)
                if 8<=n<=18:
                    correction=correction+.29*rear*local(delta)
                if 5<=n<=18:
                    # Match a fraction of the change in feature means only. No spatial detail transfer.
                    gain=sum(means(delta,f) for f in faces)/len(faces)
                    for m in observers:
                        shift=(means(delta,m)-gain).clamp(-.9,.9)
                        correction=correction+.55*(.4*m+.6*smooth(m[None,None,:,:])[0,0])*shift
                if 7<=n<=21:
                    # Contrast of upper window against facade in this step, no texture transfer.
                    estimate=edit.float()+delta
                    beam=(means(estimate,upper)-means(estimate,wall)).clamp(-1.35,1.35)
                    correction=correction-(.62 if n<16 else .27)*outside*beam
                    scatter=smooth(spectators[None,None,:,:])[0,0]
                    correction=correction-(.115 if n<17 else .05)*scatter*beam
                if 11<=n<=23:
                    other=low.roll((-9,-22),dims=(-2,-1))
                    correction=correction+horse*(.36*(low-other)-.12*low)
                if 13<=n<=25:
                    # Preserve relief while matching the estimated clean feature means.
                    current=edit.float()+delta
                    bias=(means(current,moved)-means(current,fixed)).clamp(-.52,.52)
                    correction=correction+.81*horse*bias
                if 6<=n<=21:
                    # Follow current head features one latent cell left. Preserve the support and pawn.
                    clean=edit.float()+delta
                    toward=clean.roll(-1,dims=-1)
                    correction=torch.lerp(correction,.87*(clean-toward),noses)
                if n<18:
                    correction=torch.lerp(correction,.81*delta-.48*low,wrist_edges)
                    correction=torch.lerp(correction,.74*delta-.21*low,car)
                if 7<=n<=21:
                    correction=correction+.48*car_panel*beam
                if 10<=n<=23:
                    estimate=edit.float()+delta
                    from_b8=estimate.roll(21,dims=-1)
                    wood=means(estimate,area(291,375,299,385,4))
                    felt=means(estimate,area(258,366,278,374,4))
                    bg=((from_b8-wood)*(felt-wood)).sum(1,keepdim=True)/(felt-wood).square().sum(1,keepdim=True).clamp_min(.02)
                    correction=torch.lerp(correction,.94*(estimate-from_b8),right_muzzle*(1.-.93*bg.clamp(0,1)))
                if 4<=n<=23:
                    # Use non-edge areas with similar VAE features to predict local lighting change.
                    changes=delta.reshape(16,-1)
                    expected=changes[:,known]@affinity.T
                    groups=correction.reshape(16,-1).clone()
                    groups[:,query]=torch.lerp(groups[:,query],.92*changes[:,query]-.66*expected,margins.flatten()[query])
                    correction=groups.reshape_as(delta)
                if 2<=n<=20:
                    for m,ref in cloth_pairs:
                        # Constrain only the direction of excess feature change in the patch.
                        excess=delta-means(delta,ref)
                        axis=means(excess,m)
                        project=(excess*axis).sum(1,keepdim=True)/axis.square().sum(1,keepdim=True).clamp_min(.03)
                        pull=project.clamp(0,2.)*axis
                        correction=torch.lerp(correction,.76*pull+.12*excess,m)
                if 3<=n<=21:
                    now_clean=edit.float()+delta
                    for region,skin,other,target_coord in seams:
                        a_now,b_now=means(now_clean,skin),means(now_clean,other)
                        axis=a_now-b_now
                        observed=((now_clean-b_now)*axis).sum(1,keepdim=True)/axis.square().sum(1,keepdim=True).clamp_min(.05)
                        correction=correction+(.63 if n<16 else .36)*region*(observed-target_coord).clamp(-.75,.75)*axis
                if 10<=n<=22:
                    # Estimate appearance change across the plain front from both sides at the same height.
                    expected=torch.lerp(avg_row(delta,side_a),avg_row(delta,side_b),mix)
                    correction=torch.lerp(correction,0.84*(delta-expected),front_seam)
                if 10<=n<=21:
                    # Compare face relief with the front row at the current noise level.
                    est=edit.float()+delta
                    def bandpower(m):
                        return means((est-smooth(est)).square(),m).mean(1,keepdim=True)
                    power=sum(bandpower(f) for f in faces)/len(faces)
                    for region in observers:
                        gap=((power/(bandpower(region)+.003)).sqrt()-1.).clamp(0.,.55)
                        correction=correction-.65*gap*region*(est-smooth(est))
                if 10<=n<=21:
                    changes=delta.reshape(16,-1)
                    groups=correction.reshape(16,-1).clone()
                    for roots,sample,beta,weight in localfits:
                        values=changes[:,roots]
                        anchor=values.mean(1,keepdim=True)
                        prediction=anchor+((values-anchor)@beta).clamp(-.48,.48)
                        groups[:,sample]=torch.lerp(groups[:,sample],changes[:,sample]-prediction,weight)
                    correction=groups.reshape_as(delta)
                if 1<=n<=23:
                    # Keep the structure and part of the native change in local lighting.
                    move_light=local(delta)
                    constrained=.93*delta-(.48 if n<13 else .74)*move_light
                    correction=torch.lerp(correction,constrained,joints*(1. if n<18 else .76))
                if 2<=n<=22:
                    # Fit translation and channel offsets to the surrounding material jointly.
                    for region,shirt in collars:
                        surround=shirt*(1-region)
                        center=means(delta,surround)
                        u,v=[g-means(g,surround) for g in grad]
                        def product(x,y):
                            return means(x*y,surround).sum(1,keepdim=True)
                        a=product(u,u)+.14
                        b=product(u,v)
                        c2=product(v,v)+.14
                        d1=product(u,delta-center)
                        d2=product(v,delta-center)
                        den=(a*c2-b*b).clamp_min(.01)
                        sx=((c2*d1-b*d2)/den).clamp(-.36,.36)
                        sy=((a*d2-b*d1)/den).clamp(-.36,.36)
                        expect=.82*center+sx*u+sy*v
                        correction=torch.lerp(correction,.91*(delta-expect),region)
                if 3<=n<=21:
                    # Estimate surrounding color drift by regularized geometric median.
                    for seam,near in robust_edges:
                        support=near*(1.-seam)
                        med=means(delta,support)
                        for _i in range(4):
                            mass=support*torch.rsqrt((delta-med).square().mean(1,keepdim=True)+.006)
                            med=means(delta,mass)
                        robust=delta-.82*med
                        excess=robust*(1.-.12*torch.rsqrt(robust.square().mean(1,keepdim=True)+.0144))
                        correction=torch.lerp(correction,.97*excess,seam)
                if 13<=n<=23:
                    # Consensus illumination vector across materials in the same prediction.
                    current=edit.float()+delta
                    diffs=torch.cat([means(current,hi)-means(current,lo) for hi,lo in light_samples])
                    rays=torch.nn.functional.normalize(diffs,dim=1)
                    direction=rays.mean(0,keepdim=True)
                    for _ in range(3):
                        agree=(direction*rays).sum(1,keepdim=True).clamp_min(.03)
                        direction=torch.nn.functional.normalize((agree*rays).sum(0,keepdim=True),dim=1)
                    for zone in crowns+faces:
                        glint=((current-means(current,zone))*direction).sum(1,keepdim=True)
                        gain=(.50 if any(zone is a for a in crowns) else .21)
                        boost=gain*(.16+.84*torch.sigmoid(4.*glint))
                        correction=correction-zone*boost*direction
                    for roi in observers+jerseys:
                        shine=((current-means(current,roi))*direction).sum(1,keepdim=True)
                        weight=(.30 if any(roi is a for a in observers) else .36)
                        broad=smooth(shine)
                        relief=(shine-.58*broad).clamp(-1.,1.)
                        boost=weight*(.53+.66*torch.tanh(2.1*relief))
                        if any(roi is a for a in jerseys):
                            # Local illumination from like-material support perpendicular to the light axis.
                            gap=current-means(current,roi)-shine*direction
                            mismatch=gap.square().mean(1,keepdim=True)
                            scale=means(mismatch,roi).clamp_min(.035)
                            support=roi/(1.+.54*mismatch/scale)
                            def weighted_illum(kernel):
                                return kernel(shine*support)/kernel(support).clamp_min(.018)
                            middle=weighted_illum(smooth)
                            broad_cloth=weighted_illum(local)
                            curvature=(.78*middle+.22*shine-broad_cloth)
                            # The light yellow knit needs a broader transition than the dark wool.
                            if roi is jerseys[1]:
                                boost=.62*boost-.24*torch.tanh(2.65*curvature)*support
                            else:
                                boost=boost+.64*torch.tanh(2.65*curvature)*support
                        correction=correction-roi*boost*direction
                p=(p.float()+correction/max(sigma,.09)).to(DT)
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
    return dict(textCount=6,probeSeconds=probe_seconds,lightSeconds=light_seconds,introSeconds=intro_seconds,blankSeconds=blank_seconds,edit_shape=list(edit.shape),routes=8,t_schedule=[float(v) for v in scheduler.timesteps],resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])

