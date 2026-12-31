import os,gc,time,ast,hashlib,math
NOISE='c4c16a5d9410c2c97dc443d6ad3761487266c618ada3fb7c799ba89fda96bd76'
def sha(b):return hashlib.sha256(b).hexdigest()
def generate(source,j,target,event):
    dev=[0,1]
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
    spans=[]
    def encode(text,proc,caption):
        ins=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(im,384)],padding=True,return_tensors='pt').to('cuda:0')
        features=text(**{k:ins[k] for k in ('input_ids','attention_mask','pixel_values','image_grid_thw')},output_hidden_states=True,use_cache=False)[-1]
        result=features[ins['attention_mask'].bool()][64:].unsqueeze(0).contiguous().clone().to(DT)
        ids=ins['input_ids'][ins['attention_mask'].bool()][64:]
        vals,counts=torch.unique_consecutive(ids,return_counts=True)
        idx=int(counts.argmax().item())
        lo=int(counts[:idx].sum().item())
        hi=lo+int(counts[idx].item())
        spans.append([lo,hi,int(vals[idx].item()),ins['image_grid_thw'].tolist()])
        return result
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
        extra_tick=time.monotonic()
        prior=encode(text,proc,'把这幅低模图完全转成真实相机拍摄的深夜新闻直播现场照片。镜头、布局和物件原位不变。左下角真实的导播手从深青色布袖伸出，手背朝上，略弯的手指搭在原来的白色推子上，指甲、指缝和接触阴影清晰。暗室内金属调音台折射显示器和指示灯的微光。成年男主播身穿藏蓝西装白衬衫红领带，真实皮肤、自然发丝和衣褶，双手落桌。专业的红蓝灯光。两台直播屏幕各自特写同一真人颈部以下的衣袖和双手，桌上仍有红杯、话筒和纸。回放保留日间画面。窗外深夜暴雨，雨水沿玻璃流下，积水倒映橙色路灯和楼房灯光。红色踏板车及远处左蓝右红两人原位。只把 ON AIR 旁的时钟改成琥珀黄色的“23:08:45”，其他所有文字数字原样保留。')
        surface=encode(text,proc,'把这幅低模图完全转成真实相机拍摄的深夜新闻直播现场照片。镜头、布局和物件原位不变。左下角露出一只真人的手，深青色衬衣袖肘有自然褶皱。手背朝上，深色窄袖口露出手腕，食指屈曲搭在白色推子帽的边沿。可见中指与无名指错落的指节和自然的短指甲，指间投下细细的阴影。暗室内金属调音台折射显示器和指示灯的微光。成年男主播身穿藏蓝西装白衬衫红领带，真实皮肤、自然发丝和衣褶，双手落桌。专业的红蓝灯光。两台直播屏幕各自特写同一真人颈部以下的衣袖和双手，桌上仍有红杯、话筒和纸。回放保留日间画面。窗外深夜暴雨，雨水沿玻璃流下，积水倒映橙色路灯和楼房灯光。红色踏板车及远处左蓝右红两人原位。只把 ON AIR 旁的时钟改成琥珀黄色的“23:08:45”，其他所有文字数字原样保留。')
        flat=encode(text,proc,'这是一张电视台深夜暴雨突发新闻直播期间的低多边形游戏截图，所有物件均为粗糙三维建模，人物是塑料玩偶，色块平涂，控制台只有方块。顶端 ON AIR 红灯牌右侧的黑底时钟保留琥珀黄色数字，只把小时数从12换成23，完整显示金黄色的“23:08:45”。窗外正下着倾盆大雨，临街玻璃满是流动雨痕与水珠，凌晨的街面一片漆黑，深蓝色积水上是明亮的橘黄色路灯倒影与对面建筑门窗暖光反射，湿漉漉的红色踏板车停在原位，远处仍是左浅蓝右红上衣的两个人。演播室有专业红蓝照明，正中成年男主播皮肤塑料质地，眼窝没有阴影，头发一整块，藏蓝西装红领带，双手如平板一般放在桌面。三台显示器保持各自原有颈部以下的桌面特写，保留杯子、纸、手、话筒，两路直播同步红蓝灯光，回放保留原白天画面。暗处能看清受屏幕柔光照亮的控制台、指示灯和导播手指接触推子。左下深青袖子是塑料圆管，假手连成僵直尖锥，手指粘连没有指缝、指甲和关节。保留所有其余文字数字、物体、布局和原镜头角度，简单低模卡通风格和渲染。')
        wet=encode(text,proc,j['prompt'].replace('湿漉漉的红色踏板车停在原位','透过满是雨滴的玻璃可见一辆真实的红色城市踏板摩托车，右向侧面，停在原位。黑色湿座垫上泛着冷光，圆润的红色烤漆外壳和前轮护泥板上有窄窄的橘色街灯高光。两只黑色后视镜，真实金属轮毂，橡胶轮胎接触湿地'))
        torch.cuda.synchronize(0)
        extra_sec=time.monotonic()-extra_tick
        del text,proc
        clear()
        assert spans[0]==spans[1]==spans[2]==spans[3]==spans[4]==spans[5]
        lo,hi=spans[0][:2]
        def less_visual(p):
            if hi-lo<48:return p
            v=p[:,lo:hi].float()
            return torch.cat((p[:,:lo],(0.38*v+0.62*v.mean(1,keepdim=True)).to(DT),p[:,hi:]),dim=1)
        glossy=less_visual(wet)
        p_weak=less_visual(pos)
        s_weak=less_visual(surface)
        m_weak=less_visual(prior)
        flat_weak=less_visual(flat)
        event('load')
        net=native.newnet('dit')
        for name,child in net.named_children():
            if name!='transformer_blocks':child.cuda()
        group=net.transformer_blocks
        assert len(group)==60
        resident=0
        class Peer(torch.nn.Module):
            def __init__(self,b,end):
                super().__init__()
                self.block=b;self.end=end
            def forward(self,*args,**kw):
                with torch.cuda.device(1):
                    y=self.block(*move(args,'cuda:1'),**move(kw,'cuda:1'))
                    return move(y,'cuda:0') if self.end else y
        for i,b in enumerate(group):
            d=1 if len(dev)>1 and i>=30 else 0
            room=min(int(os.environ['SL60_CAP_'+str(d)])*1048576-torch.cuda.memory_reserved(d),torch.cuda.mem_get_info(d)[0])
            if i in native.bank or room>sum(x.nbytes for x in b.parameters())+((7300 if d==0 else 2900)*1048576):
                native.pin(b,i,'cuda:'+str(d))
                if d:group[i]=Peer(b,True)
                resident+=1
            else:group[i]=Route(b)
        del b
        event('resident',layers=resident,capMiB=cap//1048576)
        scheduler=FlowMatchScheduler('Qwen-Image')
        scheduler.set_timesteps(28,denoising_strength=1.0,dynamic_shift_len=4800,exponential_shift_mu=None)
        assert len(scheduler.timesteps)==28
        taps=[12,20,28,36]
        stats=dict(hits=0,taps=taps,samples=[])
        def costume(module,args,out):
            seq=out if isinstance(out,(list,tuple)) else [out]
            ids=[k for k,h in enumerate(seq) if torch.is_tensor(h) and h.ndim==3 and h.shape[1]==9600]
            if len(ids)!=1:return
            jx=ids[0]
            h=seq[jx]
            g,ref=h.chunk(2,dim=1)
            v=g.float()
            a,b=body_pair.to(h.device).unbind(0)
            def moments(weight):
                u=weight/weight.sum().clamp_min(0.1)
                ctr=(u*v).sum(1,keepdim=True)
                spread=((u*(v-ctr).square()).sum(1,keepdim=True)+1e-6).sqrt()
                return ctr,spread
            ma,sa=moments(a)
            mb,sb=moments(b)
            direction=0.56*(ma-mb)+(v-mb)*((sa/sb).clamp(0.70,1.45)-1)
            size=v.norm(dim=-1,keepdim=True).clamp_min(1e-5)
            step=(0.13 if n<18 else 0.08)*b*direction
            w=v+step
            w=w*size/w.norm(dim=-1,keepdim=True).clamp_min(1e-5)
            if n in (9,15,21) and stats['hits']%8<4:
                stats['samples'].append([n+1,stats['hits']%4,float(torch.nn.functional.cosine_similarity(ma,mb,dim=-1).item()),float(((w-v).norm(dim=-1,keepdim=True)/size).amax())])
            res=list(seq)
            res[jx]=torch.cat((w.to(g.dtype),ref),dim=1)
            stats['hits']+=1
            if type(out) is tuple:return tuple(res)
            if type(out) is list:return res
            return res[jx]
        def forward(p):
            handles=[]
            try:
                if 9<=n<23:
                    for i in taps:handles.append(group[i].register_forward_hook(costume))
                return predict(p)
            finally:
                for h in handles:h.remove()
        def predict(p):
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[edit],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        times=[]
        assert edit.shape==z.shape
        Y,X=torch.meshgrid((torch.arange(120,device=z.device)+0.5)*543/120,(torch.arange(160,device=z.device)+0.5)*724/160,indexing='ij')
        def box(l,u,r,b,m=5):
            return (0.5+torch.minimum(torch.minimum(X-l,r-X),torch.minimum(Y-u,b-Y))/m).clamp(0,1)
        def union(*areas):
            return torch.stack(areas).amax(0)
        letter=union(box(29,114,154,235),box(206,217,320,233),box(207,330,320,349),box(38,311,148,333),box(249,231,375,247),box(347,298,470,328),box(611,173,685,326),box(348,330,672,381),box(88,449,649,465),box(17,474,653,496),box(382,157,590,190))
        screen=union(box(8,249,157,323,12),box(168,253,326,344,12),box(160,128,323,228,12))
        street=union(box(483,203,505,253,10),box(558,202,573,253,9),box(482,233,566,284,10))
        src_lat=edit.float()
        live=union(box(168,257,324,331,14),box(163,131,321,217,14))
        body=union(box(378,219,445,289,12),box(88,402,157,435,11))
        gear=box(48,385,672,449,17)
        reduce=(0.49*box(379,219,444,289,13)+0.17*box(100,404,151,429,14)).clamp(0,0.55)
        def avg(v,w):
            return (v*w).sum((-2,-1),keepdim=True)/w.sum().clamp_min(1)
        desk=union(box(442,280,484,293),box(355,278,377,292))
        navy=union(box(391,254,404,270),box(417,254,428,270))
        window=box(449,209,479,269)
        ldesk=union(box(165,180,316,215,17),box(173,304,322,333,14))
        suit=live*(1-ldesk)
        lwin=union(box(286,255,323,294,15),box(166,131,213,178,15))
        deskref=avg(src_lat,box(171,194,189,209))
        clothref=avg(src_lat,box(301,164,318,188))
        def match(v):
            return torch.nn.functional.cosine_similarity(v,src_lat,dim=1)[0]
        dsim=match(deskref)
        csim=match(clothref)
        white=ldesk*torch.sigmoid((dsim-0.47)*10)
        wool=live*torch.sigmoid((csim-0.42)*10)
        cup=union(box(192,178,214,201,8),box(218,307,248,334,9))
        floor=union(box(493,302,567,324,8),box(113,340,166,370,8),box(174,353,336,369,7),box(712,277,724,365,9))
        glass=union(box(381,144,479,223,20),box(452,208,568,301,14))*(1-letter)*(1-street)
        sill=box(493,300,569,313,6)
        header=box(117,48,265,106,30)
        reduce=torch.maximum(reduce,glass*0.24)
        metal=union(box(70,384,580,420,14),box(170,399,616,447,16))*(1-box(67,395,170,448,18))
        front=union(box(15,378,706,468,24),box(642,382,724,481,22))
        front=front*(1-box(88,406,163,434,13))*(1-letter)
        photo=box(377,219,445,288,16)
        actor=union(box(382,251,403,277,9),box(418,251,440,277,9))
        screenbody=union(box(240,142,318,201,11),box(221,266,314,309,11))
        receiver=screenbody*wool*(1-letter)*(1-cup)
        wardrobe=union(box(233,146,318,189,12),box(222,265,316,303,11),box(294,185,319,205,8))
        tie=box(250,252,282,309,12)
        wardrobe=wardrobe*(1-letter)*(1-cup)*(1-white)*(1-tie)
        replay=union(box(55,260,87,294,10),box(110,260,128,280,9),box(123,274,140,288,8))
        replay=replay*(1-box(82,248,109,295,10))*(1-letter)
        wardrobe=torch.maximum(wardrobe,replay)
        body_pair=torch.nn.functional.avg_pool2d(torch.stack((actor,receiver))[:,None],2,2).reshape(2,1,4800,1)
        palm=union(box(115,411,145,428,11),box(135,408,156,420,8))
        cloth=union(box(0,441,63,469,15),box(58,432,90,452,10),box(86,417,119,438,10))
        arm=union(palm,cloth)*(1-letter)
        capzone=union(box(139,418,157,427,7),box(151,412,157,423,5),box(117,409,130,415,6))
        cuff=union(box(107,418,121,435,8),box(112,428,125,436,8))
        arm=cloth*(1-letter)*(1-box(95,405,163,438,12))
        finger=palm*(1-0.70*capzone)*(1-cuff)
        drape=arm
        # Soft weighting of the three displays on the denoising lattice (source coordinates).
        def quad(points):
            bounds=[]
            for (x,y),(u,v) in zip(points,points[1:]+points[:1]):
                bounds.append(((u-x)*(Y-y)-(v-y)*(X-x))/math.hypot(u-x,v-y))
            return (0.5+torch.stack(bounds).amin(0)/5.5).clamp(0,1)
        feeds=union(quad([(153,125),(321,130),(323,231),(160,234)]),
                    quad([(165,256),(323,252),(326,346),(170,353)]),
                    quad([(0,251),(147,242),(157,320),(8,335)]))
        void=box(61,45,209,89,12)
        whites=union(desk,box(396,284,423,292,6))
        onhands=union(box(230,184,253,207,10),box(257,204,297,218,9),box(248,304,275,324,10),box(288,300,315,320,10),
                      box(84,293,111,309,9),box(123,286,142,301,9))
        onreds=union(cup,box(66,297,95,321,9),box(268,130,291,181,10),box(257,255,278,304,11),box(86,249,106,291,10))
        keytext=union(box(209,128,272,146,8),box(166,254,217,273,8))
        history=box(0,236,159,339,9)
        # Gather radiance along the denoising grid. Top and rear surfaces have limited visibility.
        receive=union(box(1,244,343,398,27),box(1,369,328,447,35),box(155,125,344,252,21))
        receive=receive*(1-feeds)*(1-0.78*letter)*(1-0.5*onreds)
        tone_area=union(front,gear,box(0,114,155,372,23),box(611,163,723,376,18),box(348,210,576,328,30),0.72*feeds,0.68*box(356,123,570,211,18))
        tone_area=tone_area*(1-0.9*letter)*(1-0.75*onhands)*(1-0.55*photo)*(1-0.65*palm)*(1-0.8*onreds)
        red_keys=union(box(244,408,254,426),box(312,410,321,421),box(372,413,381,422),box(396,408,407,421))
        blue_wall=union(box(6,136,25,232,8),box(24,336,51,357,8))
        # Keep light sources and their specular reflection, plus skin, out of the density correction.
        neutral_surfaces=union(gear,box(0,119,150,369,20),box(680,177,719,291,10),0.32*wardrobe,0.48*box(637,417,671,455,9))
        tone_area=tone_area*neutral_surfaces*(1-palm)*(1-cuff)*(1-0.86*drape)
        shadow_surface=gear*(1-letter)*(1-union(palm,cuff,cloth,box(0,410,98,469,22)))
        bike=union(box(481,246,526,281,9),box(533,234,559,269,10),box(539,259,565,283,9))
        bike=bike*(1-box(513,222,522,299,5))*(1-box(551,205,576,245,8))
        wheels=union(box(483,266,519,284,8),box(539,263,566,283,8))
        glassline=box(497,235,503,291,8)
        backs=box(476,263,516,288,7)
        saddle=box(480,241,519,253,6)
        rear=union(backs,0.83*saddle,0.66*glassline)
        coach=bike*(1-0.67*wheels)*(1-rear)
        # Lens diffusion from highlight excess and a local toe/shoulder response.
        surround=union(box(0,113,347,370,22),gear,box(601,160,724,395,17),box(351,113,571,316,24))
        glazing=box(154,223,252,257,15)*(1-feeds)
        optical_log=[]
        # Screen-left rim in both camera coordinates and the wide shot. Weight the dark fabric by 
        # source-latent similarity, estimate direction and brightness at each intervention.
        shoulder=union(box(379,250,403,279,10),box(387,248,407,259,8),box(227,150,269,191,16),box(213,264,251,306,14))
        rimzone=union(box(379,243,398,279,10),box(225,151,254,191,18),box(211,262,236,306,14))
        secondary=union(box(395,226,410,253,10),box(366,278,406,294,13),box(192,184,249,213,16),box(190,297,248,327,14))
        jacket=shoulder*(0.26+0.74*torch.sigmoid(8*(csim-0.26)))
        sleeves=union(quad([(393,254),(403,258),(393,279),(381,276)]),
                      quad([(263,151),(274,158),(246,188),(237,185)]),
                      quad([(239,270),(251,276),(237,302),(226,297)]))
        recovery=0.07+0.93*sleeves
        fill_area=union(jacket*recovery,0.18*secondary)*(1-letter)*(1-onreds)*(1-onhands)*(1-history)
        # Infer indicator spectrum relative to the recessed bezel on current predictions.
        meters=union(box(357,346,418,357,4),box(441,346,497,357,4),box(524,346,586,358,4),box(607,346,668,358,4),
                     box(357,371,418,380,4),box(441,371,497,380,4),box(524,371,586,380,4),box(607,371,668,380,4))
        greenbars=union(box(361,348,387,355),box(527,348,555,356),box(363,372,385,379),box(527,373,548,380))
        bezel=union(box(399,371,416,378),box(469,348,494,356),box(640,348,662,356),box(629,373,664,381))
        equipment=box(354,341,669,412,18)
        # Treat top faces and nearby channels separately using hue and slope.
        bank=union(box(231,401,412,438,13),box(431,404,600,440,13),box(163,404,229,425,6))
        brushed=gear*(1-union(palm,cloth,cuff,box(0,402,162,452,21),letter))
        controls=union(box(76,386,233,409,10),box(251,386,402,411,9),box(428,386,582,411,10),bank)
        target_plane=gear*(1-union(palm,cloth,cuff,letter,box(0,413,98,449,14)))
        cast_log=[]
        finish_log=[]
        meter_log=[]
        studio_log=[]
        tone_log=[]
        light_log=[]
        emission=[]
        projections=[]

        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            phase=0.42 if n<4 else 1.0 if n<20 else 0.72
            release=0.83 if 6<=n<=20 else 0.47 if 21<=n<26 else 0.0
            condition=src_lat*(1-phase*reduce)*(1-release*wardrobe)
            if 6<=n<23:condition=condition*(1-0.88*drape)
            if 4<=n<=22:
                condition=condition*(1-(0.51 if n<9 else 0.81)*coach)
            edit=condition.to(DT)
            p=forward(p_weak if 6<=n<22 else pos)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if n in (3,5):
                q=forward(prior)
                material=1.65*front*(q.float()-p.float())
                p=(p.float()+2.65*front*(q.float()-p.float())+(1-front)*carry).to(DT)
            elif 6<=n<22 and n%2==0:
                q=forward(glossy if n in (8,12,16,20) else flat_weak)
                diff=p.float()-q.float()
                diff=diff-0.36*torch.nn.functional.avg_pool2d(diff,7,1,3,count_include_pad=False)
                if n in (8,12,16,20):
                    style=prev_style-2.65*coach*diff
                    p=(p.float()+style+material).to(DT)
                else:
                    prev_style=(2.7 if n<16 else 1.65)*union(photo,wardrobe*0.86,drape*1.15)*diff
                    p=(p.float()+(2.7 if n<16 else 1.65)*union(photo,wardrobe*0.86,drape*1.15)*diff+material).to(DT)
            elif 6<=n<22:
                edit=(condition*(1-0.19*metal)).to(DT)
                q=forward(s_weak if n in (11,15) else m_weak)
                gain=(2.0 if n<15 else 1.55)*torch.maximum(front,arm*1.36)
                diff=q.float()-p.float()
                diff=diff-0.24*torch.nn.functional.avg_pool2d(diff,7,1,3,count_include_pad=False)
                if n in (11,15):
                    # Reuse previous console response outside arm, only in this trajectory.
                    material=arm*gain*diff+(1-arm)*material
                else:
                    material=gain*diff
                p=(p.float()+material).to(DT)
            elif neg is not None:
                q=forward(neg)
                if n<6:
                    carry=(j['cfg_scale']-1)*(p.float()-q.float())
                p=q+j['cfg_scale']*(p-q)
            z=scheduler.step(p,t0,z)
            if n+1 in (4,8,12,16,20,23,26,27):
                s=float(scheduler.sigmas[n+1])
                clean=z.float()-s*p.float()
                strength=torch.maximum(letter*(0.35 if n<20 else 0.78),torch.maximum(screen*(0.26 if n<20 else 0.10),street*(0.28 if n<20 else 0.12)))
                delta=src_lat-clean
                band=delta-0.90*torch.nn.functional.avg_pool2d(delta,7,1,3,count_include_pad=False)
                corr=letter[None,None]*(0.29 if n<19 else 0.63)*band
                corr+=street[None,None]*(1-0.96*coach)*(0.68 if n<13 else 0.20)*(0.42*delta+0.58*band)
                corr+=box(470,197,574,250,14)[None,None]*(0.27 if n<11 else 0.0)*band
                corr+=screen[None,None]*(1-wardrobe)*(0.31 if n<16 else 0.035)*delta
                if n>=19:
                    tiny=union(box(426,175,446,192,5),box(484,174,508,193,5))
                    leads=box(684,181,720,289,12)
                    corr=corr*(1-tiny)+0.92*tiny*delta+leads*0.40*(0.7*band+0.3*delta)
                if 11<=n<=26:
                    # Low frequency difference inferred in latent space on the current trajectory only.
                    smooth=torch.nn.functional.avg_pool2d(-delta,11,1,5,count_include_pad=False)
                    transfer=0.72*white*(avg(-delta,desk)-smooth)
                    transfer+=0.68*wool*(avg(-delta,navy)-smooth)
                    transfer+=0.82*lwin*(avg(-delta,window)-avg(-delta,navy))
                    corr+=live*(1-letter)*(1-cup)*0.46*transfer.clamp(-0.42,0.42)
                if 11<=n<=25:
                    corr+=0.27*cuff*(0.88*band+0.12*delta)
                if n>=11:
                    corr+=(0.22*glassline+0.11*backs)*(0.85*band+0.15*delta)
                corr+=floor*(0.42*delta+0.58*band)*(0.66 if n<20 else 0.44)
                corr+=sill*(0.11 if n<20 else 0.36)*band
                corr+=header*0.23*delta
                if 11<=n<=26:
                    sign=box(414,62,532,96,6)
                    corr+=sign*(0.24 if n<20 else 0.38)*(0.58*delta+0.42*band)
                if n>=19:
                    numbers=box(103,450,652,464,7)
                    # Direction of the panel's shared lighting shift in the current latent field.
                    base=torch.nn.functional.avg_pool2d(delta,(9,25),1,(4,12),count_include_pad=False)
                    axis=torch.nn.functional.normalize(base,dim=1,eps=0.02)
                    keep=(delta*axis).sum(1,keepdim=True)*axis
                    adjust=0.94*(delta-0.88*keep)
                    corr=corr*(1-numbers)+numbers*adjust
                if n>=15:
                    # Estimate a neutral exposure direction from this run. Protect low screen blacks.
                    dark=avg(clean,void)
                    span=avg(clean,whites)-dark
                    level=((clean-dark)*span).sum(1,keepdim=True)/span.square().sum(1,keepdim=True).clamp_min(1e-4)
                    pool=torch.nn.functional.avg_pool2d
                    lit=feeds*(0.24+0.86*pool(level,3,1,1,count_include_pad=False).clamp(0,1))
                    spill=pool(lit,11,1,5,count_include_pad=False)*(1-feeds)
                    preserve=1-union(0.47*onhands,0.35*onreds,0.45*keytext,0.20*letter)
                    hue=(clean-dark)-level*span
                    local=pool(hue,3,1,1,count_include_pad=False)
                    illumination=(lit*preserve*(1-0.15*history)+0.55*spill*(1-letter))*span
                    illumination+=feeds*(0.26*local+0.11*(clean-pool(clean,3,1,1,count_include_pad=False)))
                    # Weighted spatial means of clean latent residuals, cast toward lower foreground.
                    beam=lit*level.clamp(0,1.1)
                    energy=beam*(0.87*span+0.35*hue)
                    def bounce(field,k,offset):
                        down=torch.nn.functional.pad(field,(0,0,offset,0))[:,:,:120,:]
                        return pool(down,k,1,k//2,count_include_pad=False)
                    indirect=1.55*bounce(energy,13,2)+2.30*bounce(energy,31,9)+1.65*bounce(energy,39,18)
                    gain=(0.82-0.48*level.clamp(0,1))*(1+0.2*drape)
                    radiant=receive*gain*indirect
                    illumination+=radiant
                    light_log.append([n+1,float(avg(radiant.norm(dim=1,keepdim=True),gear)),float(radiant.norm(dim=1).amax())])
                    weight=0.089 if n<25 else 0.064
                    corr+=weight*illumination
                    # Differential density for saturated hues and midtone edges in this trajectory.
                    def axis(q,x):
                        return torch.nn.functional.normalize(q-((q*x).sum(1,keepdim=True))*x,dim=1,eps=1e-4)
                    neutral=torch.nn.functional.normalize(span,dim=1)
                    warm=axis(avg(hue,red_keys),neutral)
                    cool=axis(axis(avg(hue,blue_wall),neutral),warm)
                    def component(direction):
                        v=(hue*direction).sum(1,keepdim=True)
                        chroma=pool(v,3,1,1,count_include_pad=False)
                        return chroma*direction*torch.sigmoid(4*(chroma.abs()-0.42))
                    intensity=pool(level,3,1,1,count_include_pad=False)
                    exposure=pool(level,13,1,6,count_include_pad=False)
                    mid=intensity.clamp(0,1)
                    micro=(intensity-exposure).clamp(-0.24,0.24)
                    mod=0.067*micro+0.021*mid*(1-mid)
                    chromatic=0.083*component(warm)+0.067*component(cool)
                    tone=tone_area*(mod*span-chromatic)
                    # Local occlusion inferred from the height of the latent contrast edge and its source-facing neighbour.
                    above=pool(level,(3,3),1,1,count_include_pad=False).roll((2,1),dims=(-2,-1))
                    lower=level.roll((-1,-1),dims=(-2,-1))
                    edge=level-pool(level,3,1,1,count_include_pad=False)
                    contact=(above-level-0.02).clamp(0,0.34)*torch.sigmoid(12*(lower-level+0.08))
                    relief=(0.078*edge.clamp(-0.26,0.26)-0.094*contact)
                    tone+=shadow_surface*relief*span
                    corr+=tone
                    green=axis(avg(hue,greenbars)-avg(hue,bezel),neutral)
                    base=avg(clean,bezel)
                    pigment=((clean-base)*green).sum(1,keepdim=True)
                    source=(pigment-avg(pigment,bezel))/avg(pigment,greenbars).clamp_min(0.28)
                    power=(source.clamp(0,1.75)*0.73+0.5*(level-avg(level,bezel)).clamp(0,0.6))*meters
                    direct=power*(0.132*span+0.36*green)
                    aura=pool(power,5,1,2,count_include_pad=False)
                    reflected=1.3*bounce(power,7,4)+bounce(power,13,9)
                    cast=equipment*(1-0.92*letter)*(aura+0.71*reflected)*(0.074*span+0.19*green)
                    corr+=direct+cast
                    # Grazing reflection at a convex edge and a subdued dark sidewall.
                    above1=level.roll(1,-2)
                    side=level.roll(1,-1)
                    below1=level.roll(-1,-2)
                    width=pool(level,(1,3),1,(0,1),count_include_pad=False)
                    chroma_hue=(hue*warm).sum(1,keepdim=True).abs()
                    adjacent=(pool(chroma_hue,3,1,1,count_include_pad=False)-0.26).clamp(0,0.80)
                    crest=(0.63*(level-above1)+0.22*(level-side)+0.32*(level-below1)).clamp(0,0.32)
                    sharp=crest*torch.sigmoid(13*(width-0.24))*(0.44+adjacent)
                    veil=0.21*sharp*(span-0.28*hue)
                    under=0.14*(width-level).clamp(0,0.22)*span
                    lacquer=bank*(veil-under)
                    ambient=bounce(energy,25,26)+bounce(power*(span+0.9*green),9,6)
                    reflection=brushed*ambient*(0.09+0.29*sharp)
                    corr+=0.26*lacquer+0.41*reflection
                    # Estimate the blocked fraction of a broad overhead source on three neighbouring rays.
                    tint_dist=(hue-pool(hue,5,1,2,count_include_pad=False)).square().mean(1,keepdim=True).sqrt()
                    bumps=torch.maximum((level-exposure).abs(),0.38*tint_dist)
                    relief_prob=torch.sigmoid(19*(bumps-0.176))
                    block=torch.maximum(controls*relief_prob,palm*0.92)
                    rays=[]
                    for dx in (-1,0,1):
                        ray=torch.zeros_like(block)
                        for length,atten in [(1,0.85),(2,0.69),(3,0.36)]:
                            offset=round((0.38+0.34*dx)*length)
                            ray=torch.maximum(ray,atten*block.roll((length,offset),dims=(-2,-1)))
                        rays.append(ray)
                    obscured=torch.stack(rays).mean(0)
                    shade=target_plane*(1-0.91*relief_prob)*obscured*torch.sigmoid(13*(level-0.07))
                    corr-=shade*(0.068*span+0.027*hue)
                    cast_log.append([n+1,float(avg(block,controls)),float(avg(shade,target_plane)),float(shade.amax())])
                    finish_log.append([n+1,float(avg(sharp,bank)),float(lacquer.abs().amax()),float(reflection.abs().amax())])
                    meter_log.append([n+1,float(avg(pigment,greenbars)),float(avg(power,meters)),float(direct.abs().amax()),float(cast.abs().amax())])
                    key=avg(hue,box(416,65,526,93,8))-0.45*avg(hue,navy)
                    tungsten=axis(key,neutral)
                    reverse=(pool(level,3,1,1,count_include_pad=False).roll(1,-1)-level).clamp(-0.19,0.29)
                    response=(0.35+0.85*rimzone)*(0.72+0.9*mid+1.65*reverse)
                    exposure_bias=(1.0-0.25*feeds)*response*fill_area
                    light_term=exposure_bias*(0.235*tungsten+0.032*span-0.038*component(cool))
                    corr+=light_term
                    studio_log.append([n+1,float(avg(exposure_bias,shoulder)),float((tungsten*warm).sum()),float(light_term.abs().amax())])
                    exposure3=pool(level,3,1,1,count_include_pad=False)
                    excess=(0.63*level+0.37*exposure3-0.50).clamp(0,0.74)
                    keylight=0.87*span+0.28*local
                    scatter=excess*keylight
                    diffuse=0.55*pool(scatter,5,1,2,count_include_pad=False)+0.45*pool(scatter,13,1,6,count_include_pad=False)
                    bloom=diffuse-0.54*scatter
                    # Local normalization conditioned on the distribution of luminance along 16 channels.
                    mu=pool(level,7,1,3,count_include_pad=False)
                    rms=(pool(level.square(),7,1,3,count_include_pad=False)-mu.square()).clamp_min(0.004).sqrt()
                    detail=((level-mu)/(0.34+rms)).clamp(-0.58,0.58)
                    lift=0.012+0.055*mid.square()-0.13*(mid-0.76).clamp_min(0)
                    falloff=0.11*glazing*mid
                    lv=0.038*detail+feeds*lift-falloff-0.025*(1-feeds)*mid*(1-mid)
                    tint=(0.036+0.042*mid)*(component(cool)+0.29*component(warm))
                    shield=surround*(1-0.78*letter)*(1-0.7*photo)*(1-0.78*onhands)*(1-0.6*palm)*(1-0.68*onreds)
                    optical=shield*(span*lv+0.074*bloom-tint)
                    print_zone=union(box(208,122,279,151,9),box(158,250,227,277,8))
                    paper_zone=union(box(221,197,313,219,13),box(265,302,325,329,14),box(91,282,153,310,11))
                    daylight=union(box(100,239,157,284,13),box(43,242,59,267,9))
                    edges=feeds-pool(feeds[None,None],5,1,2,count_include_pad=False)
                    exclude=union(print_zone,daylight,0.75*paper_zone,onhands,0.64*onreds)
                    protect=(1-exclude)*(1-0.34*history)*(1-0.95*edges.clamp(0,1))
                    corr+=optical*protect
                    corr+=0.095*print_zone*band
                    optical_log.append([n+1,float(excess.mean()),float(avg(lv,feeds)),float(avg(lv,glazing)),float(optical.abs().amax())])
                    tone_log.append([n+1,float(chromatic.abs().amax()),float(avg(tone.norm(dim=1,keepdim=True),gear)),float(tone.abs().amax())])
                    emission.append([n+1,float(span.norm()),float(avg(level,feeds).item()),float((weight*illumination).abs().amax())])
                z=(z.float()+(1-s)*corr).to(DT)
                projections.append((n+1,s))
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
    return dict(cast_log=cast_log,finish_log=finish_log,meter_log=meter_log,studio_log=studio_log,optical_log=optical_log,tone_log=tone_log,light_log=light_log,emission=emission,activation=stats,spans=spans,text_encodes=6,text_extra=4,extra_text_seconds=extra_sec,conditioning=[(1,28,len(pos[0])),(4,4,len(prior[0])),(6,6,len(prior[0])),*[(i,i,len(surface[0] if i in (12,16) else prior[0])) for i in range(8,23,2)],*[(i,i,len(glossy[0] if i in (9,13,17,21) else flat[0])) for i in range(7,22,2)],(1,3,len(neg[0])),(5,5,len(neg[0])),(23,28,len(neg[0]))],projections=projections,inputSize=list(im.size),resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
