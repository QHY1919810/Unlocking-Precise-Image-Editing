def orbit_condition(data, refined=True):
    """Transform this call's original-image VAE features. No RGB access."""
    import numpy as np
    h,w=data.shape[-2:]
    assert h==120 and w==160 and data.size==16*h*w
    src=data.reshape(16,h,w)
    y,x=np.indices((h,w),dtype=np.float32)
    unit=724/w
    x=(x+0.5)*unit
    y=(y+0.5)*unit
    def gate(d,blur=5.):
        return np.clip(0.5+d/blur,0.,1.)
    def disk(cx,cy,r):
        return r-np.hypot(x-cx,y-cy)
    def segment(a,b):
        u,v=b[0]-a[0],b[1]-a[1]
        t=np.clip(((x-a[0])*u+(y-a[1])*v)/max(1.,u*u+v*v),0,1)
        return np.hypot(x-a[0]-u*t,y-a[1]-v*t)
    def feature_at(sx,sy):
        ix=np.clip(np.floor(sx/unit).astype(int),0,w-1)
        iy=np.clip(np.floor(sy/unit).astype(int),0,h-1)
        return src[:,iy,ix]
    def band(cx,cy):
        u,v=x-cx,y-cy
        a,b=.94*u-.34*v,.34*u+.94*v
        return 53-np.hypot(a,2.17*b)
    # old and projected centre, model radius, enlargement, post foot, new foot, hub height
    bodies=[
        ((636,240),(631,192),34,1.00,(622,362),(617,304),311),
        ((151,161),(133,242),33,1.13,(160,270),(142,367),307),
        ((490,290),(521,199),17,.89,(485,368),(515,267),294),
        ((451,195),(274,189),17,.99,(449,255),(276,248),252),
        ((417,202),(391,243),11,1.06,(416,229),(390,271),242),
        ((266,242),(426,258),26,1.00,(268,307),(425,325),275),
        ((296,267),(391,284),10,1.02,(298,326),(391,344),0)]
    occ=np.maximum(band(636,240),np.maximum(disk(309,300,29),disk(268,315,23)))
    for i,(old,new,r,scale,foot,target,hub) in enumerate(bodies):
        root=(362,hub) if hub else (268,307)
        occ=np.maximum.reduce([occ,disk(*old,r+1),6-segment(old,foot),6-segment(root,foot)])
    core=np.maximum(disk(362,167,43),15-segment((362,204),(362,322)))
    core=np.maximum(core,40-np.hypot(x-362,(y-275)*1.85))
    # Expand the exclusion on latent features only; the window sill spans horizontally.
    occ=np.maximum(occ,10-segment((399,318),(622,362)))
    occ=np.maximum(occ,10-segment((160,270),(313,300)))
    occ=np.maximum(occ,disk(151,161,39))
    occ=np.minimum(occ,-core)
    # Propagate surrounding feature context into vacated sites. No decoder or saved state.
    mask=gate(occ+2)
    base=src.copy()
    known=1-mask
    for _ in range(14):
        weight=np.zeros_like(known)
        acc=np.zeros_like(base)
        for shift,ax in ((-1,0),(1,0),(-1,1),(1,1)):
            k=np.roll(known,shift,axis=ax)
            weight+=k
            acc+=np.roll(base,shift,axis=ax+1)*k[None]
        fill=np.clip(weight,0,1)*(1-known)
        base+=fill[None]*(acc/np.maximum(weight,1e-6)[None]-base)
        known+=fill
    def mix(value,alpha):
        base[:]+=alpha[None]*(value-base)
    jwin=gate(disk(151,161,39),8)*gate(y-107,5)*gate(196-y,6)
    mix(feature_at(x+23*unit,y),jwin)
    # Use the original ledge from the same height to carry across the vacated Venus site.
    ledge=gate(disk(451,195,24),7)*gate(217-y,5)
    mix(feature_at(x+23*unit,y),ledge)
    # Protect the readable portion above the old outer arm and the lower section of the dial.
    rim=gate(x-564,6)*gate(608-x,6)*gate(y-336,5)*gate(354-y,3)
    mix(src,rim)
    # Corresponding paired solar ornaments on the original dial, encoded only.
    emblem=gate(24-np.hypot(x-505,1.55*(y-347)),7)
    mix(feature_at(x-63*unit,y),emblem)
    # Preserve the exposed gold stroke to the right of the former Venus post.
    one=gate(x-455,3)*gate(476-x,4)*gate(y-217,4)*gate(239-y,4)
    mix(src,one)
    # The X ends at the upper edge of the old Jupiter arm.
    cross=gate(x-169,4)*gate(197-x,4)*gate(y-251,4)*gate(np.minimum(269.,263.+.73*np.maximum(0.,x-175.))-y,3)
    mix(src,cross)
    # Keep the exposed shoulders of the mark. Carry the dial band across
    # the vacated shaft with tangential context instead of a vertical fill.
    shoulder=gate(x-396,4)*gate(412-x,3)*gate(y-214,3)*gate(225-y,3)
    mix(src,shoulder)
    dial=gate(x-400,6)*gate(426-x,5)*gate(y-224,3)*gate(235-y,3)
    sx=np.where(x<414,x+6*unit,x+3*unit)
    mix(feature_at(sx,y+0.10*(sx-x)),dial)
    def rod(a,b,c,d,r):
        u,v=d[0]-c[0],d[1]-c[1]
        q=np.hypot(u,v)
        along=((x-c[0])*u+(y-c[1])*v)/(q*q)
        across=(-(x-c[0])*v+(y-c[1])*u)/q
        U,V=b[0]-a[0],b[1]-a[1]
        Q=np.hypot(U,V)
        sx=a[0]+along*U-across*V/Q
        sy=a[1]+along*V+across*U/Q
        # Subcell linear resampling of the long brass shafts in the condition.
        if q>190 or d==(425,325) or (d==(515,267) and c==(439,280)):
            ix=np.clip(sx/unit-.5,0,w-1)
            iy=np.clip(sy/unit-.5,0,h-1)
            x0,y0=ix.astype(int),iy.astype(int)
            x1,y1=np.minimum(x0+1,w-1),np.minimum(y0+1,h-1)
            fx,fy=(ix-x0).astype(np.float32),(iy-y0).astype(np.float32)
            top=src[:,y0,x0]*(1-fx)+src[:,y0,x1]*fx
            bot=src[:,y1,x0]*(1-fx)+src[:,y1,x1]*fx
            value=top*(1-fy)+bot*fy
        else:
            value=feature_at(sx,sy)
        mix(value,gate(r-segment(c,d),4.5))
    def relocate(a,b,r,s=1.,ell=1.,rings=False):
        dx,dy=x-b[0],y-b[1]
        alpha=r*s-np.hypot(dx,dy*ell)
        if rings and not refined:
            alpha=np.maximum(alpha,band(*b))
        if rings and refined:
            # Centre the aperture on the translated ring rather than the sphere.
            # Allow space for the outer arc, but avoid dragging the old book
            # into the regions just above and below the globe.
            alpha=np.maximum(30.-np.hypot(dx-1.,dy+1.),band(b[0]+1.5,b[1]+2.25)+6.)
        mix(feature_at(a[0]+dx/s,a[1]+dy/s),gate(alpha,5.))
    for i in [0,1,2,3,4,5]:
        old,new,r,s,foot,target,hub=bodies[i]
        rod((362,hub),foot,(362,hub),target,4.8)
    # In the exposed span behind Earth, use a source shaft closer in direction.
    rod((380,253),(449,255),(439,280),(515,267),6.4)
    mix(src,gate(core))
    relocate((309,300),(398,304),30,1.02,1.65)
    relocate((268,315),(425,330),23,1.02,1.6)
    rod((376,239),(412,230),(391,344),(425,325),7.4)
    for i in [0,2,3,4,1,5,6]:
        old,new,r,s,foot,target,hub=bodies[i]
        rod(foot,old,target,new,4.4 if i!=6 else 3.4)
        relocate(foot,target,6.8,s)
        relocate(old,new,r+1,s,rings=i==0)
    assert np.isfinite(base).all()
    return base.reshape(data.shape)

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
    def encode(text,proc,caption):
        ins=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(im,128)],padding=True,return_tensors='pt').to('cuda:0')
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
        tick0=time.monotonic()
        raw=edit.detach().float().cpu().contiguous().numpy()
        initial=torch.from_numpy(orbit_condition(raw,False)).to(device=edit.device,dtype=edit.dtype)
        moved=orbit_condition(raw)
        edit=torch.from_numpy(moved).to(device=edit.device,dtype=edit.dtype)
        actual=edit.detach().float().cpu().contiguous().numpy()
        orbit_record=dict(space='image_condition_after_native_encode',shape=list(raw.shape),before=sha(raw.tobytes()),after=sha(actual.tobytes()),seconds=time.monotonic()-tick0,hash_dtype='float32',resample='bicubic 1280x960')
        clear()
        refined_edit=edit
        orbit_record.update(initial=sha(initial.detach().float().cpu().contiguous().numpy().tobytes()),selection=[])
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
        early_caption="真实光学相机拍摄的精密机械天体仪，静物摄影，保留相同视角及取景，真实室内曝光，柔和侧光和暖色发光太阳小灯。清晰对焦，精密黄铜杆与齿轮有车削纹路、金属反射、自然的厚度和接触阴影，深蓝色珐琅圆盘带有细密刻度，深色木底座嵌有ASTRA蓝金名牌，放在深蓝色织物桌垫上。黄铜臂上仅有六颗不同的手绘木质行星模型，左前一颗有红斑的条纹木星，左后一颗浅黄金星，右前一颗蓝绿地球带一枚灰色小月球，紧邻太阳轴的微小水星，右后红火星，最右一颗带斜环的土星。各自以笔直的黄铜杆稳固安装，每个球只出现一次。暗红绒帘、星空格窗、书籍上截断的金字、望远镜和木摇把保持原样，无人。"
        shift=9
        def encode_measured(caption):
            torch.cuda.synchronize()
            start=time.monotonic()
            ztxt=encode(text,proc,caption)
            torch.cuda.synchronize()
            return ztxt,dict(hash=sha(caption.encode('utf8')),tokens=ztxt.shape[1],wall=time.monotonic()-start)
        early,early_info=encode_measured(early_caption)
        pos,late_info=encode_measured('将画面整体转换成一张实物照片。夜间在原地拍摄这台古董机械天体仪，背景保持两侧暗红天鹅绒窗帘、正后方木格窗外的深蓝星空，底座下仍是深蓝色织物桌垫。左上方柔和的室内侧光扫过手工上漆的木球，中央发光的橙黄色太阳灯映在拉丝黄铜上。左前方最大的木球保留奶油红棕色波浪条纹和椭圆红斑。笔直的实心金属杆和咬合的齿轮投下清楚的影子。深蓝色珐琅有微弱反光，织物可见纤维，旧书有皮革纹理。相机曝光均衡，暗部细节丰富。保持机位、构图、物体的数量和相对位置、所有文字与刻度不变，书背的空白处留空。')
        cloth,cloth_info=encode_measured('拍摄原机位的夜间室内静物照片，保留整台古董机械天体仪、星空木格窗、两侧书籍和深蓝桌布，一切位置及文字保持不变。窗的左右两边垂着厚实柔软的暗酒红天鹅绒窗帘，纵向深褶自然垂落，有圆润的转折和细密的绒毛质感。斜侧光在绒面形成柔和而有层次的明暗过渡。左上方仍是斜向右上的黄铜望远镜，抛光镜筒的环箍映出纤细的暖色高光，三脚架立在旧书上。空气清透，暗部细节清楚。')
        flat,flat_info=encode_measured(j['prompt'])
        neg,neg_info=encode_measured(j['negative_prompt']) if j['cfg_scale']!=1 else (None,None)
        # Spatial text guidance weights on the one current flow field.
        yy,xx=np.indices((120,160),dtype=np.float32)
        xx=(xx+.5)*8
        yy=(yy+.5)*8
        radius=np.hypot(xx-640,yy-349)
        frame=np.maximum(325-yy,np.minimum(563-yy,np.abs(xx-640)-418))
        arch=np.minimum(360-yy,34-np.abs(radius-266))
        mask=np.clip(.5+np.maximum(frame,arch)/56,0.,1.).astype(np.float32)
        front=np.clip((yy-570.)/190.,0.,1.)*np.clip((245.-np.abs(xx-650.))/120.,0.,1.)
        boost=np.maximum(mask,.34*front).astype(np.float32)
        focus=(.54*np.clip((yy-502.)/160.,0.,1.)*np.clip((575.-np.abs(xx-668.))/142.,0.,1.)*np.clip((950.-yy)/55.,0.,1.)).astype(np.float32)
        lamp=np.clip((1.34-np.hypot((xx-643.)/131.,(yy-758.)/73.))/.78,0.,1.)
        footprint=np.clip((1.08-np.hypot((xx-640.)/456.,(yy-614.)/300.))/.11,0.,1.)
        handle=np.clip((1.1-np.hypot((xx-1092.)/125.,(yy-732.)/51.))/.44,0.,1.)
        focus=(focus*(1.-.71*lamp)*np.maximum(footprint,handle)).astype(np.float32)
        dx,dy=xx-374.,yy-482.
        star=(1.32*np.clip((23.-np.hypot(.68*dx-.74*dy,1.48*(.74*dx+.68*dy)))/8.,0.,1.)).astype(np.float32)
        star*=np.clip((.53*dx+.85*dy+12.)/7.,0.,1.)
        sides=np.clip((np.abs(xx-640.)-389.-.095*yy)/54.,0.,1.)
        velvet=(.96*sides*np.clip((317.-yy)/63.,0.,1.)).astype(np.float32)
        dialguard=np.clip((1.12-np.hypot((xx-640.)/457.,(yy-605.)/246.))/.18,0.,1.)
        spines=np.clip((np.abs(xx-640.)-465.)/54.,0.,1.)*np.clip((yy-367.)/41.,0.,1.)*np.clip((599.-yy)/51.,0.,1.)
        def oval(cx,cy,rx,ry):
            return np.clip((1.13-np.hypot((xx-cx)/rx,(yy-cy)/ry))/.39,0.,1.)
        solid=np.maximum.reduce([oval(698.,501.,143.,126.),oval(624.,673.,251.,47.),oval(236.,427.,79.,74.),oval(489.,335.,33.,31.),oval(922.,349.,34.,33.),handle])
        contrast_mask=np.maximum(1.-np.maximum(dialguard,spines),solid).astype(np.float32)
        spine=(.86*np.clip((113.-xx)/26.,0.,1.)*np.clip((20.-np.abs(yy-428.))/10.,0.,1.)).astype(np.float32)
        shine=np.zeros_like(xx)
        check_cube=np.zeros_like(xx)
        for cx,cy,rx,ry in [(252,381,29,17),(302,381,24,14),(362,381,40,23),(426,381,29,17),(470,381,17,10),(362,274,44,24),(362,316,43,24)]:
            u=(xx*(724./1280.)-cx)/rx
            v=(yy*(543./960.)-cy)/ry
            r2=u*u+v*v
            zone=np.clip((1.18-np.sqrt(r2))/.27,0.,1.)*np.clip(r2/.35,0.,1.)
            facing=(.8*u+.6*v)**2/(r2+.025)
            check_cube+=zone*(1.45*facing**3-.46)
            shine+=zone*(1.45*(facing*facing*facing)-.46)
        shine=np.clip(shine,-.5,1.).astype(np.float32)
        check_cube=np.clip(check_cube,-.5,1.).astype(np.float32)
        outside=np.clip((np.hypot((xx-640.)/459.,(yy-605.)/319.)-1.015)/.085,0.,1.)
        lower=np.clip((yy-592.)/53.,0.,1.)*np.clip((xx-38.+.31*(yy-590.))/32.,0.,1.)*np.clip((1204.-xx+.33*(yy-590.))/35.,0.,1.)
        pad=(outside*lower*np.clip((np.hypot((xx-1112.)/103.,(yy-730.)/46.)-1.)/.28,0.,1.)).astype(np.float32)
        carrier=oval(704.,542.,56.,36.)*np.clip((746.-xx)/7.,0.,1.)*np.clip((yy-512.)/10.,0.,1.)
        carrier*=np.clip((np.abs(xx-692.)-3.)/6.,0.,1.)*np.clip((np.hypot(xx-692.,yy-510.)-20.)/7.,0.,1.)
        carrier=(carrier*np.clip((yy-504.+.39*(xx-704.))/10.,0.,1.)*np.clip((576.-yy)/7.,0.,1.)).astype(np.float32)
        varnish=np.zeros_like(xx)
        for cx,cy,pr,depth in [(240.,428.,65.,-105.),(1117.,340.,46.,30.),(751.,459.,45.,-45.)]:
            ax,ay=641.-cx,299.-cy
            az=depth+(ax*ax+ay*ay+depth*depth)**.5
            norm=(ax*ax+ay*ay+az*az)**.5
            u,v=(xx-cx)/pr,(yy-cy)/pr
            rr=u*u+v*v
            w=np.sqrt(np.maximum(0.,1.-rr))
            aerr=(u-ax/norm)*(u-ax/norm)+(v-ay/norm)*(v-ay/norm)+(w-az/norm)*(w-az/norm)
            lobe=1./(1.+(34. if cx==240. else 18.)*aerr)
            varnish+=np.clip((.99-rr)/.19,0.,1.)*lobe*lobe
        varnish=varnish.astype(np.float32)
        studs=np.zeros_like(xx)
        for cx in [518.,763.]:
            side=1. if cx<640. else -1.
            u,v=(xx-cx)/16.,(yy-875.)/13.
            fall=np.clip((1.12-u*u-v*v)/.56,0.,1.)
            bias=(u-side*.16)*(u-side*.16)+1.42*(v+.47)*(v+.47)
            studs+=fall*(1.20/(1.+3.*bias)-.26)
        studs=studs.astype(np.float32)
        rails=np.zeros_like(xx)
        for ax,ay,bx,by,gain in [(291.,633.,560.,560.,.64),(786.,536.,992.,533.,1.),(501.,427.,602.,431.,.47),(795.,467.,904.,467.,.78)]:
            t=(xx-ax)/(bx-ax)
            offset=yy-ay-t*(by-ay)
            support=np.clip((10.-np.abs(offset))/7.,0.,1.)*np.clip(np.minimum(t,1.-t)*10.,0.,1.)
            dist=1./(1.+((xx-640.)/245.)**2)
            rails=np.maximum(rails,gain*support*dist)
        rails=rails.astype(np.float32)
        pivot=np.zeros_like(xx)
        for cx,cy,rx,ry,g in [(44.,227.,14.,14.,1.),(380.,345.,20.,19.,.83)]:
            u=(xx-cx)/rx
            v=(yy-cy)/ry
            belt=((u-.32)+.47*(v+.33))
            lightface=1./(1.+5.*belt*belt+1.18*(v+.33)*(v+.33))
            pivot+=g*np.clip((1.12-u*u-v*v)/.50,0.,1.)*(lightface-.33)
        for cx,side,y0 in [(383.,1.,366.),(897.,-1.,378.)]:
            u=((xx-cx)*side-.065*(yy-390.))/9.
            tip=np.clip(np.minimum(yy-y0,418.-yy)/10.,0.,1.)
            pivot+=tip*np.clip((1.3-np.abs(u))/.61,0.,1.)*(1./(1.+3.5*(u-.30)*(u-.30))-.32)
        pivot=pivot.astype(np.float32)
        perimeter=np.zeros_like(xx)
        for c,h,w,a in [(586.,254.,450.,.39),(643.,263.,438.,1.)]:
            arc=c+h*np.sqrt(np.clip(1.-((xx-640.)/w)**2,0.,1.))
            band=np.clip((11.5-np.abs(yy-arc))/7.,0.,1.)
            caustic=.98/(1.+((xx-391.)/56.)**2)+(.40 if a<1. else .76)/(1.+((xx-826.)/61.)**2)-.09
            cover=np.clip((391.-np.abs(xx-640.))/35.,0.,1.)*np.clip((np.abs(xx-644.)-135.)/26.,0.,1.)
            perimeter+=a*band*caustic*cover
        perimeter=perimeter.astype(np.float32)
        along=np.clip((xx-711.)/9.,0.,1.)*np.clip((736.-xx)/8.,0.,1.)
        across=np.clip((10.5-np.abs(yy-538.+.58*(xx-707.)))/6.,0.,1.)
        spoke=(along*across*np.clip((yy-516.)/7.,0.,1.)*np.clip((536.-yy)/6.,0.,1.)).astype(np.float32)
        au=(xx-642.)/275.
        av=(346.-yy)/263.
        ar=(np.hypot(au,av)-1.)*268.
        atheta=np.arctan2(au,av)*57.29578
        arcshine=(1.12/(1.+((atheta+50.)/8.)**2)+.86/(1.+((atheta-35.)/7.5)**2)-.038)
        arch=(np.clip((13.-np.abs(ar+2.))/8.,0.,1.)*arcshine*np.clip((79.-np.abs(atheta))/9.,0.,1.)*np.clip((np.abs(atheta)-8.)/7.,0.,1.)).astype(np.float32)
        depthgrain=np.clip((yy-310.)/114.,0.,1.)
        depthgrain=(depthgrain*depthgrain*(3.-2.*depthgrain)).astype(np.float32)
        dg_t=torch.from_numpy(depthgrain).to(device=z.device,dtype=z.dtype)[None,None]
        layout=torch.from_numpy(mask).to(device=z.device,dtype=z.dtype)[None,None]
        filled=torch.from_numpy(boost).to(device=z.device,dtype=z.dtype)[None,None]
        schedule=dict(scope='spatial',boost_sha=sha(boost.tobytes()),front_steps=[],mask_sha=sha(mask.tobytes()),aux_step_sec=[],early=early_info,late=late_info,negative=neg_info,early_steps=shift,actual=[])
        focus_t=torch.from_numpy(focus).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(focus_sha=sha(focus.tobytes()),guide=[],kernel=11)
        star_t=torch.from_numpy(star).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(star_sha=sha(star.tobytes()),star_steps=[],translation=[-21,-71])
        schedule.update(cloth=cloth_info,cloth_steps=[],cloth_sha=sha(velvet.tobytes()))
        cloth_t=torch.from_numpy(velvet).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(flat=flat_info,contrast_steps=[],contrast_scale=2.2,contrast_limit=1.8)
        contrast_t=torch.from_numpy(contrast_mask).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(contrast_mask_sha=sha(contrast_mask.tobytes()))
        schedule.update(orthogonal=[],orth_kernel=3)
        spine_t=torch.from_numpy(spine).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(spine_steps=[],spine_sha=sha(spine.tobytes()))
        shine_t=torch.from_numpy(shine).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(shine_sha=sha(shine.tobytes()),shine_steps=[],shine_gain=2.32,angular=True)
        cube_check=torch.from_numpy(check_cube).to(device=z.device,dtype=z.dtype).cpu()
        mult_check=shine_t[0,0].cpu()
        schedule.update(power_check=dict(numpy=np.__version__,dtype=str(z.dtype),power=sha(check_cube.tobytes()),multiply=sha(shine.tobytes()),max_abs=float(np.abs(check_cube-shine).max()),bf16_mismatch=int((cube_check!=mult_check).sum().item()),bf16_power=sha(cube_check.view(torch.uint8).numpy().tobytes()),bf16_multiply=sha(mult_check.view(torch.uint8).numpy().tobytes())))
        pad_t=torch.from_numpy(pad).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(pad_sha=sha(pad.tobytes()),pad_gain=.64,pad_left=.32,pad_steps=[])
        schedule.update(diffuse_steps=[],diffuse_gain=1.24,diffuse_kernel=11)
        pivot_t=torch.from_numpy(pivot).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(pivot_sha=sha(pivot.tobytes()),pivot_steps=[],pivot_gain=.78)
        perimeter_t=torch.from_numpy(perimeter).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(perimeter_sha=sha(perimeter.tobytes()),perimeter_steps=[],perimeter_gain=.76)
        spoke_t=torch.from_numpy(spoke).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(spoke_sha=sha(spoke.tobytes()),spoke_steps=[],spoke_gain=1.18)
        arch_t=torch.from_numpy(arch).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(arch_sha=sha(arch.tobytes()),arch_steps=[],arch_gain=1.04)
        carrier_t=torch.from_numpy(carrier).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(carrier_sha=sha(carrier.tobytes()),carrier_gain=1.12,carrier_shift=1,carrier_steps=[])
        varnish_t=torch.from_numpy(varnish).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(varnish_sha=sha(varnish.tobytes()),varnish_gain=.54,jupiter_width=34.,varnish_steps=[])
        rails_t=torch.from_numpy(rails).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(rails_sha=sha(rails.tobytes()),rails_gain=1.12,rails_steps=[])
        studs_t=torch.from_numpy(studs).to(device=z.device,dtype=z.dtype)[None,None]
        schedule.update(studs_sha=sha(studs.tobytes()),studs_gain=.83,studs_steps=[])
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
            edit=initial if n<3 else refined_edit
            orbit_record['selection'].append('initial' if edit is initial else 'refined')
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            schedule['actual'].append('spatial' if n<shift else 'late')
            p=forward(pos)
            if 4<=n<17:
                torch.cuda.synchronize()
                start_contrast=time.monotonic()
                direction=p-forward(flat)
                strength=direction.square().mean(dim=1,keepdim=True).sqrt()
                contrast_cap=1.8*strength.mean()
                direction=direction*(contrast_cap/strength.clamp_min(.00001)).clamp_max(1.)
                torch.cuda.synchronize()
                schedule['contrast_steps'].append([n+1,time.monotonic()-start_contrast,float(contrast_cap.item())])
                del strength,contrast_cap
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if n<shift:
                torch.cuda.synchronize()
                start=time.monotonic()
                other=forward(early)
                assert p.shape==z.shape==other.shape
                if n>=1:
                    schedule['front_steps'].append(n+1)
                    p=p+filled*(other-p)
                else:
                    p=p+layout*(other-p)
                del other
                torch.cuda.synchronize()
                schedule['aux_step_sec'].append(time.monotonic()-start)
            if 5<=n<15:
                torch.cuda.synchronize()
                tb=time.monotonic()
                shade=forward(cloth)
                p=p+cloth_t*(shade-p)
                torch.cuda.synchronize()
                schedule['cloth_steps'].append([n+1,time.monotonic()-tb])
                del shade
            if neg is not None:
                q=forward(neg)
                if 4<=n<17:
                    axis=p-q
                    def local_dot(u,v):
                        return torch.nn.functional.avg_pool2d((u*v).mean(dim=1,keepdim=True),3,stride=1,padding=1,count_include_pad=False)
                    proj=(local_dot(direction,axis)/local_dot(axis,axis).clamp_min(1.e-6)).clamp(-1.,1.)
                    direction=direction-proj*axis
                    schedule['orthogonal'].append([n+1,float(proj.mean().item()),float(proj.abs().mean().item())])
                    del axis,proj
                p=q+j['cfg_scale']*(p-q)
            if 4<=n<17:
                p=p+2.2*contrast_t*direction
                del direction
            if 11<=n<23:
                tau=max(.08,float(t0.item())/1000.)
                diff=z-tau*p-edit
                bias=torch.nn.functional.avg_pool2d(diff,11,stride=1,padding=5,count_include_pad=False)
                p=p+(focus_t/tau)*bias
                schedule['guide'].append([n+1,tau,float(bias.abs().mean().item())])
                clean=z-tau*p
                hi=clean-torch.nn.functional.avg_pool2d(clean,5,stride=1,padding=2,count_include_pad=False)
                delta=star_t*(hi-torch.roll(hi,shifts=(-21,-71),dims=(-2,-1)))
                p=p+delta/tau
                schedule['star_steps'].append([n+1,float(delta.abs().max().item())])
                del diff,bias,clean,hi,delta
            if 13<=n<24:
                rt=max(.08,float(t0.item())/1000.)
                estimate=z-rt*p
                ray=estimate[:,:,33:41,76:84].mean((2,3),keepdim=True)-estimate[:,:,13:23,34:41].mean((2,3),keepdim=True)
                ray=ray/ray.square().mean(dim=1,keepdim=True).clamp_min(.0001).sqrt()
                coord=(estimate*ray).mean(dim=1,keepdim=True)
                base=torch.nn.functional.avg_pool2d(coord,3,stride=1,padding=1,count_include_pad=False)
                from_light=.6*torch.roll(coord,1,-1)+.4*torch.roll(coord,1,-2)
                response=(coord-.55*base-.45*from_light).clamp(0.,1.25)
                spec=2.32*shine_t*response*ray
                p=p-spec/rt
                schedule['shine_steps'].append([n+1,float(spec.abs().max().item()),float(spec.abs().mean().item())])
                gloss=.54*varnish_t*(.7+response.clamp_max(.6))*ray
                p=p-gloss/rt
                schedule['varnish_steps'].append([n+1,float(gloss.abs().max().item()),float(gloss.abs().mean().item())])
                relief=.83*studs_t*(.8+response.clamp_max(.45))*ray
                p=p-relief/rt
                schedule['studs_steps'].append([n+1,float(relief.abs().max().item()),float(relief.abs().mean().item())])
                lip=(coord-.5*(torch.roll(coord,1,-2)+torch.roll(coord,-1,-2))).clamp(0.,.55)
                glint=1.12*rails_t*(.14+lip)*ray
                p=p-glint/rt
                schedule['rails_steps'].append([n+1,float(glint.abs().max().item()),float(glint.abs().mean().item())])
                rimlight=.78*pivot_t*(.78+response.clamp_max(.36))*ray
                p=p-rimlight/rt
                schedule['pivot_steps'].append([n+1,float(rimlight.abs().max().item()),float(rimlight.abs().mean().item())])
                del rimlight
                gleam=.76*perimeter_t*(.18+lip+.42*response.clamp_max(.55))*ray
                p=p-gleam/rt
                schedule['perimeter_steps'].append([n+1,float(gleam.abs().max().item()),float(gleam.abs().mean().item())])
                del gleam
                side_lip=(coord-.5*(torch.roll(coord,1,-1)+torch.roll(coord,-1,-1))).clamp(0.,.55)
                reflect=1.04*arch_t*(.13+.60*lip+.56*side_lip+.25*response.clamp_max(.55))*ray
                p=p-reflect/rt
                schedule['arch_steps'].append([n+1,float(reflect.abs().max().item()),float(reflect.abs().mean().item())])
                del reflect,side_lip
                del lip,glint
                del relief
                del estimate,ray,coord,base,from_light,response,spec,gloss
            if 12<=n<23:
                tr=max(.08,float(t0.item())/1000.)
                pred=z-tr*p
                clothlit=.68*pred[:,:,81:87,149:154].mean((2,3),keepdim=True)+.32*pred[:,:,84:90,10:18].mean((2,3),keepdim=True)
                clothdim=pred[:,:,98:102,135:142].mean((2,3),keepdim=True)
                scatter=clothlit-clothdim
                cnorm=scatter.square().mean(dim=1,keepdim=True).clamp_min(.0001)
                dimness=((clothlit-pred)*scatter).mean(dim=1,keepdim=True)/cnorm
                low=torch.nn.functional.avg_pool2d(dimness,5,stride=1,padding=2,count_include_pad=False)
                light=.64*pad_t*(low-.22).clamp(0.,1.05)*scatter.clamp(-1.4,1.4)
                def mix_pad(v):
                    return torch.nn.functional.avg_pool2d(v,11,stride=1,padding=5,count_include_pad=False)
                level=dimness.clamp(-.3,1.35)
                reach=mix_pad(pad_t).clamp_min(.04)
                center=mix_pad(level*pad_t)/reach
                diffuse=1.24*pad_t.square()*(level-center).clamp(-.28,.48)*scatter.clamp(-1.4,1.4)
                schedule['diffuse_steps'].append([n+1,float(diffuse.abs().max().item()),float(diffuse.abs().mean().item())])
                light=light+diffuse
                del level,reach,center,diffuse
                p=p-light/tr
                schedule['pad_steps'].append([n+1,float(cnorm.item()),float(light.abs().max().item()),float(light.abs().mean().item())])
                del pred,clothlit,clothdim,scatter,cnorm,dimness,low,light
            if 15<=n<23:
                mt=max(.08,float(t0.item())/1000.)
                here=z-mt*p
                if n==15:
                    anchor=torch.roll(here,1,-2)
                move=1.12*carrier_t*(here-anchor)
                p=p+move/mt
                schedule['carrier_steps'].append([n+1,float(move.abs().max().item()),float(move.abs().mean().item())])
                if n==22:
                    del anchor
                del here,move
            if 15<=n<24:
                spoke_time=max(.08,float(t0.item())/1000.)
                spoke_est=z-spoke_time*p
                spoke_hi=spoke_est-.88*torch.nn.functional.avg_pool2d(spoke_est,5,stride=1,padding=2,count_include_pad=False)
                spoke_res=1.18*spoke_t*(spoke_hi-torch.roll(spoke_hi,shifts=(-17,-6),dims=(-2,-1)))
                p=p+spoke_res/spoke_time
                schedule['spoke_steps'].append([n+1,float(spoke_res.abs().max().item()),float(spoke_res.abs().mean().item())])
                del spoke_res,spoke_hi,spoke_est
            if 8<=n<22:
                stau=max(.08,float(t0.item())/1000.)
                edge=spine_t*(z-stau*p-edit)
                p=p+edge/stau
                schedule['spine_steps'].append([n+1,float(edge.abs().max().item())])
                del edge
            if 17<=n<25:
                if n==17:schedule.update(grain_steps=[],grain_gain=.155,depthgrain_sha=sha(depthgrain.tobytes()),depthgrain_band=[310,424])
                gt=max(.08,float(t0.item())/1000.)
                ge=z-gt*p
                gr=ge[:,:,33:41,76:84].mean((2,3),keepdim=True)-ge[:,:,13:23,34:41].mean((2,3),keepdim=True)
                gr=gr/gr.square().mean(dim=1,keepdim=True).clamp_min(.0001).sqrt()
                def grain_pool(x):
                    return torch.nn.functional.avg_pool2d(x,3,stride=1,padding=1,count_include_pad=False)
                residual=ge-grain_pool(ge)
                residual=residual-.85*gr*(residual*gr).mean(dim=1,keepdim=True)
                eng=grain_pool(residual.square().mean(dim=1,keepdim=True))
                decay=(1.+eng/.16).reciprocal()
                advance=.155*residual*decay*dg_t
                schedule['grain_steps'].append([n+1,float(advance.abs().max().item()),float(advance.abs().mean().item()),float(decay.mean().item())])
                p=p-advance/gt
                del ge,gr,residual,eng,decay,advance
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
    return dict(condition_schedule=schedule,orbit_record=orbit_record,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1)+len(schedule["aux_step_sec"])+len(schedule["cloth_steps"])+len(schedule["contrast_steps"]),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
