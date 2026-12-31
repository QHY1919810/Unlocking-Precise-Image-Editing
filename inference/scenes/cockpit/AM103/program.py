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
    measure=dict(edit_pixels=list(im.size),text_pixels=list(resize(im,384).size))
    def encode(text,proc,caption):
        ins=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(im,384)],padding=True,return_tensors='pt').to('cuda:0')
        measure.update(vision_grid=ins['image_grid_thw'].tolist(),vision_tensor=list(ins['pixel_values'].shape))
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
        measure.update(edit_shape=list(edit.shape))
        controls=[]
        noise_shape=list(z.shape)
        def fingerprint(v):
            return sha(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        assert edit.shape==z.shape
        import torch.nn.functional as F
        # Second native encoding of the same unmodified source at display scale.
        small=src.resize((896,672),Image.Resampling.BICUBIC)
        tin=torch.tensor(np.array(small),device='cuda',dtype=DT)*(2/255)-1
        mini=vae.encode(tin.permute(2,0,1).unsqueeze(0),tiled=False).float()
        assert list(mini.shape)==[1,16,84,112]
        measure.update(glyph_pixels=list(small.size),glyph_tensor=list(mini.shape),
                       glyph_resample='Pillow bicubic from original',glyph_hash=fingerprint(mini),
                       glyph_offsets=[[58,31],[58,82]])
        glyph_source=F.pad(mini,(0,48,0,36))
        del tin,small,mini
        origin=edit.float()
        H,W=origin.shape[-2:]
        y,x=torch.meshgrid((torch.arange(H,device=z.device)+.5)*543/H,(torch.arange(W,device=z.device)+.5)*724/W,indexing='ij')
        def sample(a,b):
            return F.grid_sample(origin,torch.stack([a/362-1,b/271.5-1],-1)[None],mode='bicubic',padding_mode='border',align_corners=False)
        def soft(a,w=4.5):
            return (a/w+.5).clamp(0,1)
        def panes(x,y):
            outer=(x-362).abs()
            side=302+.012*y
            return soft(y-16)*soft(279-y)*soft(outer-9.4+.005*y)*soft((outer-side).abs()-21+.017*y)
        win=panes(x,y)
        edge=362-(x-362).abs()
        arm=torch.where(edge<153,275+(153-edge)*.19,275+(edge-153)*.071)
        wiper=soft(4-(y-arm).abs(),4)*soft(edge-78)*soft(325-edge)
        win=win*(1-wiper)
        ang=math.radians(30-20)
        c,s=math.cos(ang),math.sin(ang)
        th=math.radians(5)
        f=365.
        u=(x-362)*c-(y-162)*s
        v=(x-362)*s+(y-162)*c
        den=math.cos(th)+math.sin(th)*v/f
        a=362+u/den
        b=162+(v*math.cos(th)-f*math.sin(th))/den
        # Reflect unseen slivers, interpolate across missing columns from the original latent.
        a=724-(724-a.abs()).abs()
        b=torch.where(b<25,25+(25-b)*.33,b)
        b=267-(b-267).abs()
        aa=a.clamp(4,720)
        remap=sample(aa,b)
        for left,right in [(30,89),(345,379),(635,694)]:
            alpha=((aa-left)/(right-left)).clamp(0,1)
            cross=sample(torch.full_like(aa,left),b)*(1-alpha)+sample(torch.full_like(aa,right),b)*alpha
            remap=torch.lerp(remap,cross,soft(torch.minimum(aa-left,right-aa),3))
        anchor=torch.lerp(origin,remap,win)
        # Estimate a sky-to-ground direction on the present source latent.
        sidebands=torch.maximum(soft(6.4-((x-243).abs()-20).abs(),4),soft(6.4-((x-481).abs()-20).abs(),4))
        def reference(height):
            mask=sidebands*soft(7-(y-height).abs(),4)
            return (origin*mask).sum((-2,-1),keepdim=True)/mask.sum().clamp_min(.01)
        sky=reference(428)
        earth=reference(452)
        terrain_direction=earth-sky
        measure.update(terrain_direction=fingerprint(terrain_direction))
        def flight_displays(anchor,calibrated):
            for cx,cy,w,h,drop in [(243.,439.6,34,36,6.25),(481.,439.6,34,36,6.25),(362.,414.6,13,14,2.55)]:
                dx=x-cx
                dy=y-cy
                # Precompensate display-size dependent roll response of the native decoder.
                dial=ang+math.radians(-1.6 if cx<362 else -2.5) if calibrated and w>20 else ang
                dc,ds=math.cos(dial),math.sin(dial)
                fx=(dc*dx-ds*dy).clamp(-w+1,w-1)
                fy=(ds*dx+dc*dy-drop).clamp(-h+2,h-2)
                inside=soft(w-dx.abs(),3)*soft(h-dy.abs(),3)
                radius=5.1 if w>20 else 2.6
                # Keep the fixed index in its native phase. Change only the estimated
                # fraction of the ground underneath it. Remove its transported copy.
                base=sample(cx+fx,cy+fy)
                transition=soft(radius-fy.abs(),3.4)
                field=torch.lerp(sky,earth,soft(fy,4.5))
                moving=torch.lerp(base,field,transition)
                fixed=origin+.81*(soft(fy,5.0)-soft(dy,5.0))*terrain_direction
                sphere=torch.lerp(moving,fixed,soft(radius-dy.abs(),3.4))
                anchor=torch.lerp(anchor,sphere,inside)
            return anchor
        calibrated_anchor=flight_displays(anchor,True)
        anchor=flight_displays(anchor,False)
        dial_delta=calibrated_anchor-anchor
        # Contrast the two sides of the standby transition along the measured ground direction.
        bx=x-362.
        by=y-414.6
        band=soft(12.5-bx.abs(),3)*soft(6.-(by-2.55).abs(),2)
        dial_delta=dial_delta+.58*(band*bx/12.5)[None,None]*terrain_direction
        measure.update(dial_delta=fingerprint(dial_delta),dial_from=16)
        # Projected AM source islands. For compact sails, do local integer-cell shifts
        # to keep small details resolvable at the encoder's spatial sampling rate.
        islands=soft(29-(aa-424).abs(),14)*soft(12-(b-222).abs(),10)
        for ax,ay in [(338,218),(317,237),(395,248),(456,219),(449,266),(504,249)]:
            scale=math.cos(th)-math.sin(th)*(ay-162)/f
            pu=(ax-362)/scale
            pv=((ay-162)*math.cos(th)+f*math.sin(th))/scale
            tx=362+c*pu+s*pv
            ty=162+c*pv-s*pu
            if ty>=280:continue
            region=soft(12-(x-tx).abs(),10)*soft(10-(y-ty).abs(),8)
            dx=round((tx-ax)*W/724)
            dy=round((ty-ay)*H/543)
            shifted=torch.roll(origin,(dy,dx),(-2,-1))
            anchor=torch.lerp(anchor,shifted,region*win)
            islands=torch.maximum(islands,region)
        preserve=(win*islands)[None,None]
        # Integer shifts to retain the IAS glyph's encoded spatial phase.
        def latent_mean(mask):
            return (origin*mask).sum((-1,-2),keepdim=True)/mask.sum().clamp_min(.01)
        # Restrict the comparison to source text with a dark background.
        teal=soft(6.3-(y-506.2).abs(),3)*torch.maximum(soft(25-(x-233).abs(),4),soft(25-(x-464).abs(),4))
        amber=soft(7.9-(y-347.2).abs(),3)*torch.maximum(soft(21-(x-178).abs(),3),soft(21-(x-290).abs(),3))
        delta=latent_mean(teal)-latent_mean(amber)
        measure.update(chroma=fingerprint(delta))
        pitch=torch.zeros_like(win)
        stroke_delta=torch.zeros_like(origin)
        for tx,dx in [(274.25,31),(505.65,82)]:
            region=soft(6.2-(x-tx).abs(),2.6)*soft(9.2-(y-506).abs(),3)
            glyph=torch.roll(glyph_source,(58,dx),(-2,-1))+1.16*delta
            # Isolate the digit from the preceding 4 using the PITCH label gap.
            glyph=torch.where(((x-tx)<-4.0)[None,None],torch.roll(origin,(0,2),(-2,-1)),glyph)
            glyph=torch.where((y>511.5)[None,None],origin,glyph)
            anchor=torch.lerp(anchor,glyph,region)
            if dx==82:
                margin=((x-tx < -4.) & (x-tx > -7.) & (y>500.) & (y<511.5))[None,None]
                margin_delta=torch.where(margin,glyph-anchor,torch.zeros_like(anchor))
                measure.update(margin_delta=fingerprint(margin_delta),margin_from=19)
            gap=latent_mean(((x-tx+12).abs()<3.) & ((y-506).abs()<6.))
            face=((x-tx).abs()<4.5) & (y>499.) & (y<511.5)
            stroke_delta=stroke_delta+face[None,None]*region*(anchor-gap)
            pitch=torch.maximum(pitch,region)
        preserve=torch.maximum(preserve,pitch[None,None])
        measure.update(pitch=fingerprint(pitch))
        # Estimate the incident illumination from this trajectory's encoded source.
        golden=soft(42-(x-491).abs(),14)*soft(8-(y-146).abs(),5)
        deck=soft(230-(x-362).abs(),40)*soft(5-(y-293).abs(),4)*soft((x-362).abs()-29,9)
        daylight=latent_mean(golden)-latent_mean(deck)
        # Map direction to the projected sun. Rays from a frame surface passing
        # through a nearby pane will be more exposed than the back of a pillar.
        ax,ay=492.,82.
        scale=math.cos(th)-math.sin(th)*(ay-162)/f
        pu=(ax-362)/scale
        pv=((ay-162)*math.cos(th)+f*math.sin(th))/scale
        sx=362+c*pu+s*pv
        sy=162+c*pv-s*pu
        rx,ry=sx-x,sy-y
        distance=(rx.square()+ry.square()+1).sqrt()
        def exposed(span):
            return panes(x+span*rx/distance,y+span*ry/distance)
        rim=.30*exposed(6)+.18*exposed(13)+.09*exposed(23)
        strength=(.07+.93*torch.exp(-distance.square()/(2*235**2)))
        spill=(1-win)*soft(315-y,18)*strength*(rim+.06)
        spill=spill+.065*soft(y-315,24)*torch.exp(-((x-sx)/195).square()-((y-315)/105).square())
        spill=spill[None,None]*(1-preserve)
        measure.update(spill=fingerprint(spill),daylight=fingerprint(daylight),sun=[sx,sy])
        anchor=anchor+spill*daylight
        # Estimate broad colour directions from the current encoded source only.
        def patch(cx,cy,rx,ry):
            return latent_mean(soft(rx-(x-cx).abs(),4)*soft(ry-(y-cy).abs(),4))
        def unit(a):
            return a/a.square().sum(1,keepdim=True).sqrt().clamp_min(1e-5)
        def along(a,axis):
            return (a*axis).sum(1,keepdim=True)*axis
        neutral=patch(183,34,38,10)
        intensity=unit(neutral-patch(158,7,54,4))
        water_tint=patch(394,204,17,10)-neutral
        blue_dir=unit(water_tint-along(water_tint,intensity))
        leaf_tint=patch(212,217,50,12)-neutral
        green_dir=unit(leaf_tint-along(leaf_tint,intensity)-along(leaf_tint,blue_dir))
        measure.update(tone_axes=fingerprint(torch.cat((neutral,intensity,blue_dir,green_dir),1)))
        measure.update(projected_condition=fingerprint(anchor),optical_f=f)
        def lp(v,k):
            return F.avg_pool2d(v,k,1,k//2,count_include_pad=False)
        core=lp(win[None,None],3)
        condition=edit.float()
        edit=torch.lerp(condition,lp(anchor,5)*.20,core).to(DT)
        edit=torch.lerp(edit.float(),anchor,preserve).to(DT)
        outdoor_low=lp(anchor,5)
        outdoor_detail=anchor-outdoor_low
        edge_edit=torch.lerp(condition,.20*outdoor_low+.55*outdoor_detail,core).to(DT)
        edge_edit=torch.lerp(edge_edit.float(),anchor,preserve).to(DT)
        measure.update(edge_condition=fingerprint(edge_edit))
        measure.update(region=fingerprint(preserve))
        measure.update(condition=fingerprint(edit))
        coeff=origin.new_tensor([1,6,15,20,15,6,1])/64
        kernel=(coeff[:,None]*coeff[None,:])[None,None].repeat(origin.size(1),1,1,1)
        def smooth(v):
            return F.conv2d(F.pad(v,(3,3,3,3),mode='reflect'),kernel,groups=origin.size(1))
        # Under the assumed rigid projection the open horizon starts near x=310.
        water=soft(102-(aa-409).abs(),34)*soft(49-(b-166).abs(),28)
        lock=water[None,None]
        measure.update(horizon=fingerprint(lock))

        # Approximate projected tree line and coast in the source coordinate system.
        boundary=soft(287-aa+.32*(b-193),24)*soft(b-149-.13*(aa-120),30)*soft(238-b,21)
        boundary=torch.maximum(boundary,soft(aa-550+.57*(b-176),26)*soft(b-165+.16*(aa-563),30)*soft(241-b,20))
        near=soft(b-243,18)*torch.maximum(soft(303-aa,34),soft(aa-503,30))
        grove=(torch.maximum(boundary,near)*win)[None,None]*(1-preserve)*(1-lock)
        measure.update(grove=fingerprint(grove),area=float(grove.sum().item()))
        # Independent photographic prediction above the instrument panel.
        scene=soft(310-y,12)[None,None]*(1-preserve)
        scene=torch.maximum(grove,scene*(.76+.24*core))
        # Protect only the small facts that cannot be recovered from coarse geometry.
        disc=soft(20-distance,10)
        blades=lp(wiper[None,None],3)*1.9
        guards=torch.maximum(preserve,torch.maximum(disc[None,None],blades.clamp(0,1)))
        upper=soft(318-y,10)
        # Keep the text strip, screens, lever heads and center pins on their original path.
        dx=(x-362).abs()
        knobs=torch.zeros_like(x)
        for px,py in [(73,347),(224,347),(340,347),(454,347),(570,347),(652,347)]+[(u,v) for u in (15,709) for v in (402,425,448,471,494)]:
            dist=((x-px).square()+(y-py).square()).sqrt()
            knobs=torch.maximum(knobs,soft((15 if py==347 else 11)-dist,5))
        # Preserve the front index, letting the barrel and recess change independently.
        pins=torch.zeros_like(x)
        faces=[(67,346),(224,351),(339,351),(454,351),(569,351),(657,346)]
        faces.extend([(u if left else 724-u,v) for left in (True,False) for u,v in [(12,406),(15,430),(18,453),(23,486),(28,511)]])
        for px,py in faces:
            dist=((x-px).square()+(y-py).square()).sqrt()
            pins=torch.maximum(pins,soft((10 if py<380 else 8.5)-dist,4))
        fasteners=torch.zeros_like(x)
        for px,heights in [(45,[4,62,114,162,205,245,282]),(362,[8,64,114,162,205,245,282]),(679,[4,62,114,162,205,245,282])]:
            for py in heights:
                dist=((x-px).square()+(y-py).square()).sqrt()
                fasteners=torch.maximum(fasteners,soft(8-dist,5))
        guards=torch.maximum(guards,fasteners[None,None])
        measure.update(pins=fingerprint(pins),fasteners=fingerprint(fasteners))
        sides=soft(dx-320,8)*soft(y-388,9)*soft(515-y,10)
        ledge=soft(y-517,5)
        rods=torch.zeros_like(x)
        for px in (134,237,488,590):
            rods=torch.maximum(rods,soft(16-(x-px).abs(),7)*soft(y-511,7))
        casing=torch.maximum(torch.maximum(sides,ledge),knobs)*(1-rods)*(1-pins)
        rebuild=torch.maximum(upper,.86*casing)[None,None]*(1-guards)
        scene=torch.maximum(scene,.78*casing[None,None])*(1-guards)
        measure.update(scene=fingerprint(scene),scene_area=float(scene.sum().item()),rebuild=fingerprint(rebuild),fraction=rebuild.mean().item(),guards=fingerprint(guards))
        # Keep the sky on the original lighting path. b is folded outside
        # the visible source, so exclude the cockpit from this restriction.
        light_zone=torch.maximum(soft(b-113,46),soft(y-272,30))[None,None]
        # Approximate the width of the open channel from the original headlands.
        # Restrain coarse colour drift over water without forcing wave detail.
        port=298+.25*(b-186).clamp(-24,60)
        starboard=555-.86*(b-162).clamp(0,48)
        channel=soft(aa-port+6,30)*soft(starboard+9-aa,34)*soft(b-159,18)
        channel=(channel*win)[None,None]
        light_zone=light_zone*(1-.91*channel)
        measure.update(channel=fingerprint(channel),light_zone=fingerprint(light_zone),light_fraction=(rebuild*light_zone).mean().item())
        # Limit the panel experiment to the backing plate around readouts.
        plate=soft(y-318,7)*soft(364-y,6)*(1-pins)
        for xl,xr,yt,yb in [(6,53,326,352),(670,718,326,352),(147,204,324,360),(258,316,324,360),(368,431,324,360),(482,544,324,360)]:
            bezel=soft(x-xl,5)*soft(xr-x,5)*soft(y-yt,4)*soft(yb-y,4)
            plate=plate*(1-bezel)
        plate=plate[None,None]
        measure.update(plate=fingerprint(plate),plate_fraction=plate.mean().item())
        # Feather the upper sky away from the projected ridgelines and sun.
        ceiling=136.-25.*soft(x-352.,64.)-54.*soft(x-532.,82.)
        sky=(win*soft(ceiling-y,34.)*soft(distance-36.,30.)*soft(y-25.,13.))[None,None]
        sky=sky*(1-guards)
        measure.update(sky=fingerprint(sky),sky_area=float(sky.sum().item()))
        facing=torch.exp(-((x-sx)/176.).square()-((y-287.)/162.).square())[None,None]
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
        measure.update(positive_sha256=sha(j['prompt'].encode('utf8')),positive_tokens=int(pos.shape[1]))
        neg=encode(text,proc,j['negative_prompt']) if j['cfg_scale']!=1 else None
        auxiliary=["真实民航客机驾驶舱的全幅相机实拍照片，镜头对焦清晰，深景深，自然曝光。低阳光擦过风挡边框和仪表台，哑光金属漆、细纹橡胶、旋钮滚花和螺钉各有真实质感，缝隙中有柔和阴影。窗外雪峰露出岩层和积雪沟，空气通透，从客机远望山坡上的混交林，层叠的林带沿山脊和沟谷起伏，细密的松林与阔叶林疏密各异，斜射的阳光在林冠间投下细碎的阴影，越远的树林轮廓越小越淡。逆光下海面深蓝，细碎波峰自然散射阳光。","真实民航客机驾驶舱的全幅相机实拍照片，镜头对焦清晰，深景深，自然曝光。低阳光擦过风挡边框和仪表台，哑光金属漆、细纹橡胶、旋钮滚花和螺钉各有真实质感，缝隙中有柔和阴影。窗外雪峰露出岩层和积雪沟，空气通透，俯瞰山坡上郁郁葱葱的混交林。细小的针叶树和阔叶树聚成疏密不一的树丛，阳光照亮凸起的树冠，林隙中可见大片斑驳的深阴影。逆光下海面深蓝，细碎波峰自然散射阳光。","民航客机驾驶舱内拍摄的纪实照片，逆光，白平衡中性，亮部有层次，阴影保留细节。窗框、仪表台的消光涂层、橡胶、螺钉和旋钮滚花呈现细微的漫反射和磨损。透过风挡从高空眺望数公里外的山海，山坡上森林连绵，顺着山谷明暗起伏，远坡渐融入蓝灰色薄霭。雪峰岩壁层理交错，积雪厚薄不均，海面散布疏密不一的微光。","透过民航客机风挡拍摄的自然天空照片，低角度日光照着层层起伏的碎积云。左侧云层宽阔，内部团簇大小各异，阴影从冷灰蓝逐渐过渡到柔和的灰白，云底有明暗深浅，云缘有蓬松的薄纱和透出蓝天的缝隙。右侧薄云有透光的暖色边缘，低太阳周围空气通透。自然曝光，细节清晰。","从客机驾驶舱望出去的卡通插画，山海天空由大片平涂色块拼成。云朵有整齐的圆弧轮廓和硬描边，山林是成排等距的三角形，海面的黄色波光像重复铺贴的点阵。色彩饱和的低多边形游戏画面。"]
        canopies=[encode(text,proc,description) for description in auxiliary]
        measure.update(auxiliary=auxiliary,aux_hash=[fingerprint(c) for c in canopies],aux_shape=[list(c.shape) for c in canopies])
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
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[step_edit],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            # Both CFG passes share a reference. Release projected fine detail before late steps.
            blend=min(1.,max(0.,(n-6)/9.))
            edge_weight=1.-blend*blend*(3.-2.*blend)
            step_edit=torch.lerp(edit.float(),edge_edit.float(),edge_weight).to(DT)
            # Establish identity first. All three predictions then share the
            # same attenuated edit reference, preserving the layout controls.
            phase=min(1.,max(0.,(n-6)/6.))
            release=phase**2*(3.-2.*phase)
            step_edit=(step_edit.float()*(1-.94*release*rebuild)).to(DT)
            p=forward(pos)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            wood=1.14*min(1.,max(0.,(n-2)/4.),max(0.,(26-n)/4.))
            delta_hash=None
            exposure_hash=None
            cloud_hash=None
            if wood>0:
                arbor=forward(canopies[int(n>=11)+int(n>=18)])
                delta_hash=fingerprint(arbor)
                if 11<=n<18:
                    exposure=forward(canopies[2])
                    exposure_hash=fingerprint(exposure)
                    arbor=torch.lerp(exposure.float(),arbor.float(),grove).to(DT)
                if 5<=n<23:
                    vapor=forward(canopies[3])
                    cloud_hash=fingerprint(vapor)
                    arbor=torch.lerp(arbor.float(),vapor.float(),sky).to(DT)
                p=torch.lerp(p.float(),arbor.float(),wood*scene).to(DT)
            anti_hash=None
            if neg is not None:
                q=forward(neg)
                if 11<=n<21:
                    anti=forward(canopies[4])
                    anti_hash=fingerprint(anti)
                    q=torch.lerp(q.float(),anti.float(),.44*core*rebuild*(1-guards)*torch.maximum(sky,channel)).to(DT)
                p=q+j['cfg_scale']*(p-q)
            coord=float(t0.item())/1000
            if not 0<coord<1.01:raise ValueError('time')
            start=time.monotonic()
            before=fingerprint(p)
            r0=.96*min(1,max(0,(coord-.30)/.49))
            rc=.91*min(1,max(0,(coord-.53)/.31))
            rb=.48*min(1,max(0,(coord-.72)/.20))
            reference_now=anchor+dial_delta if n>=15 else anchor
            diff=(z.float()-(reference_now+2.35*margin_delta+.26*stroke_delta if n>=18 else reference_now))/coord-p.float()
            low=smooth(diff)
            band=.95*min(1,max(0,(coord-.42)/.31))
            coarse=torch.lerp(rc*low,band*low,lock)
            fine=rb*(.10+.90*lock)*(diff-low)
            common=torch.lerp(r0*diff,coarse+fine,core)
            # Keep large-scale projection, release fine-scale velocity to the model.
            freer=torch.lerp(r0*low,coarse,core)
            common=torch.lerp(common,freer,.98*release*rebuild)
            # Let the model choose broad colour and illumination on the same
            # surfaces. Normalize within the mask so display values cannot bleed in.
            broad=lp(common*rebuild,15)/lp(rebuild,15).clamp_min(.30)
            light_release=.82*min(1.,max(0.,(coord-.32)/.36))
            common=common-light_release*rebuild*light_zone*broad
            # Release only coarse illumination, retain the original edge residual.
            base_light=lp(common*plate,7)/lp(plate,7).clamp_min(.30)
            common=common-.96*plate*base_light
            if 5<=n<18:common=common*(1-.60*sky)
            local=.96*min(1,max(0,(coord-.062)/.20))
            p=(p.float()+torch.lerp(common,local*diff,preserve)).to(DT)
            # Reduce low-frequency deviation from the neutral line late in denoising.
            tone_gain=.303*min(1.,max(0.,(.32-coord)/.09),max(0.,(coord-.08)/.10))
            tone_hash=None
            if tone_gain>0:
                pane=core
                clean=z.float()-coord*p.float()
                broad_tint=lp((clean-neutral)*pane,5)/lp(pane,5).clamp_min(.40)
                chromatic=along(broad_tint,blue_dir)+along(broad_tint,green_dir)
                correction=tone_gain*pane*chromatic/coord
                axis=unit(daylight)
                surplus=((clean-anchor)*axis).sum(1,keepdim=True).clamp_min(0.)
                correction=correction+1.10*tone_gain*upper[None,None]*(1-core)*rebuild*surplus*axis/coord
                # Guide only cockpit materials toward incident light from the projected sun.
                surface=torch.maximum(plate,upper[None,None]*(1-core)*rebuild)*(1-guards)
                warmth=daylight-.52*along(daylight,intensity)
                correction=correction-.34*tone_gain*facing*surface*warmth/coord
                tone_hash=fingerprint(correction)
                p=(p.float()+correction).to(DT)
            after=fingerprint(p)
            controls.append(dict(step=n+1,kind='prediction',tone_gain=tone_gain,tone_hash=tone_hash,sigma=coord,before=before,after=after,seconds=time.monotonic()-start,base=r0,low=rc,high=rb,fine=local,band=band,edge_weight=edge_weight,release=release,light_release=light_release,broad_hash=fingerprint(broad),base_light=fingerprint(base_light),wood=wood,aux_index=int(n>=11)+int(n>=18) if wood>0 else None,canopy=delta_hash,exposure_hash=exposure_hash,cloud_hash=cloud_hash,anti_hash=anti_hash,edit_hash=fingerprint(step_edit)))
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

    return dict(noise_shape=noise_shape,encoder=measure,controls=controls,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1)+sum(int(v["wood"]>0)+int(v["exposure_hash"] is not None)+int(v["cloud_hash"] is not None)+int(v["anti_hash"] is not None) for v in controls),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
