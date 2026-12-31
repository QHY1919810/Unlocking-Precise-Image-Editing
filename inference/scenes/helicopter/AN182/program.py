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
        torch.cuda.synchronize(0)
        begin_aux=time.monotonic()
        auxiliary=src.resize((640,480),Image.Resampling.BICUBIC)
        y=torch.tensor(np.array(auxiliary),device='cuda',dtype=DT)*(2/255)-1
        small=vae.encode(y.permute(2,0,1).unsqueeze(0),tiled=False)
        torch.cuda.synchronize(0)
        extra_encode_seconds=time.monotonic()-begin_aux
        del auxiliary,y
        clear()
        phase_start=time.monotonic()
        phase_image=src.resize((1728, 1296),Image.Resampling.BICUBIC)
        phase_pixels=torch.tensor(np.array(phase_image),device='cuda',dtype=DT)*(2/255)-1
        phase_latent=vae.encode(phase_pixels.permute(2,0,1).unsqueeze(0),tiled=False)
        torch.cuda.synchronize(0)
        phase_seconds=time.monotonic()-phase_start
        extra_encode_seconds+=phase_seconds
        del phase_image,phase_pixels
        del x,vae
        # Preserve fixed-size dial legends from current input latent, with tapered neighbourhood.
        assert tuple(edit.shape[-2:])==(120,160)
        def stamp_cond(x):
            return sha(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        def instrument_reference(src):
            y,x=torch.meshgrid(torch.arange(120,device=src.device)*8.+4,torch.arange(160,device=src.device)*8.+4,indexing='ij')
            def selection(l,t,r,b):
                dist=torch.minimum(torch.minimum(x-l,r-x),torch.minimum(y-t,b-y))
                turn=((dist+14.)/14.).clamp(0.,1.)
                return turn*turn*(3.-2.*turn)
            fields=[(231,730,405,754),(250,885,384,911),(476,801,513,829),(655,801,687,829),
                    (719,737,805,931),(855,751,984,908)]
            weight=torch.stack([selection(*f) for f in fields]).amax(0)
            return src.float().clone(),weight[None,None,:,:]
        t_ref=time.monotonic()
        lettering,confidence=instrument_reference(edit)
        reference_hash=stamp_cond(lettering)
        setup_wall=time.monotonic()-t_ref
        interventions=[]
        info={}
        # Image conditioning only. Source VAE features, not scheduler state.
        def reposition(edit, angle=20., shift=.00153, weight=1., tail=.12):
            import torch.nn.functional as F
            hh,ww=edit.shape[-2:]
            inp=edit.reshape(1,-1,hh,ww).float()
            Y,X=torch.meshgrid((torch.arange(hh,device=edit.device)+.5)*543/hh,
                               (torch.arange(ww,device=edit.device)+.5)*724/ww,indexing='ij')
            sn,cs=math.sin(math.radians(angle)),math.cos(math.radians(angle))
            u=cs*(X-362)+sn*(Y-214)
            v=cs*(Y-214)-sn*(X-362)+214
            def smooth(t):
                z=t.clamp(0.,1.)
                return z*z*(3.-2.*z)
            # approximate inverse motion in road plane and vertical facades
            # Intersect rays with tilted ground or with walls bordering the avenue.
            avenue=(u.abs()*1.095).clamp(max=206.)
            # Further from the facade corner all points share facade depth.
            depth=torch.maximum(v+10,avenue)
            # The intersection must be a single projective plane, even behind occluding hulls.
            depth=torch.lerp(depth,v+10.,smooth((v-152.)/32.))
            scale=(1+shift*depth.clamp(min=0)).reciprocal()
            xx=362+u*scale
            yy=(v+10)*scale-10
            # Keep the camera frame and both wipers fixed. Mask is defined on the feature lattice.
            def cab(x,y):
                dx=(x-362).abs()
                pillar=(dx-(302.+.123*(y-60))).abs()
                upper=(dx-(296.-1.21*(50-y))).abs()
                line=(y-(354.+(218.-dx)*.438)).abs()
                blade=torch.minimum(5.-line,torch.minimum(dx-173.,287.-dx))
                pivot=8.8-((dx-289.).square()+(y-327.).square()).sqrt()
                joint=torch.minimum(4.7-(dx-284.5-.20*(y-330.)).abs(),torch.minimum(y-325.,382.-y))
                stay=torch.minimum(2.1-(y-364.8-.285*(287.-dx)).abs(),torch.minimum(dx-223.,289.-dx))
                wiper=torch.stack([blade,pivot,joint,stay]).amax(0)
                side=torch.minimum(18.-pillar,y-43.)
                arch=torch.minimum(16.-upper,62.-y)
                hood=torch.minimum(57.-y,122.-.26*y-dx)
                return torch.stack([side,arch,hood,y-381.,wiper,torch.minimum(dx-299.,y-346.),torch.minimum(45.-y,dx-221.)]).amax(0)
            protect=smooth((cab(X,Y)+3.6)/7.2)
            valid=smooth((252.-yy)/9.)*smooth((yy-3.)/10.)*smooth((xx-3.)/10.)*smooth((721.-xx)/10.)
            valid=valid*smooth((-cab(xx,yy)-1.)/9.)
            # Extrapolate previously occluded edges in the condition tensor.
            newfloor=235.+14.*torch.tanh((yy-235.)/14.)
            yy=torch.where(yy>235.,newfloor,yy)
            blind=smooth((141.-(xx-362).abs())/21.)
            dist=yy.clamp(max=80.)
            horizon=80.+13.*torch.tanh((dist-80.)/13.)
            ratio=((horizon+10.)/(dist+10.).clamp(min=44.)-1.)*blind
            xx=xx+(xx-362)*ratio*smooth((105.-(xx-362).abs())/49.)
            yy=yy+(horizon-dist)*blind
            yy=torch.where(yy<8.,8.+(8.-yy)*.38,yy)
            # The upper side windows uncover the plane of the existing shopfront.
            # Predict the occluded strip from the nearest floor interval in the same facade.
            margin=(xx-362.).abs()
            top_mask=smooth((margin-208.)/14.)*smooth((52.-yy)/9.)
            ex=torch.minimum((margin-224.)*.8+234.,margin.new_tensor(263.))
            extend_y=(yy+58.).clamp(50.,127.)
            xx=torch.lerp(xx,362.+torch.sign(xx-362.)*ex,top_mask)
            yy=torch.lerp(yy,extend_y,top_mask)
            grid=torch.stack([xx/362.-1.,yy/271.5-1.],-1).unsqueeze(0)
            # A single-scene cross-scale latent controller. Only uses the two native encodings.
            def patch_matrix(z,k,stride,padding):
                b,c,h,w=z.shape
                assert b==1 and c==16
                return F.unfold(F.pad(z,(padding,)*4,mode='replicate'),kernel_size=k,stride=stride)[0].T.contiguous()
            def fit(samples,tgt):
                d=samples.shape[1]
                x=samples.double().cpu()
                y=tgt.double().cpu()
                xm,ym=x.mean(0),y.mean(0)
                x=x-xm
                inv=x.T@x
                lam=.009*inv.diagonal().mean()
                m=torch.linalg.solve(inv+lam*torch.eye(d,dtype=x.dtype),x.T@(y-ym))
                return m.float().to(edit.device),(ym-xm@m).float().to(edit.device)
            def evaluate(samples,model):
                m,b=model
                return samples@m+b
            base=small.float()
            assert base.shape==(1,16,hh//2,ww//2)
            up=fit(patch_matrix(base,3,1,1),patch_matrix(inp,2,2,0))
            down=fit(patch_matrix(inp,4,2,1),base.flatten(2)[0].T)
            coeff=[stamp_cond(tens) for tens in up+down]
            info.update(coeff=coeff,small_sha=stamp_cond(small),samples=hh*ww//4)
            def lift(src):
                h1,w1=src.shape[-2:]
                z=evaluate(patch_matrix(src,3,1,1),up)
                return z.reshape(h1,w1,16,2,2).permute(2,0,3,1,4).reshape(1,16,2*h1,2*w1)
            def collapse(src):
                h1,w1=src.shape[-2:]
                z=evaluate(patch_matrix(src,4,2,1),down)
                return z.T.reshape(1,16,h1//2,w1//2)
            error=inp-collapse(collapse(lift(lift(inp))))
            sub=lift(lift(inp+.24*error.clamp(-1.45,1.45)))
            info.update(roundtrip_error=float(error.square().mean().sqrt().item()))
            fine=F.interpolate(grid.permute(0,3,1,2),size=(hh*4,ww*4),mode='bilinear',align_corners=False).permute(0,2,3,1)
            warped=F.grid_sample(sub,fine,mode='bicubic',padding_mode='border',align_corners=False)
            # The short stripes on the side crossings are parallel to the horizon.
            # Suppress energy along the bar at constant normal coordinate, without
            # averaging across neighbouring bars or over the edge of either crossing.
            ox=(fine[0,:,:,0]+1.)*362.
            oy=(fine[0,:,:,1]+1.)*271.5
            side_depth=smooth((oy-170.)/7.)*smooth((225.-oy)/7.)
            side_dist=((ox-362.).abs()-(.927*oy-31.5)).abs()
            side_bar=side_depth*smooth((12.-side_dist)/5.)
            axis_h=(torch.arange(4*hh,device=edit.device)+.5)/(hh*2.)-1.
            axis_w=(torch.arange(4*ww,device=edit.device)+.5)/(ww*2.)-1.
            hy,hx=torch.meshgrid(axis_h,axis_w,indexing='ij')
            aligned=2.*warped
            for distance in [-5.,-3.,-1.5,1.5,3.,5.]:
                probe=torch.stack([hx+cs*distance/362.,hy+sn*distance/271.5],-1)[None]
                aligned=aligned+F.grid_sample(warped,probe,mode='bicubic',padding_mode='border',align_corners=False)
            aligned=aligned/8.
            warped=torch.lerp(warped,aligned,.87*side_bar[None,None,:,:])
            info.update(aligned_bars=stamp_cond(warped))
            # The compass covers the upper storeys in the original view. On the revealed
            # side, continue the existing recessed bays in perspective at smaller depth scales.
            tower_u=cs*hx*362.+sn*(hy*271.5+57.5)
            tower_v=cs*(hy*271.5+57.5)-sn*hx*362.+214.
            tower_scale=1.+shift*(1.095*tower_u).clamp(0.,206.)
            radius_bay=tower_u/tower_scale
            height_bay=(tower_v+10.)/tower_scale-10.
            # Work in each facade's plane before applying camera roll. The depth
            # coordinate for each bay is corrected for the taper of the verticals.
            ax124=radius_bay+.087*(height_bay-52.)
            ab124=ax124.clamp(min=28.,max=146.)
            # On the original near corner the visible three beams have different
            # slopes; the second beam has almost zero gradient. Infer angular
            # elevation relative to this facade's observed convergence.
            horizon129=35.5
            dx129=ab124.clamp(min=42.)
            phase129=(height_bay-horizon129)*144./dx129+horizon129
            offset129=torch.remainder(phase129-43.8+11.9,23.8)-11.9
            # Follow the same recessed side glazing from the near face, with
            # descending spatial bandwidth as the projected floor interval falls.
            centre124=135.+9.*torch.cos(18.*torch.log(144./dx129))
            row124=horizon129+(43.8+offset129-horizon129)*centre124/144.
            def sample124(x124,y124):
                addr124=torch.stack([x124/362.,y124/271.5-1.],-1)[None]
                return F.grid_sample(sub,addr124,mode='bicubic',padding_mode='border',align_corners=False)
            inner124=sample124(centre124-.087*(row124-52.),row124)
            clear129=smooth((ax124-42.)/84.)[None,None,:,:]
            inner124=torch.lerp(F.avg_pool2d(inner124,7,1,3,count_include_pad=False),inner124,.83*clear129)
            # The return over the sign is front-facing. Avoid both letters and hood.
            fr124=height_bay+22.*torch.ceil((9.-height_bay)/22.).clamp(min=0.)
            front124=sample124((ax124-.087*(fr124-52.)).clamp(147.,216.),fr124)
            return124=smooth((ax124-144.)/4.)
            wall124=torch.lerp(inner124,front124,return124[None,None,:,:])
            haze124=smooth((117.-ax124)/85.)[None,None,:,:]
            sky124=sample124(radius_bay.clamp(2.,36.),69.+.05*height_bay.clamp(-38.,57.))
            # Derive the distant wall from the smaller bays behind NOVA on the same street.
            # Track its own shorter inter-storey period and street boundary.
            rear130=98.+14.*torch.cos((dx129-102.)*.101)
            belt130=35.5+(66.7-35.5+offset129)*rear130/144.
            belt130=belt130+(144.-rear130)*.256
            rearwall130=sample124(rear130-.062*(belt130-65.),belt130)
            # Integrate features along each projected column to reject isolated highlights.
            # A column in the original view already leans slightly inward toward the pavement.
            stack139=rearwall130*2.
            for dy139 in [-8.,-5.5,-3.,-1.4,1.4,3.,5.5,8.]:
                v139=torch.stack([hx-(sn+.094*cs)*dy139/362.,hy+(cs-.094*sn)*dy139/271.5],-1)[None]
                stack139=stack139+F.grid_sample(rearwall130,v139,mode='bilinear',padding_mode='border',align_corners=False)
            rearwall130=torch.lerp(rearwall130,stack139*.1,.72)
            incidence130=smooth((120.-ax124)/18.)[None,None,:,:]
            wall124=torch.lerp(wall124,rearwall130,incidence130)
            info.update(rear130=stamp_cond(rearwall130),near130=stamp_cond(incidence130))
            limit124=smooth((ax124-35.)/18.)*smooth((201.-ax124)/15.)
            existing124=smooth((ax124-108.)/18.)
            roof124=torch.lerp(70.-18.*smooth((ax124-78.)/28.),36.-15.*return124,existing124)
            bay_limit=limit124*smooth((roof124-height_bay)/13.)
            warped=torch.lerp(warped,wall124,bay_limit[None,None,:,:])
            info.update(upper_bays=stamp_cond(bay_limit),side124=stamp_cond(inner124),front124=stamp_cond(front124),corner124=stamp_cond(return124))
            bay_guard=F.avg_pool2d(bay_limit[None,None,:,:],4,4)[0,0]
            valid=torch.maximum(valid,.97*bay_guard)
            # Align the native feature bands longitudinally along the four thin poles.
            # Each support remains at the ground projection from the current source.
            latabs=(ox-362.).abs()
            towards=torch.sign(ox-362.)
            column1=212.45-.17*(oy-165.)
            column2=231.6-.18*(oy-166.)
            member=torch.where(latabs>0.5*(column1+column2),column2,column1)
            radial=latabs-member
            col_gate=smooth((oy-163.)/5.)*smooth((229.-oy)/6.)*smooth((2.25-radial.abs())/1.38)
            # Use fixed-width highlights on the curved lamp hoists for the darkest
            # signal at the centres of the corresponding posts.
            def structural_sample(radius,level):
                address=torch.stack([radius*towards/362.,level/271.5-1.],-1)[None]
                return F.grid_sample(sub,address,mode='bicubic',padding_mode='border',align_corners=False)
            support_metal=structural_sample(208.+.39*radial,156.75+.037*(oy-184.))
            support_base=structural_sample(member+.37*radial,oy)
            support=structural_sample(member+.37*radial-2.1,oy+12.)
            support_end=structural_sample(member+.37*radial+2.1,oy-12.)
            mean_pole=.52*support_base+.24*(support+support_end)
            # Select a broad flat black metal surface well inside the cockpit brow.
            # This is a material average only; no edge, geometry or lettering transfer.
            head143=(hx.abs()<.17)&((hy*271.5+271.5-41.5).abs()<5.3)
            head143=head143.float()[None,None,:,:]
            black143=(sub*head143).sum((2,3),keepdim=True)/head143.sum().clamp(min=1.)
            steel=mean_pole+.57*(black143-mean_pole).clamp(-1.6,1.6)
            info.update(black143=stamp_cond(black143),lamp_count143=int(head143.sum().item()))
            corrected=torch.lerp(warped,steel,col_gate[None,None,:,:])
            info.update(post_registration=stamp_cond(col_gate),metal=stamp_cond(steel))
            warped=corrected
            moved=collapse(collapse(warped))
            # Use the calibrated forward lifting response and its exact transpose in
            # a damped least-squares inverse on the projected thin edges. No VAE changes.
            desired123=warped
            def adj123(values123):
                ht123,wd123=values123.shape[-2]//2,values123.shape[-1]//2
                packed123=values123.reshape(16,ht123,2,wd123,2).permute(1,3,0,2,4).reshape(ht123*wd123,64)
                columns123=(packed123@up[0].T).T.unsqueeze(0)
                # Discard padding terms at the remote border, outside the focus region.
                return F.fold(columns123,(ht123,wd123),kernel_size=3,padding=1)
            def transpose123(y123):
                return adj123(adj123(y123))
            def observe123(x123):
                return lift(lift(x123))
            def dot123(a123,b123):
                return (a123*b123).sum()
            near123=smooth((11.-(yy-222.).abs())/5.)*smooth((203.-(xx-362.).abs())/18.)
            side123=smooth((15.-((xx-362.).abs()-(.927*yy-31.5)).abs())/6.)*smooth((yy-170.)/6.)*smooth((228.-yy)/6.)
            gray123=smooth((6.2-(yy-148.6+.127*(xx-269.)).abs())/3.1)*smooth((23.-(xx-286.).abs())/6.)
            olive123=smooth((6.2-(yy-145.4+.026*(xx-484.)).abs())/3.1)*smooth((23.-(xx-501.).abs())/6.)
            posts123=F.max_pool2d(col_gate[None,None,:,:],4,4)[0,0]
            lines123=torch.maximum(torch.maximum(gray123,olive123),torch.maximum(near123,side123))
            interior123=(torch.maximum(lines123,posts123)*(1.-protect)*valid)[None,None,:,:]
            start123=moved
            def linear123(x123):
                return transpose123(observe123(x123)-null123)
            null123=observe123(torch.zeros_like(inp))
            residual123=transpose123(desired123-observe123(start123))*interior123
            direction123=residual123
            energy123=dot123(residual123,residual123)
            correction123=torch.zeros_like(inp)
            residual_log123=[float(energy123.item())]
            for j123 in range(7):
                applied123=interior123*linear123(interior123*direction123)+2.4*direction123
                step123=energy123/dot123(direction123,applied123).clamp(min=1.e-10)
                correction123=correction123+step123*direction123
                residual123=residual123-step123*applied123
                latest123=dot123(residual123,residual123)
                direction123=residual123+(latest123/energy123.clamp(min=1.e-10))*direction123
                energy123=latest123
                residual_log123.append(float(energy123.item()))
            moved=start123+.89*interior123*correction123.clamp(-.85,.85)
            info.update(road_fit=stamp_cond(moved),road_iteration=residual_log123)
            # Estimate the error of registration on known latent targets.
            # A compact virtual sensor applies the inverse transform, then
            # reprojects into the known frame. Learn only the missing residual.
            def synth(z,sign,factor):
                fx=(hx*362.)
                fy=(hy*271.5)
                ax=(cs*fx+sign*sn*fy)/factor
                ay=(cs*fy-sign*sn*fx)/factor
                address=torch.stack([ax/362.,ay/271.5],-1)[None]
                lifted=lift(lift(z))
                warped_features=F.grid_sample(lifted,address,mode='bicubic',padding_mode='border',align_corners=False)
                return collapse(collapse(warped_features))
            # Inverse followed by a forward sensor view, no rendered pixels.
            simulated=synth(synth(inp,-1.,1./1.34),1.,1.34)
            rows=patch_matrix(simulated,3,1,1)
            interior=(X>38.)&(X<686.)&(Y>38.)&(Y<505.)
            keep=interior.flatten()
            loss_projection=fit(rows[keep],(inp-simulated).flatten(2)[0].T[keep])
            correction=evaluate(patch_matrix(moved,3,1,1),loss_projection).T.reshape_as(moved)
            region=valid*(1.-protect)
            restored=moved+.51*region[None,None,:,:]*correction.clamp(-.6,.6)
            info.update(inverse_projection=stamp_cond(simulated),corrector=[stamp_cond(tens) for tens in loss_projection],
                        correction_rms=float((restored-moved).square().mean().sqrt().item()))
            moved=restored
            # Change the attitude display only, in the lifted feature lattice.
            # Keep the display casing and compass in the camera frame.
            Yf,Xf=torch.meshgrid((torch.arange(4*hh,device=edit.device)+.5)*543/(4*hh),
                                 (torch.arange(4*ww,device=edit.device)+.5)*724/(4*ww),indexing='ij')
            def fetch_features(xf,yf):
                address=torch.stack([xf/362.-1.,yf/271.5-1.],-1)[None]
                return F.grid_sample(sub,address,mode='bicubic',padding_mode='border',align_corners=False)
            hor_x=Xf-329.
            hor_y=Yf-461.5
            # The fixed aircraft symbol lies in front of an independently rotating sky/ground display.
            # Build the background on the native feature lattice with the mark occluded,
            # using nearby samples of the original two fields at the same bearing.
            dx=(cs*hor_x+sn*hor_y).clamp(-37.,37.)
            dy=(cs*hor_y-sn*hor_x).clamp(-33.,32.)
            # Preserve the local index marks and the shape of the attitude window.
            # Use only the sky/ground pattern behind the fixed aircraft symbol.
            dial_extent=(hor_x.square()+(hor_y*1.38).square()).sqrt()
            rim_below=smooth((hor_y+19.)/9.)
            extent166=39.6+6.6*smooth((27.-hor_x.abs())/9.)
            plate_gate=torch.maximum(smooth((extent166-dial_extent)/4.),rim_below)
            info.update(plate166=stamp_cond(plate_gate))
            aperture=smooth((42.2-hor_x.abs())/2.1)*smooth((35.1-hor_y.abs())/2.2)*plate_gate
            turned=fetch_features(329.+dx,461.5+dy)
            field_x=329.+torch.sign(dx)*(26.+.11*dx.abs())
            blue_field=fetch_features(field_x,451.+.20*dy)
            soil_field=fetch_features(field_x,473.+.18*dy)
            dial_sky_ground=torch.lerp(blue_field,soil_field,smooth((dy+.65)/1.4)[None,None,:,:])
            clear_symbol=smooth((8.4-dy.abs())/3.4)*smooth((dx.abs()-6.)/3.5)
            visible=torch.lerp(turned,dial_sky_ground,clear_symbol[None,None,:,:])
            bar=torch.minimum(3.22-(hor_y-.65).abs(),torch.minimum(hor_x.abs()-10.5,36.6-hor_x.abs()))
            hook=torch.minimum(3.2-(hor_x.abs()-13.1).abs(),4.25-(hor_y-2.6).abs())
            block=torch.minimum(3.5-hor_x.abs(),3.45-(hor_y-.55).abs())
            fixed_index=smooth((torch.maximum(block,torch.maximum(bar,hook))+.67)/1.24)
            # Segregate the stationary bank index on the bezel from the moving ladder.
            fixed167=smooth((6.2-hor_x.abs())/2.)*smooth((-hor_y-29.3)/2.3)
            in167=smooth((6.2-dx.abs())/2.)*smooth((-dy-29.)/1.8)
            visible=torch.lerp(visible,blue_field,in167[None,None,:,:])
            fixed_index=torch.maximum(fixed_index,fixed167)
            info.update(stationary167=stamp_cond(fixed167),sky167=stamp_cond(in167))
            dial_move=aperture*(1.-fixed_index)
            revised=collapse(collapse(torch.lerp(sub,visible,dial_move[None,None,:,:])))
            # Native-scale residual of a fixed wing over two changing fields.
            # Retain calibrated high-frequency detail on the unrotated symbols.
            preserve_index=F.max_pool2d(fixed_index[None,None,:,:],4,4)
            recovered=collapse(collapse(sub))
            restored_index=(inp-recovered).clamp(-1.1,1.1)
            revised=revised+.92*preserve_index*restored_index
            # Use the calibrated forward lifting response and its exact transpose in
            # a damped least-squares inverse on the instrument face. No VAE changes.
            desired120=torch.lerp(sub,visible,dial_move[None,None,:,:])
            def adj120(values120):
                ht120,wd120=values120.shape[-2]//2,values120.shape[-1]//2
                packed120=values120.reshape(16,ht120,2,wd120,2).permute(1,3,0,2,4).reshape(ht120*wd120,64)
                columns120=(packed120@up[0].T).T.unsqueeze(0)
                # Discard padding terms at the remote border, outside the display.
                return F.fold(columns120,(ht120,wd120),kernel_size=3,padding=1)
            def transpose120(y120):
                return adj120(adj120(y120))
            def observe120(x120):
                return lift(lift(x120))
            def dot120(a120,b120):
                return (a120*b120).sum()
            interior120=F.avg_pool2d(aperture[None,None,:,:],4,4)
            start120=revised
            def linear120(x120):
                return transpose120(observe120(x120)-null120)
            null120=observe120(torch.zeros_like(inp))
            residual120=transpose120(desired120-observe120(start120))*interior120
            direction120=residual120
            energy120=dot120(residual120,residual120)
            correction120=torch.zeros_like(inp)
            residual_log120=[float(energy120.item())]
            for j120 in range(7):
                applied120=interior120*linear120(interior120*direction120)+2.4*direction120
                step120=energy120/dot120(direction120,applied120).clamp(min=1.e-10)
                correction120=correction120+step120*direction120
                residual120=residual120-step120*applied120
                latest120=dot120(residual120,residual120)
                direction120=residual120+(latest120/energy120.clamp(min=1.e-10))*direction120
                energy120=latest120
                residual_log120.append(float(energy120.item()))
            revised=start120+.89*interior120*correction120.clamp(-.85,.85)
            info.update(display_fit=stamp_cond(revised),display_iteration=residual_log120)
            att_gain=F.max_pool2d(aperture[None,None,:,:],4,4)[0,0]
            att_gain=att_gain*smooth((43.-(X-329.).abs())/2.6)
            info.update(fixed_index=stamp_cond(preserve_index),plane_change=stamp_cond(revised))
            # Preserve the native 0 and degree pair together, adding a full
            # two-column support for the tens from the other physical gauge.
            dx_out=X*1280./724.
            dy_out=Y*960./543.-896.
            guide=inp.clone()
            guide[:,:,110:114,75:77]=phase_latent[:,:,149:153,158:160].float()
            vertical=smooth((19.-dy_out.abs())/8.)*smooth((dy_out+14.)/8.)
            digits_gain=vertical*((dx_out-620.).abs()<21.).float()
            info.update(phase_hash=stamp_cond(phase_latent),bank_guide=stamp_cond(guide))
            mask=torch.maximum(att_gain,digits_gain)[None,None,:,:]
            inp=torch.lerp(torch.lerp(inp,revised,att_gain[None,None,:,:]),guide,digits_gain[None,None,:,:])
            info.update(instruments=stamp_cond(inp),mask=stamp_cond(mask))
            # Mean light neutral features from the interior of pale original lettering.
            # Stay within the four-times lifted native reference feature map.
            strokes=((Xf-254.65-.068*(Yf-333.)).abs()<1.35)&(Yf>323.)&(Yf<343.)
            sample=strokes.float()[None,None,:,:]
            cream=(sub*sample).sum((2,3),keepdim=True)/sample.sum().clamp(min=1.)
            texture=cream.expand(1,16,32,32).contiguous()
            bright=collapse(collapse(texture))[:,:,2:-2,2:-2].mean((2,3),keepdim=True)
            cloud_x=(X-362.).clamp(min=0.,max=260.)
            spread=4.6+.040*cloud_x
            delta=Y-214.-.713*(X-362.)
            fog_start=smooth((X-372.)/22.)
            info.update(bright=stamp_cond(bright),bright_norm=float(bright.norm().item()),strokes=int(sample.sum().item()))
            hardware=smooth((cab(X,Y)+2.8)/5.)*smooth((Y-304.)/10.)*smooth((388.-Y)/7.)*smooth(((X-362.).abs()-161.)/15.)
            mask=torch.maximum(mask,hardware[None,None,:,:])
            # Native source features only on the interior side of the windscreen rim.
            # The last exposed row uses the projected road, so none of the truss is reinstated.
            lip=smooth((Y-378.5)/2.)*smooth((389.-Y)/3.)
            floor_cut=smooth((Yf-377.98)/1.55)
            seam=collapse(collapse(torch.lerp(warped,sub,floor_cut[None,None,:,:])))
            seam_zone=smooth((Y-375.1)/2.)*smooth((384.-Y)/2.4)*smooth((190.-(X-362.).abs())/20.)
            moved=torch.lerp(moved,seam,seam_zone[None,None,:,:])
            mask=torch.maximum(mask,lip[None,None,:,:])
            info.update(sill=stamp_cond(seam),sill_lock=stamp_cond(lip))
            center=torch.exp(-.5*(((u+1.)/47.)**2+((v-208.)/46.)**2))
            trail=smooth((X-342.)/42.)*smooth((27.+.025*(X-362.)-(Y-210.-.675*(X-362.)).abs())/17.)
            center=torch.maximum(center,trail)
            far=smooth((12.-(yy-151.5).abs())/8.)*smooth((145.-(xx-362.).abs())/20.)
            near=smooth((15.-(yy-222.).abs())/8.)*smooth((205.-(xx-362.).abs())/20.)
            cross=torch.maximum(far,near)
            center=center*(1.-.82*cross*smooth((u.abs()-25.)/23.))
            guard=valid*(1.-protect)*smooth((.75-center)/.58)
            lane_lock=valid*(1.-protect)*cross*smooth((u.abs()+.8*(v-234.).clamp(min=0)-29.)/24.)
            # Extend the plane constraint to both existing side crossings below the tracks.
            # Keep the direction set by the road projection, even through the corner.
            dist_side=((xx-362.).abs()-(.927*yy-31.5)).abs()
            side_cross=smooth((19.-dist_side)/6.)*smooth((yy-170.)/9.)*smooth((228.-yy)/5.)
            side_cross=valid*(1.-protect)*side_cross
            lane_lock=torch.maximum(lane_lock,(.33-.25*smooth((320.-xx)/20.))*side_cross*(1.-trail.clamp(0.,1.)))
            support1=212.45-.17*(yy-165.)
            support2=231.6-.18*(yy-166.)
            axis_distance=torch.minimum(((xx-362.).abs()-support1).abs(),((xx-362.).abs()-support2).abs())
            y_limit=smooth((yy-161.)/8.)*smooth((230.-yy)/7.)
            support_gate=smooth((6.1-axis_distance)/3.)*y_limit*(1.-protect)
            lane_lock=torch.maximum(lane_lock,.84*support_gate)
            info.update(post_lock=stamp_cond(support_gate))
            # The black posts in front of the white vehicles follow the same projected
            # support axis as the segment below the windshield pillar.
            visible_mast=smooth((yy-161.)/4.)*smooth((232.-yy)/5.)*smooth((6.7-axis_distance)/3.5)
            # The rightmost low barrier stays between the road markings and the van.
            low_barrier=smooth((16.-(xx-552.).abs())/6.)*smooth((17.-(yy-189.).abs())/7.)
            lamp_detail=torch.maximum(visible_mast,low_barrier)*(1.-protect)
            info.update(visible_mast=stamp_cond(visible_mast),low_barrier=stamp_cond(low_barrier))
            target=moved
            gate=(.60+.36*valid)*(1.-.57*center)
            assert gate.shape==(hh,ww)
            moved=moved*gate.reshape(1,1,hh,ww)
            assert moved.shape==inp.shape==target.shape==(1,16,hh,ww)
            # Low confidence regions omit the old overhead walkway entirely.

            low=F.avg_pool2d(moved,3,stride=1,padding=1,count_include_pad=False)
            return torch.lerp(.83*moved+.13*low,inp,protect[None,None,:,:]).reshape_as(edit).to(edit.dtype),protect[None,None,:,:],guard[None,None,:,:],target,lane_lock[None,None,:,:],inp,mask,bright,spread,delta,fog_start,lamp_detail[None,None,:,:],(bay_guard*(1.-protect))[None,None,:,:]
        def stamp_cond(x):
            return sha(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        tt=time.monotonic()
        old_condition=stamp_cond(edit)
        edit,rig,guard,projected,lane_lock,lettering,bank_mask,bright,spread,delta,fog_start,lamp_detail,glass125=reposition(edit)
        confidence=torch.maximum(confidence,bank_mask)
        reference_hash=stamp_cond(lettering)
        new_condition=stamp_cond(edit)
        transform_cost=time.monotonic()-tt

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
        late_condition=(14, "Turn the entire scene into a sharp, unretouched color photograph shot through the cockpit windshield of a real helicopter, 1280×960. Worn black painted metal with sunlit scratches, physical dials behind glass, seams and creases in the pilot's brown leather glove. The camera, wipers and cockpit remain fixed relative to each other. The helicopter flew forward at constant altitude, heading and pitch over the EAST / 07 skybridge, which remains intact connecting the same buildings behind the aircraft. The whole real city seen through front and side windows now tilts clockwise twenty degrees as one. The craft banks left twenty degrees. BANK 20° glows on the attitude display. The nearest façades, vehicles and straight parallel zebra crossings have shifted more than the distant avenue as we approach the intersection. In the upper right of the windshield, the office tower above NOVA has a straight continuous corner. Thin horizontal spandrels meet at the corner at each floor, narrow vertical aluminum mullions line up from top to bottom. Tall recessed panels of smoked blue-grey glass on the right reflect a continuous band of sky. Clear aluminium window frames span each floor. The offices are unlit. Small roadside trees rooted only on the sidewalks by the traffic lights, sunlight filtering through the leaves onto the pavement. Coarse-grained charcoal asphalt with subtle tyre wear, aggregate stones and fine cracks in the empty space between painted crossings. Three tanks in the original formation with dirt on heavy steel tracks and cast armour. One rocket fired from the right side after crossing has just hit the middle sand-colored tank. Freeze the moment 0.3 seconds after impact. A vivid fireball at dead center of the windshield throws orange light on the vehicle and asphalt. A continuous turbulent trail of white smoke reaches from the right edge of the windshield to the impact, leaving landmarks clearly visible. No graphics, added captions or drawn lines.")
        torch.cuda.synchronize(0)
        text_clock=time.monotonic()
        texture_condition=encode(text,proc,late_condition[1])
        torch.cuda.synchronize(0)
        text_cost=time.monotonic()-text_clock
        # Process the exact same prompt outside the MLLM to identify its visual token span.
        def without_patch_tokens(p,caption,stage):
            tick_aux=time.monotonic()
            before=stamp_cond(p)
            aux=proc(text=[tpl.format('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption)],images=[resize(im,384)],padding=True,return_tensors='pt')
            ids=aux['input_ids'][aux['attention_mask'].bool()][64:]
            tokens,sizes=torch.unique_consecutive(ids,return_counts=True)
            longest=int(sizes.argmax())
            size=int(sizes[longest])
            first=int(sizes[:longest].sum())
            use=(ids.numel()==p.shape[1] and 64<=size<=p.shape[1]-32)
            if use:
                p=torch.cat([p[:,:first],p[:,first+size:]],dim=1).contiguous()
            interventions.append(dict(kind='text_condition',region='MLLM image span',step=stage,phase='before_forward',before=before,after=stamp_cond(p),seconds=time.monotonic()-tick_aux,tokens=int(ids.numel()),start=first,removed=size if use else 0,token_id=int(tokens[longest])))
            return p
        alternate_neg115=without_patch_tokens(neg,j['negative_prompt'],late_condition[0]+1)
        texture_condition=without_patch_tokens(texture_condition,late_condition[1],late_condition[0]+1)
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
        def forward(p):
            return model_fn_qwen_image(dit=net,latents=z,edit_latents=[edit],prompt_emb=p,prompt_emb_mask=torch.ones(p.shape[:2],device='cuda',dtype=torch.long),timestep=t,zero_cond_t=True,height=960,width=1280,progress_id=n,num_inference_steps=28)
        event('denoise',devices=dev,**native.usage())
        times=[]
        for n,t0 in enumerate(scheduler.timesteps):
            t=t0.unsqueeze(0).to(device='cuda',dtype=DT)
            for i in dev:torch.cuda.synchronize(i)
            tick=time.monotonic()
            if n==late_condition[0]:
                started_switch=time.monotonic()
                initial=stamp_cond(pos)
                pos=texture_condition
                interventions.append(dict(kind='text_condition',region='global',step=n+1,phase='before_forward',seconds=time.monotonic()-started_switch,encode_seconds=text_cost,before=initial,after=stamp_cond(pos),caption=late_condition[1],shape=list(pos.shape)))
            photo118=n>late_condition[0] and n<=25 and n%2==1
            if n==late_condition[0]:
                tick118=time.monotonic()
                old_neg118=stamp_cond(neg)
                neg=alternate_neg115
                interventions.append(dict(kind='text_condition',region='visual span removed during material interval',step=n+1,phase='before_forward',before=old_neg118,after=stamp_cond(neg),seconds=time.monotonic()-tick118))
            if photo118:
                tick118=time.monotonic()
                saved118=edit
                edit=torch.nn.functional.avg_pool2d(small.float(),(15,20),(15,20)).to(DT).contiguous()
                neg=texture_condition
                interventions.append(dict(kind='image_condition',region='only first forward, leaves, glass and asphalt',step=n+1,phase='before_forward',before=stamp_cond(saved118),after=stamp_cond(edit),shape=list(edit.shape),caption=late_condition[1],positive=stamp_cond(pos),second=stamp_cond(neg),seconds=time.monotonic()-tick118))
                def surface158(block158):
                    def modify158(module158,args158,out158):
                        started158=time.monotonic()
                        items158=list(out158) if type(out158) in (list,tuple) else [out158]
                        for idx158,h158 in enumerate(items158):
                            if not torch.is_tensor(h158) or h158.ndim!=3 or h158.shape[0]!=1 or h158.shape[1]!=4804:
                                continue
                            # There are 60 x 80 generated tokens and four pooled edit tokens.
                            # Select interior surfaces only. Maintain token magnitude, vary local contrast.
                            area158=torch.nn.functional.avg_pool2d(field*glass125,2,2).reshape(-1).to(h158.device)
                            sel158=torch.nonzero(area158>.12).flatten()
                            sel158=sel158[(sel158>=80)&(sel158<4720)&(sel158%80>0)&(sel158%80<79)]
                            if not sel158.numel():
                                continue
                            orig158=h158[0].index_select(0,sel158)
                            avg158=torch.zeros_like(orig158,dtype=torch.float32)
                            for dir158 in [-1,1,-80,80]:
                                avg158.add_(h158[0].index_select(0,sel158+dir158).float(),alpha=.25)
                            linear158=orig158.float()
                            centered158=linear158-avg158
                            spread158=.115*area158[sel158,None]
                            enhanced158=linear158+spread158*centered158
                            relative158=linear158.norm(dim=-1,keepdim=True)/enhanced158.norm(dim=-1,keepdim=True).clamp_min(1.e-5)
                            chosen158=(enhanced158*relative158).to(h158.dtype)
                            updated158=h158.clone()
                            updated158[0].index_copy_(0,sel158,chosen158)
                            items158[idx158]=updated158
                            interventions.append(dict(kind='activation',step=n+1,phase='first_forward',block=block158,region='contrast at upper window panels only',before=stamp_cond(orig158),after=stamp_cond(chosen158),ids=stamp_cond(sel158),shape=list(h158.shape),count=int(sel158.numel()),gain=.115,seconds=time.monotonic()-started158))
                            break
                        if type(out158)==tuple:
                            return tuple(items158)
                        if type(out158)==list:
                            return items158
                        return items158[0]
                    return modify158
                handles158=[]
                try:
                    for layer158 in [14,27,40]:
                        handles158.append(group[layer158].register_forward_hook(surface158(layer158)))
                    p=forward(pos)
                finally:
                    for handle158 in handles158:
                        handle158.remove()
                edit=saved118
            else:
                if n>=late_condition[0]:
                    neg=alternate_neg115
                p=forward(pos)
            if n==0:
                for i in dev:torch.cuda.synchronize(i)
                first=time.monotonic()-tick
                event('first',seconds=first,seed=1216,noise=NOISE)
            if neg is not None:
                q=forward(neg)
                begun=time.monotonic()
                before=stamp_cond(p)
                if n==0:
                    gy,gx=torch.meshgrid((torch.arange(120,device=p.device)+.5)*543/120,
                                         (torch.arange(160,device=p.device)+.5)*724/160,indexing='ij')
                    cityx=(gx-362.)*.93969262+(gy-214.)*.34202014
                    cityy=(gy-214.)*.93969262-(gx-362.)*.34202014+214.
                    u0=cityx.abs()
                    depth0=torch.maximum(cityy+10.,(1.095*u0).clamp(max=206.))
                    depth0=torch.lerp(depth0,cityy+10.,((cityy-152.)/32.).clamp(0.,1.))
                    lateral=u0/(1.+.00153*depth0.clamp(min=0.))
                    level=(cityy+10.)/(1.+.00153*depth0.clamp(min=0.))-10.
                    def tr114(y114):
                        h114=y114.clamp(0.,1.)
                        return h114*h114*(3.-2.*h114)
                    crowns114=tr114((18.-(lateral-1.07*level).abs())/10.)
                    corridor114=tr114((level-64.)/13.)*tr114((136.-level)/13.)*tr114((134.-lateral)/9.)
                    lights114=tr114((9.-(level-108.).abs())/4.)*tr114((121.-lateral)/12.)
                    leaves114=crowns114*corridor114*(1.-lights114)
                    # Mid-street asphalt inside the four crossings, well outside the tank and its plume.
                    pavement114=tr114((level-173.)/9.)*tr114((218.-level)/10.)*tr114((.927*level-50.-lateral)/15.)
                    centre114=tr114((69.-u0)/19.)*tr114((57.-(cityy-213.).abs())/14.)
                    cloud114=tr114((gx-360.)/28.)*tr114((31.-(gy-211.-.675*(gx-362.)).abs())/14.)
                    pavement114=pavement114*(1.-centre114)*(1.-cloud114)
                    # Original sign bays and lamp supports are excluded from the glass band.
                    glass118=tr114((lateral-1.1*level-17.)/18.)*tr114((lateral-65.)/25.)*tr114((150.-level)/15.)
                    signs118=tr114((lateral-129.)/14.)*tr114((level-23.)/8.)*tr114((129.-level)/10.)
                    glass118=glass118*(1.-signs118)
                    band=torch.maximum(torch.maximum(leaves114,.83*pavement114),.84*glass118)
                    field=band[None,None,:,:]*(1.-rig)*(1.-confidence)*(1.-lane_lock)
                    field=field.square()*(3.-2.*field)
                # All three directions belong to the same trajectory. On each step one
                # of the two guidance residuals is transported from its immediate neighbour.
                if 14<=n<=26:
                    current118=q if photo118 else p
                    if n>14:
                        drift118=(current118.float()-last118.float()).square().mean(1,keepdim=True)
                        drift118=torch.nn.functional.avg_pool2d(drift118,3,1,1,count_include_pad=False)
                        trust118=(1.+8.*drift118).reciprocal()
                    else:
                        trust118=torch.zeros_like(field)
                        fine118=torch.zeros_like(p,dtype=torch.float)
                    if photo118:
                        fine118=p.float()-q.float()
                        edge118=trust118*contrast118
                        material118=fine118
                    else:
                        contrast118=(j['cfg_scale']-1.)*(p.float()-q.float())
                        edge118=contrast118
                        material118=trust118*fine118
                    low118=torch.nn.functional.avg_pool2d(material118,9,1,4,count_include_pad=False)
                    detail118=material118-.57*low118
                    gain118=1.32*min(1.,(n-14.)/3.,(28.-n)/4.)
                    # Distinguish surface variation from smooth scene changes in
                    # the present latent estimate. Single-pass ridge regression.
                    start179=time.monotonic()
                    estimate179=z.float()-float(t0.item())*.001*current118.float()
                    blur179=torch.nn.functional.avg_pool2d(estimate179,5,1,2,count_include_pad=False)
                    active179=(field*(gy<379.).float()).clamp(0.,1.)
                    mean179=(blur179*active179).sum((2,3),keepdim=True)/active179.sum().clamp(min=1.)
                    low179=((blur179-mean179)*active179).reshape(16,-1)
                    high179=((estimate179-blur179)*active179).reshape(16,-1)
                    cov179=high179@high179.T
                    slow179=low179@low179.T
                    ridge179=.075*cov179.trace()/16.+.1
                    regular179=cov179+2.25*slow179+ridge179*torch.eye(16,device=z.device,dtype=torch.float32)
                    fit179=torch.linalg.solve(regular179,cov179).T
                    target179=detail118.reshape(16,-1)
                    surface179=(fit179@target179).reshape_as(detail118)
                    # Keep the direction estimate across all three materials, but only
                    # apply it inside the nearest glass facing the avenue on the right.
                    px182=gx*1280./724.
                    py182=gy*960./543.
                    slab182=px182+.48*py182
                    inner182=tr114((slab182-1056.)/18.)*tr114((1165.-slab182)/23.)
                    inner182=inner182*tr114((py182-83.)/14.)*tr114((234.-py182)/20.)
                    path179=.95*active179*inner182[None,None,:,:]*gain118*surface179
                    prior179=field*gain118*detail118
                    accent118=prior179+path179
                    interventions.append(dict(kind='guidance',region='texture vs slow latent covariance: exterior fields',step=n+1,before=stamp_cond(prior179),after=stamp_cond(accent118),mask=stamp_cond(active179),model=stamp_cond(fit179),trace=float(fit179.trace().item()),change=float(path179.norm().item()),base=float(prior179.norm().item()),seconds=time.monotonic()-start179))
                    scale118=accent118.square().mean(1,keepdim=True).sqrt()
                    last118=current118
                    p=(current118.float()+edge118+accent118*(.79/scale118.clamp(min=.79))).to(DT)
                    interventions.append(dict(kind='guidance',region='adjacent velocity contrast and local surface terms',step=n+1,seconds=time.monotonic()-begun,before=before,anchor=stamp_cond(q),after=stamp_cond(p),mask=stamp_cond(field),factor=gain118,contrast=stamp_cond(contrast118),appearance=stamp_cond(fine118),trust=stamp_cond(trust118),decay=float(trust118.mean().item())))
                else:
                    p=q+j['cfg_scale']*(p-q)
                    interventions.append(dict(kind='guidance',region='native global',step=n+1,seconds=time.monotonic()-begun,before=before,anchor=stamp_cond(q),after=stamp_cond(p),factor=j['cfg_scale']))
            z=scheduler.step(p,t0,z)
            if n<20:
                begun=time.monotonic()
                before=stamp_cond(z)
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                estimate=z.float()-sigma*p.float()
                alpha=.46 if n<10 else .46*(20.-n)/10.
                z=(z.float()+(1.-sigma)*alpha*rig*(lettering-estimate)).to(DT)
                after=stamp_cond(z)
                interventions.append(dict(kind='latent',region='cockpit',step=n+1,seconds=time.monotonic()-begun,before=before,after=after,alpha=alpha,sigma=sigma))
            if n in (24,25,26):
                begun=time.monotonic()
                before=stamp_cond(z)
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                alpha=(.42,.66,.94)[n-24]
                estimate=z.float()-sigma*p.float()
                z=(z.float()+(1.-sigma)*alpha*confidence*(lettering-estimate)).to(DT)
                after=stamp_cond(z)
                interventions.append(dict(kind='latent',step=n+1,seconds=time.monotonic()-begun,before=before,after=after,alpha=alpha,sigma=sigma))
            if n<11:
                begun=time.monotonic()
                before=stamp_cond(z)
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                estimate=z.float()-sigma*p.float()
                alpha=.39 if n<6 else .39*(11.-n)/5.
                z=(z.float()+(1.-sigma)*alpha*guard*(projected-estimate)).to(DT)
                after=stamp_cond(z)
                interventions.append(dict(kind='latent',region='street planes',step=n+1,seconds=time.monotonic()-begun,before=before,after=after,alpha=alpha,sigma=sigma))
            if 11<=n<20:
                begun=time.monotonic()
                before=stamp_cond(z)
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                estimate=z.float()-sigma*p.float()
                alpha=.26 if n<16 else .15
                z=(z.float()+(1.-sigma)*alpha*lane_lock*(projected-estimate)).to(DT)
                interventions.append(dict(kind='latent',region='crosswalk planes',step=n+1,seconds=time.monotonic()-begun,before=before,after=stamp_cond(z),alpha=alpha))
            if n==6:
                begun=time.monotonic()
                before=stamp_cond(edit)
                edit=lettering.to(DT).contiguous()
                interventions.append(dict(kind='image_condition',region='all',step=n+1,seconds=time.monotonic()-begun,before=before,after=stamp_cond(edit),source='native matched source encoding'))

            if 1<=n<13:
                begun=time.monotonic()
                before=stamp_cond(z)
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                estimate=z.float()-sigma*p.float()
                if n==1:
                    eddies=torch.nn.functional.avg_pool2d(z[:,:1].float(),3,1,1)*2.5
                    width=spread*(1.+.32*eddies.clamp(-1.,1.))
                    haze=fog_start*(1.-rig)*torch.exp(-.5*((delta+3.3*eddies)/width).square())
                alpha=.23 if n<7 else .23*(13.-n)/6.
                z=(z.float()+(1.-sigma)*alpha*haze*(bright-estimate)).to(DT)
                interventions.append(dict(kind='latent',region='vapour',step=n+1,seconds=time.monotonic()-begun,before=before,after=stamp_cond(z),alpha=alpha,mask=stamp_cond(haze)))

            if 16<=n<27:
                begun=time.monotonic()
                before=stamp_cond(z)
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                estimate=z.float()-sigma*p.float()
                alpha=.36 if n<23 else .48
                z=(z.float()+(1.-sigma)*alpha*lamp_detail*(projected-estimate)).to(DT)
                interventions.append(dict(kind='latent',region='signal supports and adjacent barrier',step=n+1,seconds=time.monotonic()-begun,before=before,after=stamp_cond(z),alpha=alpha,mask=stamp_cond(lamp_detail)))
            if 16<=n<25:
                tick110=time.monotonic()
                before110=stamp_cond(z)
                sigma110=float(scheduler.timesteps[n+1].item())*.001
                estimate110=z.float()-sigma110*p.float()
                if n==16:
                    yg110,xg110=torch.meshgrid((torch.arange(120,device=z.device)+.5)*543/120,
                                               (torch.arange(160,device=z.device)+.5)*724/160,indexing='ij')
                    dx110=(xg110-362.)*.93969262+(yg110-214.)*.34202014
                    dy110=(yg110-214.)*.93969262-(xg110-362.)*.34202014
                    def edge110(x):
                        v=x.clamp(0.,1.)
                        return v*v*(3.-2.*v)
                    # Keep the band of dark wheels under the burning upper hull.
                    wheels110=edge110((45.-(dx110+1.).abs())/8.)*edge110((dy110-9.)/11.)*edge110((45.-dy110)/7.)
                strength110=.121*min(1.,(25.-n)/3.)
                # A mean over the inside of the lower hull leaves all detail modes to the denoiser.
                origin121=wheels110[None,None,:,:]
                mean121=((projected-estimate110)*origin121).sum((2,3),keepdim=True)/origin121.sum().clamp(min=1.)
                # Localize excess flame response on the wheel contacts using only the current
                # estimate vs. the projected immutable source. Do not transfer the fire patch.
                core168=edge110((17.-(dx110+7.).abs())/6.)*edge110((13.-(dy110-1.).abs())/6.)
                core168=core168[None,None,:,:]
                flame168=((estimate110-projected)*core168).sum((2,3),keepdim=True)/core168.sum().clamp(min=1.)
                norm168=flame168.square().sum(1,keepdim=True).clamp(min=.5)
                tint168=((estimate110-projected)*flame168).sum(1,keepdim=True)/norm168
                band168=edge110((51.-(dx110+3.).abs())/10.)*edge110((dy110-22.)/8.)*edge110((49.-dy110)/8.)
                excess168=(tint168-.24).clamp(0.,.58)*band168[None,None,:,:]
                gate168=.30*min(1.,max(0.,(n-17.)/3.),(25.-n)/2.)
                change110=strength110*origin121*mean121-gate168*excess168*flame168
                z=(z.float()+(1.-sigma110)*change110).to(DT)
                interventions.append(dict(kind='latent',region='lower hull mean',step=n+1,seconds=time.monotonic()-tick110,before=before110,after=stamp_cond(z),wheel=strength110,flame=stamp_cond(flame168),contact=stamp_cond(excess168),gate=gate168,peak=float(excess168.max().item()),delta=stamp_cond(change110)))
            if 19<=n<27:
                start152=time.monotonic()
                before152=stamp_cond(z)
                if n==19:
                    y152,x152=torch.meshgrid((torch.arange(120,device=z.device)+.5)*8.,
                                            (torch.arange(160,device=z.device)+.5)*8.,indexing='ij')
                    def sample152(cx152,cy152,w152,h152):
                        roi152=((x152-cx152).abs()<w152)&((y152-cy152).abs()<h152)
                        return lettering[:,:,roi152].float().mean(-1)[:,:,None,None]
                    # Derive hue from this run's cockpit display. Remove its intensity component.
                    dark152=sample152(615.,74.,90.,12.)
                    pale152=sample152(620.,291.,39.,11.)
                    axis152=pale152-dark152
                    target152=sample152(445.,269.,17.,7.)
                    blue152=sample152(544.,777.,14.,11.)-target152
                    chroma152=blue152-axis152*(axis152*blue152).sum()/axis152.square().sum().clamp(min=1.e-6)
                    chroma152=chroma152/chroma152.norm().clamp(min=1.e-6)
                    dist152=y152-278.-.201*(x152-445.)
                    span152=((x152-439.)/12.).clamp(0.,1.)*((527.-x152)/11.).clamp(0.,1.)
                    focus152=(span152*torch.exp(-.5*(dist152/4.9).square()))[None,None,:,:]
                sigma152=float(scheduler.timesteps[n+1].item())*.001
                estimate152=z.float()-sigma152*p.float()
                error152=((estimate152-target152)*chroma152).sum(dim=1,keepdim=True)
                shift152=error152.clamp(0.,1.3)*chroma152*focus152
                z=(z.float()-(1.-sigma152)*.153*shift152).to(DT)
                interventions.append(dict(kind='latent',region='neutral cast steel hue',step=n+1,seconds=time.monotonic()-start152,before=before152,after=stamp_cond(z),mask=stamp_cond(focus152),basis=stamp_cond(chroma152),delta=stamp_cond(shift152),peak=float(shift152.norm(dim=1).amax().item())))
            if 21<=n<=26:
                started=time.monotonic()
                before=stamp_cond(z)
                sigma=float(scheduler.timesteps[n+1].item())/1000.
                if n==21:
                    yy0,xx0=torch.meshgrid((torch.arange(120,device=z.device)+.5)*543/120,
                                           (torch.arange(160,device=z.device)+.5)*724/160,indexing='ij')
                    # Learn a native response from shadowed and sunlit regions of the same asphalt.
                    def ground(x,y,a,b):
                        m=((xx0-x).abs()<a)&((yy0-y).abs()<b)
                        return lettering[:,:,m].mean(-1)[:,:,None,None]
                    dark=ground(298.,196.,35.,11.)
                    pale=ground(451.,194.,24.,14.)
                    warm=ground(359.,80.,28.,11.)
                    response=.63*(warm-dark)+.37*(pale-dark)
                    dx=.93969262*(xx0-362.)+.34202014*(yy0-214.)
                    dy=.93969262*(yy0-214.)-.34202014*(xx0-362.)
                    support=((dy-36.)/10.).clamp(0.,1.)
                    support=support.square()*(3.-2.*support)
                    radius=(dx/42.).square()+((dy-32.)/32.).square()
                    light=support*(1.+radius).pow(-1.5)
                    mask=light[None,None,:,:]*(1.-rig)*(1.-lane_lock)
                amount=.17*min(1.,(n-20.)/2.,(27.-n)/2.)
                z=(z.float()+(1.-sigma)*amount*mask*response).to(DT)
                interventions.append(dict(kind='latent',region='surface radiance',step=n+1,seconds=time.monotonic()-started,before=before,after=stamp_cond(z),alpha=amount,mask=stamp_cond(mask),response=stamp_cond(response),norm=float(response.norm().item())))

            if 10<=n<=19:
                entered125=time.monotonic()
                before125=stamp_cond(z)
                sigma125=float(scheduler.timesteps[n+1].item())*.001
                estimate125=z.float()-sigma125*p.float()
                delta125=projected-estimate125
                coarse125=torch.nn.functional.avg_pool2d(delta125,5,1,2,count_include_pad=False)
                # Match bay rhythm and the diffuse envelope; leave specular variation.
                band125=delta125-.37*coarse125
                gain125=.19*min(1.,(20.-n)/4.)
                z=(z.float()+(1.-sigma125)*gain125*glass125*band125).to(DT)
                interventions.append(dict(kind='latent',region='NOVA upper storey cadence',step=n+1,seconds=time.monotonic()-entered125,before=before125,after=stamp_cond(z),alpha=gain125,mask=stamp_cond(glass125),band=stamp_cond(band125)))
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
    return dict(image_condition=dict(before=old_condition,after=new_condition,seconds=transform_cost,shape=list(edit.shape)),interventions=interventions,reference_hash=reference_hash,setup_seconds=setup_wall,edit_shape=list(edit.shape),vae_encodes=3,phase_seconds=phase_seconds,phase_shape=list(phase_latent.shape),extra_encode_seconds=extra_encode_seconds,source_controller=info,resident=resident,capMiB=cap//1048576,seed=1216,noise=NOISE,steps=len(times),stepSec=times,firstSec=first,
                forwards=len(times)*(2 if neg is not None else 1),peakBytes=[torch.cuda.max_memory_reserved(i) for i in dev])
