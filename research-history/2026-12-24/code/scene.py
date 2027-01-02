from loader import *
from safetensors.torch import save_file
name=sys.argv[1]
assert name in ('A','D1','D2','D3','D4','D5','D6','D7','D8') and not (D/(name+'.json')).exists()
boot=time.monotonic()
hist=json.loads(Path('out/11/done.json').read_text())
sig=hist['sigmas']
assert sig==FlowMatchScheduler.set_timesteps_qwen_image(28,dynamic_shift_len=W*H//256)[0].tolist()+[0.]
source=Image.open('input/11.png').convert('RGB')
assert hashlib.sha256(source.tobytes()).hexdigest()=='4c4c2df423249f07a9d7954e947c7ef10949a8263d8be1e4afe2b971e66f5d36'
assert hashlib.sha256(Path('out/11/original.png').read_bytes()).hexdigest()==hist['original_sha256']
net,vae=load()
net.requires_grad_(False);vae.requires_grad_(False)
begin=time.monotonic()
src=np.asarray(source.resize((W,H),Image.Resampling.LANCZOS))[:,:,::-1].copy()
cond=encode(vae,src)
em={k:v.cuda() for k,v in load_file('emb/emb11.st').items()}
z=torch.randn(cond.shape,generator=torch.Generator(device='cpu').manual_seed(seed),device='cpu').cuda()
assert digest(em['world'])==hist['prompt'] and hist['seed']==seed and hist['cfg']==cfg and digest(z)==hist['noise']
ref=cv2.imread('out/11/original.png')
info=dict(name=name,camera='11',seed=seed,cfg=cfg,prompt=hist['prompt'],noise=hist['noise'],model=hist['model'],weight=hist['weights'],size=[W,H],cond=digest(cond),sigma=sig,steps=[],gpu=torch.cuda.get_device_name(0))
if name=='A':
 start=0;write(D/'vae.png',decode(vae,cond))
else:
 import importlib
 ctl=importlib.import_module(name)
 start,z=ctl.prepare(globals())
assert 0<=start<28
info.update(start=start+1,first=digest(z))
mark('BEGIN',name,start+1,info['first'])
r=dict(cond=cond,sig=sig,**em)
for k in range(start,28):
 t=time.monotonic();n=k+1
 r['z']=z;step(net,[r],k)
 v=r['v'];x0=z-sig[k]*v
 naive=r['z']
 log=dict(n=n,before=digest(z),pred=digest(x0),sigma=sig[k])
 if name=='A':
  if n in [4,8,12,16,18,20,22,24,26,27]:
   write(D/f'pred{n:02}.png',decode(vae,x0))
  if n==22:
   log['historical_step22_match']=digest(naive)==hist['shared']
  save_file({'before':z,'after':naive,'v':v,'diff':r['diff'],'x0':x0},str(D/f'A{n:02}.st'))
  new=naive
 else:
  new=ctl.act(n,z,v,x0,naive,log)
 assert new.shape==naive.shape and torch.isfinite(new).all()
 log.update(after=digest(new),delta=float((new-naive).norm()),seconds=round(time.monotonic()-t,3))
 info['steps'].append(log)
 z=new
 if n==27:write(D/(name+'_27.png'),decode(vae,z))
result=decode(vae,z)
write(D/(name+'.png'),result)
save_file({'z':z.contiguous()},str(D/(name+'_end.st')))
err=np.abs(result.astype('f')-ref)
info.update(maxdiff=int(err.max()),mae=float(err.mean()),load_s=round(begin-boot,3),run_s=round(time.monotonic()-begin,3),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),sha256=hashlib.sha256((D/(name+'.png')).read_bytes()).hexdigest())
save(D/(name+'.json'),info)
mark('DONE',name,info['maxdiff'],info['mae'],info['run_s'],info['peak_GiB'])
