"""Guidance from observed pixels via a frozen differentiable decoder. No OCR or character strings."""
from align2 import *
from D1 import mask
import torch
from safetensors.torch import load_file,save_file
def state(g,n):
 return load_file(str(g['D']/f'A{n:02}.st'),device='cuda')
def timg(x):
 return torch.from_numpy(x[:,:,::-1].copy()).float().cuda().permute(2,0,1)[None]/127.5-1
def grey(x):
 return x[:,:1]*.299+x[:,1:2]*.587+x[:,2:]*.114
def target(src,base):
 a=src.astype('f')
 # local detail and a slowly varying scene-color bias. All channels in BGR.
 lo=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
 high=a-lo(a,1.25)
 tint=lo(base.astype('f')-a,8)
 return (a+1.12*high+.62*tint).clip(3,251)
def optimize(g,q,objective,layers,rounds=21,rate=.11):
 vae=g['vae']
 start=q.clone()
 # Fit a local correction to each panel. Adjacent regions share a crop.
 groups=[['menu','number'],['fruit'],['parcel','xinhe'],['rongan'],['hotel'],['set','hours'],['awning'],['rental']]
 fit={}
 for group in groups:
  g['check']()
  m=sum(layers[k] for k in group)
  y,x=np.where(m>0)
  l=max(0,int(x.min())//8-4);t=max(0,int(y.min())//8-4)
  r=min(120,int(x.max())//8+5);b=min(90,int(y.max())//8+5)
  sl=np.s_[:,:,t:b,l:r]
  zs=start[sl].clone()
  loc=mask(blur(m,6,3))[sl]
  delta=torch.zeros_like(zs);v1=torch.zeros_like(zs);v2=torch.zeros_like(zs)
  w=torch.from_numpy(blur(m,0,.72)[8*t:8*b,8*l:8*r])[None,None].cuda()
  ref=timg(objective[8*t:8*b,8*l:8*r])
  log=[]
  for i in range(1,rounds+1):
   with torch.enable_grad():
    dx=delta.detach().requires_grad_(True)
    val=vae.decode((zs+dx*loc).bfloat16()).float()
    e=val-ref
    y=grey(e)
    loss=(w*(.36*e.square().mean(1,keepdim=True)+.64*y.square())).sum()/w.sum()
    gradloss=0.
    for j in (2,3):
     gradloss=gradloss+(torch.diff(y,dim=j).square()*w.narrow(j,0,w.shape[j]-1)).sum()/w.sum()
    loss=loss+.41*gradloss+.022*(dx*loc).square().mean()+.002*dx.square().mean()
    grad=torch.autograd.grad(loss,dx)[0].float()
   v1=.9*v1+.1*grad;v2=.995*v2+.005*grad.square()
   lr=rate*(.2+.8*np.cos((i-1)/rounds*np.pi/2)**2)
   delta=(delta-lr*(v1/(1-.9**i))/((v2/(1-.995**i)).sqrt()+1e-7)).clamp(-.95,.95)
   if i==1 or i%10==0 or i==rounds:log.append(round(float(loss.detach()),6))
  q[sl]+=delta*loc
  fit[group[0]]=log
  g['mark']('fit',group,log)
 return q,fit
def anchor(g,x0):
 src,mat,layers=align(g['src']);_,b,_=field(g['src'],[box])
 E=g['encode'](g['vae'],src)
 S=state(g,4)['x0']
 M=mask(blur(mat,3));B=mask(blur(b,2))
 q=x0+.86*M*(E-x0)+.96*B*(S-x0)
 return q,src,mat,layers
def record(g,z,label):
 save_file({'z':z.contiguous()},str(g['D']/(label+'.st')))
 g['write'](g['D']/(label+'.png'),g['decode'](g['vae'],z))
