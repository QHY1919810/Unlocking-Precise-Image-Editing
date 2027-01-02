from guide import *
def prepare(g):
 global G
 G=g
 return 26,state(g,26)['after']
def safe_fit(g,q,objective,layers,rounds=64,rate=.009):
 vae=g['vae'];start=q.clone()
 groups=[['menu','number'],['fruit'],['parcel','xinhe'],['rongan'],['hotel'],['set','hours'],['awning'],['rental']]
 fit={}
 for group in groups:
  g['check']()
  m=sum(layers[k] for k in group)
  y,x=np.where(m>0)
  l=max(0,int(x.min())//8-5);t=max(0,int(y.min())//8-5)
  r=min(120,int(x.max())//8+6);b=min(90,int(y.max())//8+6)
  sl=np.s_[:,:,t:b,l:r]
  zs=start[sl].clone()
  loc=mask(blur(m,4,2.6))[sl]
  delta=torch.zeros_like(zs);v1=torch.zeros_like(zs);v2=torch.zeros_like(zs)
  w=torch.from_numpy(blur(m,0,.72)[8*t:8*b,8*l:8*r])[None,None].cuda()
  ref=timg(objective[8*t:8*b,8*l:8*r])
  protect=vae.decode(zs.bfloat16()).float().detach()
  log=[];best=float('inf');picked=torch.zeros_like(zs);bi=0
  for i in range(1,rounds+1):
   with torch.enable_grad():
    dx=delta.detach().requires_grad_(True)
    val=vae.decode((zs+dx*loc).bfloat16()).float()
    e=val-ref
    y=grey(e)
    loss=(w*(.36*e.square().mean(1,keepdim=True)+.64*y.square())).sum()/w.sum()
    edge=0.
    for j in (2,3):
     edge=edge+(torch.diff(y,dim=j).square()*w.narrow(j,0,w.shape[j]-1)).sum()/w.sum()
    drift=((1-w)*(val-protect).square().mean(1,keepdim=True)).sum()/w.sum()
    loss=loss+.5*edge+.83*drift+.02*(dx*loc).square().sum()/(16*loc.sum())
    grad=torch.autograd.grad(loss,dx)[0].float()
   val_loss=float(loss.detach())
   if val_loss<best:
    best=val_loss;picked=delta.clone();bi=i
   v1=.9*v1+.1*grad;v2=.99*v2+.01*grad.square()
   lr=rate*(.16+.84*np.cos((i-1)/rounds*np.pi/2)**2)
   delta=(delta-lr*(v1/(1-.9**i))/((v2/(1-.99**i)).sqrt()+1e-7)).clamp(-.16,.16)
   if i==1 or i%15==0 or i==rounds:log.append(round(val_loss,6))
  q[sl]+=picked*loc
  fit[group[0]]=dict(loss=log,min=round(best,6),picked=bi)
  g['mark']('fit',group,log,bi)
 return q,fit
def act(n,z,v,x0,naive,log):
 if n==28:return naive
 g=G
 q,src,m,layers=anchor(g,x0)
 record(g,q,'D3_start')
 q,log['fit']=safe_fit(g,q,target(src,g['ref']),layers)
 record(g,q,'D3_goal')
 return naive+(1-g['sig'][n])*(q-x0)
