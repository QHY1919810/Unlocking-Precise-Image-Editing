import torch,cv2,numpy as np
from regions import panels,box,field,blur
from safetensors.torch import load_file
def mask(t):
 return torch.from_numpy(cv2.resize(t,(120,90),interpolation=cv2.INTER_AREA))[None,None].cuda()
def before(n):return load_file(str(G['D']/f'A{n:02}.st'),device='cuda')
def prepare(g):
 global G,M,B,E,S,F
 G=g;d=G['D']
 base,mat,_=field(g['src'],panels)
 _,b,_=field(g['src'],[box])
 M=mask(blur(mat,3));B=mask(blur(b,2));F=mask(blur(np.maximum(mat,b),13,5))
 E=g['encode'](g['vae'],base)
 S=before(4)['x0']
 g['write'](d/'registered.png',base)
 g['write'](d/'regions.png',np.uint8(255*np.maximum(mat,b)))
 g['write'](d/'encoded.png',g['decode'](g['vae'],E))
 g['info']['anchors']={'image':g['digest'](E),'stripe':g['digest'](S)}
 return 22,before(22)['after']
def act(n,z,v,x0,naive,log):
 if n==28:return naive
 a={23:.35,25:.50,27:.69}.get(n,0.)
 q=(1-G['sig'][n])*a*(M*(E-x0)+B*(S-x0))
 guide=naive+q
 log.update(gain=a,residual=float(q.norm()))
 az=before(n)['after']
 return az+F*(guide-az)
