import numpy as np,cv2
from regions import panels,box,field,bounds,blur
def align(src):
 _,a,layers=field(src,panels)
 g=np.stack(np.indices(a.shape)[::-1],axis=-1).astype('f')
 sums=np.zeros_like(g)
 weight=np.zeros_like(a)
 for row in panels:
  k,*_,i,j=row
  f=blur(layers[k],4,3.)
  sums+=f[...,None]*np.float32([i,j])
  weight+=f
 mapxy=g-sums/np.maximum(1,weight[...,None])
 aligned=cv2.remap(src,mapxy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
 for key in layers:
  row=next(x for x in panels if x[0]==key)
  l,t,r,b=bounds(row)
  i,j=row[-2:]
  aligned[t:b,l:r]=src[t-j:b-j,l-i:r-i]
 return aligned,a,layers
