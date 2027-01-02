import numpy as np,cv2
# left top right bottom in source coordinates; dx,dy in native output pixels.
# Determined from the pilot before submitting D1. No target text is consumed.
panels=[
 ('hotel',139,146,214,175,1,-5),
 ('rongan',300,240,392,269,4,-3),
 ('xinhe',536,263,603,293,9,-2),
 ('fruit',26,350,66,404,-3,0),
 ('set',161,311,194,324,0,-1),
 ('hours',210,312,239,333,1,-1),
 ('awning',151,280,316,293,2,-2),
 ('parcel',595,298,617,374,9,0),
 ('rental',454,317,474,371,6,0),
 ('menu',295,316,328,360,4,-1),
 ('number',325,299,343,313,3,-2)]
box=('stripe',112,375,146,390,0,0)
def bounds(row):
 key,l,t,r,b,i,j=row
 return (round(l*960/724)+i,round(t*960/724)+j,round(r*960/724)+i,round(b*960/724)+j)
def field(src,rows):
 a=np.zeros(src.shape[:2],np.float32)
 mapxy=np.stack(np.indices(a.shape)[::-1],axis=-1).astype('f')
 weights={}
 for row in rows:
  k,*_,i,j=row
  l,t,r,b=bounds(row)
  m=np.zeros_like(a)
  m[t:b,l:r]=1
  weights[k]=m
  f=cv2.dilate(m,np.ones((25,25),np.uint8))
  f=cv2.GaussianBlur(f,(0,0),3.0)
  mapxy-=np.float32([i,j])*f[...,None]
  a=np.maximum(a,m)
 return cv2.remap(src,mapxy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE),a,weights
def blur(a,pad=3,s=2.8):
 return cv2.GaussianBlur(cv2.dilate(a,np.ones((2*pad+1,2*pad+1),'uint8')),(0,0),s)
