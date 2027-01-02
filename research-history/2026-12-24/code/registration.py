# Matching on A uses image correlation only. These offsets are fixed for all 960x720 branches.
import numpy as np,cv2
def shift(X,Y,b):
 l,t,r,d=[round(q*960/724) for q in b]
 a=cv2.cvtColor(X,cv2.COLOR_BGR2GRAY).astype('f')[t:d,l:r]
 e=12
 y=cv2.cvtColor(Y,cv2.COLOR_BGR2GRAY).astype('f')[t-e:d+e,l-e:r+e]
 p=cv2.matchTemplate(y,cv2.GaussianBlur(a,(0,0),1.2),cv2.TM_CCOEFF_NORMED)
 _,m,_,(i,j)=cv2.minMaxLoc(p)
 return i-e,j-e,round(m,3)
