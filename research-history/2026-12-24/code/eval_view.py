"""Read-only evaluation. Run from the experiment folder with RapidOCR v1 installed."""
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort,rapidocr_onnxruntime,json,csv,sys,hashlib,re
from PIL import Image
from registration import shift
P=Path(__file__).resolve().parent.parent
T=json.loads((P/'audit/targets.json').read_text(encoding='utf8'))
model=Path(rapidocr_onnxruntime.__file__).parent/'models/ch_PP-OCRv4_rec_infer.onnx'
op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
rec=ort.InferenceSession(str(model),sess_options=op,providers=['CPUExecutionProvider'])
chars=['']+rec.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
def ocr(a,v=0):
 if v:
  a=np.hstack([cv2.resize(q,(64,64),interpolation=2) for q in np.array_split(a,v,axis=0)])
 w=max(4,min(896,round(a.shape[1]*48/a.shape[0])))
 inp=np.zeros([1,3,48,max(w,320)],np.float32)
 inp[0,:,:,:w]=(cv2.resize(a,(w,48),interpolation=2).astype('f')/127.5-1).transpose(2,0,1)
 p=rec.run(None,{rec.get_inputs()[0].name:inp})[0][0]
 seq=p.argmax(axis=1); ix=np.where((seq>0)&(seq!=np.r_[-1,seq[:-1]]))[0]
 return ''.join(chars[seq[i]] for i in ix)
def normalize(s):return re.sub(r'\s+','',s.replace('．','.').upper())
def img(k):
 f=P/(k+'.png')
 im=Image.open(f if f.exists() else P/'audit'/(k+'.png')).convert('RGB')
 if im.size!=(960,720):im=im.resize((960,720),Image.Resampling.LANCZOS)
 return np.array(im)[:,:,::-1].copy()
def crop(im,b,scale=3):
 l,t,r,d=b
 w=round((r-l)*scale);h=round((d-t)*scale)
 g=960/724
 M=np.float32([[g/scale,0,(l+.5/scale)*g-.5],[0,g/scale,(t+.5/scale)*g-.5]])
 return cv2.warpAffine(im,M,(w,h),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
def gray(a):return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f')
def corr(a,b):
 a=gray(a);b=gray(b)
 def lap(x):return x-cv2.GaussianBlur(x,(0,0),3)
 return round(float(cv2.matchTemplate(lap(a),lap(b),cv2.TM_CCORR_NORMED)[0,0]),4)
def run(names,align=False):
 src=img('source');ref=img('A');out={}
 for name in names:
  im=img(name);rs=[]
  for i,(kt,title,text,*b) in enumerate(T,1):
   dx,dy,rho=shift(src,ref,b) if align and name not in ('source','vae') else (0,0,1.)
   q=crop(im,[v+o*724/960 for v,o in zip(b,(dx,dy,dx,dy))]);s=crop(src,b)
   vert=len(text) if i in (5,11,12) else 0
   rd=ocr(q,vert)
   rs.append(dict(i=i,kt=kt,title=title,text=text,read=rd,match=int(normalize(rd)==normalize(text)),corr=corr(s,q),dx=dx,dy=dy,rho=rho))
  out[name]=rs
  print(name,sum(r['match'] for r in rs),'of',len(rs),'mean corr',round(np.mean([r['corr'] for r in rs]),3),[r['read'] for r in rs])
 dest=P/'audit'
 pre='aligned' if align else 'readings'
 with (dest/(pre+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['序号','类别','位置','参照']+[c for k in names for c in (k+'读数',k+'相符',k+'笔画相关')])
  for i,(kt,title,text,*b) in enumerate(T):
   w.writerow([i+1,kt,title,text]+[out[k][i][c] for k in names for c in ('read','match','corr')])
 (dest/(pre+'.json')).write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf8')
 (dest/'rec_sha256.txt').write_text(hashlib.sha256(model.read_bytes()).hexdigest())
if __name__=='__main__':
 for align in (False,True):run(sys.argv[1:] or ['source','A','vae'],align)
