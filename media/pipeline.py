import cv2, numpy as np, subprocess, os, sys
sys.path.insert(0,'/app/media')
from scipy.signal import savgol_filter
from render import hand_layer, text_layer, HAND
from t2 import detect
from markers import detect_markers

class NoMarkers(Exception): pass

def _bh(img,s):
    k=int(41*s)|1
    g=cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(0,0),2)
    return cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))).astype(np.float32),g

def _refine(b,p,r):
    x,y=int(p[0]),int(p[1]);H,W=b.shape
    x0,x1,y0,y1=max(x-r,0),min(x+r,W),max(y-r,0),min(y+r,H)
    if x1<=x0 or y1<=y0: return None
    w=b[y0:y1,x0:x1].copy(); w[w<np.percentile(w,90)*0.6]=0; w[w<25]=0
    if w.sum()<1: return None
    ys,xs=np.mgrid[y0:y1,x0:x1]
    return np.array([(xs*w).sum()/w.sum(),(ys*w).sum()/w.sum()],np.float32)

def scale_of(fr): return max(fr.shape[:2])/1920

def find_markers(fr):
    """Auto-detect marker dots on a frame. Returns (points, scale)."""
    s=scale_of(fr)
    pts=[]
    cands=detect(fr)   # skin-colour based, precise on neutral light
    if cands:
        mx=max(c[2] for c in cands)
        mk=sorted([c for c in cands if c[2]>=0.6*mx],key=lambda c:-c[2])[:8]
        if len(mk)>=3: pts=[c[0] for c in mk]
    if not pts: pts=detect_markers(fr)
    return np.array(pts,np.float32).reshape(-1,2),s

def snap(fr,pts,s):
    """Move clicked/auto points onto the centre of the nearest dark blob."""
    b,_=_bh(fr,s); out=[]
    for q in pts:
        r=_refine(b,q,int(18*s)); out.append(r if r is not None else np.array(q,np.float32))
    return np.array(out,np.float32)

def resolve_markers(fr,markers=None):
    s=scale_of(fr)
    if markers is not None and len(markers)>=3:
        P=snap(fr,np.array(markers,np.float32),s)
    else:
        P,s=find_markers(fr)
        if len(P)<3: raise NoMarkers()
        P=snap(fr,P,s)
    return P,s

def track(src,progress=None,markers=None):
    cap=cv2.VideoCapture(src)
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok,fr=cap.read()
    if not ok: raise ValueError('video unreadable')
    P,s=resolve_markers(fr,markers)
    H,W=fr.shape[:2]
    _,g=_bh(fr,s)
    pts=[P.copy()]; prev=g.astype(np.uint8); lw=(int(41*s)|1,)*2
    i=1
    while True:
        ok,fr=cap.read()
        if not ok: break
        b,g=_bh(fr,s); cur=g.astype(np.uint8)
        nxt,st,_=cv2.calcOpticalFlowPyrLK(prev,cur,P.reshape(-1,1,2),None,winSize=lw,maxLevel=3)
        back,_,_=cv2.calcOpticalFlowPyrLK(cur,prev,nxt,None,winSize=lw,maxLevel=3)
        nxt=nxt.reshape(-1,2); err=np.linalg.norm(back.reshape(-1,2)-P,axis=1)
        N=P.copy(); okm=[]
        for k in range(len(P)):
            r=_refine(b,nxt[k],int(14*s)) if (st[k][0] and err[k]<3*s+1) else None
            okm.append(r is not None); N[k]=r if r is not None else nxt[k]
        good=[k for k in range(len(P)) if okm[k]]
        if len(good)<len(P) and len(good)>=2:
            M,_=cv2.estimateAffinePartial2D(P[good],N[good])
            if M is not None:
                for k in range(len(P)):
                    if not okm[k]: N[k]=M@np.array([*P[k],1])
        pts.append(N.copy()); P=N; prev=cur; i+=1
        if progress and i%5==0: progress(min(i/max(n,1),1)*0.4)
    cap.release()
    return np.array(pts),(W,H)

class Painter:
    def __init__(self,ref,W,H,s,name,font,real):
        self.W,self.H,self.s,self.real,self.ref=W,H,s,real,ref
        TW,TH=1000,400
        self.mask=hand_layer(name,font,size=(TW,TH),real=real) if font in HAND else text_layer(name,font=font,size=(TW,TH))
        c=ref.mean(0); spread=ref[:,0].max()-ref[:,0].min()
        sc=max(spread*1.13,120*s)/TW
        self.A=np.array([[sc,0,c[0]-TW*sc/2],[0,sc,c[1]-TH*sc/2+4*s],[0,0,1]])
        self.KB=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(41*s)|1,)*2)
        self.ink=np.array([0.10,0.12,0.20],np.float32)

    def apply(self,fr,praw,pcur):
        W,H,s,real=self.W,self.H,self.s,self.real
        dm=np.zeros((H,W),np.uint8)
        g=cv2.GaussianBlur(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY),(0,0),1.5)
        bhm=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,self.KB)
        r=int(46*s)
        for q in praw:
            x,y=int(q[0]),int(q[1])
            x0,y0=max(x-r,0),max(y-r,0)
            win=(bhm[y0:y+r,x0:x+r]>10).astype(np.uint8)
            nl,lab,st,_=cv2.connectedComponentsWithStats(win)
            cy,cx=y-y0,x-x0; sub=np.zeros_like(win)
            for l in range(1,nl):
                ys,xs=np.where(lab==l)
                if np.min((ys-cy)**2+(xs-cx)**2)<(22*s)**2 and st[l,4]<2500*s*s:
                    # keep only the part near the dot itself, never a shadow band running to the body edge
                    keep=((ys-cy)**2+(xs-cx)**2)<=(20*s)**2
                    sub[ys[keep],xs[keep]]=1
            dm[y0:y+r,x0:x+r]|=(sub*255)
            cv2.circle(dm,(x,y),int(15*s),255,-1)
        dm=cv2.dilate(dm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(15*s)|1,)*2))
        if dm.any():
            # Fill from skin pixels only: a dot at the body edge must not pull in the background colour.
            lab=cv2.cvtColor(fr,cv2.COLOR_BGR2LAB).astype(np.float32)
            near=cv2.dilate(dm,np.ones((int(41*s)|1,)*2,np.uint8))>0
            ringm=near&(dm==0)
            if ringm.sum()>50:
                ref=np.median(lab[ringm],axis=0)
                dlab=(lab-ref)*np.array([0.6,1,1],np.float32)
                skin=(np.linalg.norm(dlab,axis=2)<20)&(dm==0)
            else:
                skin=(dm==0)
            skin=cv2.erode(skin.astype(np.uint8),np.ones((int(5*s)|1,)*2,np.uint8)).astype(np.float32)
            sg_=max(9*s,4)
            num=cv2.GaussianBlur(fr.astype(np.float32)*skin[...,None],(0,0),sg_)
            den=cv2.GaussianBlur(skin,(0,0),sg_)[...,None]
            fill=num/np.maximum(den,1e-3)
            tel=cv2.inpaint(fr,dm,7,cv2.INPAINT_TELEA).astype(np.float32)
            wt=np.clip(den/0.15,0,1)
            fill=fill*wt+tel*(1-wt)
            # feathered mask: no hard edge around the patch, so it cannot read as a hole
            sa=cv2.GaussianBlur(dm,(0,0),max(2.5*s,1.5)).astype(np.float32)/255
            sa=np.clip(sa*1.6,0,1)
            if ringm.sum()>50:
                # keep real background (lighter than skin, different colour) untouched inside the patch
                bg=((np.linalg.norm(dlab,axis=2)>=20)&(lab[...,0]>=ref[0]-8)).astype(np.float32)
                sa=sa*(1-cv2.GaussianBlur(bg,(0,0),1.2))
            sa=sa[...,None]
            # put skin grain back into the smooth fill (inpaint leaves it plastic)
            gr=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY).astype(np.float32)
            hf=gr-cv2.GaussianBlur(gr,(0,0),2)
            ring=(cv2.dilate(dm,np.ones((int(41*s)|1,)*2,np.uint8))>0)&(dm==0)
            sg=float(hf[ring].std()) if ring.sum()>50 else 1.0
            self._n=getattr(self,'_n',0)+1; rng=np.random.default_rng(self._n)
            noise=cv2.GaussianBlur(rng.standard_normal(dm.shape).astype(np.float32),(0,0),0.8)*sg*1.2
            fill=np.clip(fill.astype(np.float32)+noise[...,None],0,255)
            fr=(fr.astype(np.float32)*(1-sa)+fill*sa).astype(np.uint8)
        Hm,_=cv2.findHomography(self.ref,pcur,0)
        a=cv2.warpPerspective(self.mask,Hm@self.A,(W,H),flags=cv2.INTER_LINEAR)
        a=cv2.GaussianBlur(a,(0,0),0.8)
        gray=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY).astype(np.float32)
        if real:
            gl=cv2.GaussianBlur(gray,(0,0),9*s)
            gx=cv2.Sobel(gl,cv2.CV_32F,1,0,ksize=3)/8; gy=cv2.Sobel(gl,cv2.CV_32F,0,1,ksize=3)/8
            xx,yy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
            a=cv2.remap(a,xx+gx*1.6*s,yy+gy*1.6*s,cv2.INTER_LINEAR)
            hf=(gray-cv2.GaussianBlur(gray,(0,0),3*s))/255
            tex=np.clip(1+hf*3.0,0.7,1.3)[...,None]
        f=fr.astype(np.float32)/255
        lum=cv2.GaussianBlur(gray/255,(0,0),6)
        col=f*self.ink*2.2*(0.55+0.7*lum)[...,None]+self.ink*0.25
        if real: col=col*tex
        al=(a*(0.80 if real else 0.88))[...,None]
        res=f*(1-al)+np.minimum(col,1)*al
        return (np.clip(res,0,1)*255).astype(np.uint8)

def process_image(src,name,font,out,progress=None,real=False,markers=None):
    fr=cv2.imread(src)
    if fr is None: raise ValueError('image unreadable')
    m=max(fr.shape[:2])
    if m>3000: fr=cv2.resize(fr,None,fx=3000/m,fy=3000/m,interpolation=cv2.INTER_AREA)
    P,s=resolve_markers(fr,markers); H,W=fr.shape[:2]
    if progress: progress(0.4)
    res=Painter(P,W,H,s,name,font,real).apply(fr,P,P)
    cv2.imwrite(out,res,[cv2.IMWRITE_JPEG_QUALITY,95])
    if progress: progress(1.0)

def process(src,name,font,out,progress=None,real=False,markers=None):
    pts,(W,H)=track(src,progress,markers)
    s=max(W,H)/1920
    Praw=pts.copy()
    if len(pts)>=9: pts=savgol_filter(pts,9,2,axis=0)
    painter=Painter(pts[0],W,H,s,name,font,real)
    cap=cv2.VideoCapture(src); fps=cap.get(cv2.CAP_PROP_FPS) or 30
    tmp=out+'.noaudio.mp4'
    pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',tmp],stdin=subprocess.PIPE)
    n=len(pts)
    for i in range(n):
        ok,fr=cap.read()
        if not ok: break
        pr.stdin.write(painter.apply(fr,Praw[i],pts[i]).tobytes())
        if progress and i%3==0: progress(0.4+0.6*(i+1)/n)
    pr.stdin.close(); pr.wait(); cap.release()
    subprocess.run(['ffmpeg','-v','error','-y','-i',tmp,'-i',src,'-map','0:v','-map','1:a?','-c','copy','-shortest',out],check=True)
    os.remove(tmp)
    if progress: progress(1.0)
