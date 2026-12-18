# Skin-colour independent marker detection (works under coloured light).
import cv2, numpy as np
def cands(im):
    s=max(im.shape[:2])/1920
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(0,0),1.2)
    k=int(41*s)|1
    bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    m=(bh>22).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m)
    out=[]
    gf=g.astype(np.float32)
    for l in range(1,n):
        a=st[l,4]; w,h=st[l,2],st[l,3]
        if a<25*s*s or a>1500*s*s: continue
        if max(w,h)>3.0*min(w,h) and a>60*s*s: continue
        x,y=st[l,0],st[l,1]
        pad=int(22*s)
        x0,y0,x1,y1=max(x-pad,0),max(y-pad,0),min(x+w+pad,im.shape[1]),min(y+h+pad,im.shape[0])
        blob=(lab[y0:y1,x0:x1]==l)
        ring=cv2.dilate(blob.astype(np.uint8),np.ones((int(15*s)|1,)*2,np.uint8))>0
        ring&=~(cv2.dilate(blob.astype(np.uint8),np.ones((int(5*s)|1,)*2,np.uint8))>0)
        rg=gf[y0:y1,x0:x1][ring]
        if rg.size<20: continue
        out.append(dict(c=cen[l],a=int(a),con=float(rg.mean()-gf[y0:y1,x0:x1][blob].mean()),rstd=float(rg.std()),w=w,h=h))
    return out,s

def detect_markers(im):
    cs,s=cands(im)
    cs=[c for c in cs if c['rstd']<8.5 and c['con']>=25]
    if not cs: return []
    mx=max(c['con'] for c in cs)
    cs=[c for c in cs if c['con']>=0.5*mx]
    D=0.16*max(im.shape[:2])
    n=len(cs); parent=list(range(n))
    def f(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i in range(n):
        for j in range(i+1,n):
            if np.linalg.norm(cs[i]['c']-cs[j]['c'])<D: parent[f(i)]=f(j)
    groups={}
    for i in range(n): groups.setdefault(f(i),[]).append(cs[i])
    best=max(groups.values(),key=lambda g:(len(g),sum(c['con'] for c in g)))
    best=sorted(best,key=lambda c:-c['con'])[:8]
    return [c['c'] for c in best]
