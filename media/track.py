import cv2, numpy as np, json, glob
files = sorted(glob.glob('frames/*.png'))
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41))
def bh(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g,(0,0),2)
    return cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, K).astype(np.float32), g
def refine(b, p, r=18):
    x,y = int(p[0]),int(p[1]); H,W=b.shape
    x0,x1,y0,y1 = max(x-r,0),min(x+r,W),max(y-r,0),min(y+r,H)
    w = b[y0:y1,x0:x1].copy(); w[w<np.percentile(w,90)*0.6]=0
    w[w<25]=0
    if w.sum()<1: return None
    ys,xs = np.mgrid[y0:y1,x0:x1]
    return np.array([(xs*w).sum()/w.sum(), (ys*w).sum()/w.sum()],np.float32)
# init from frame 0
img0 = cv2.imread(files[0]); b0,g0 = bh(img0)
init = np.array([[398,878],[700,873],[557,942],[418,1020],[704,1030]],np.float32)
init = np.array([refine(b0,p) for p in init])
pts=[init]; prev=g0.astype(np.uint8); P=init.copy(); lost=[]
for i in range(1,len(files)):
    img=cv2.imread(files[i]); b,g=bh(img); cur=g.astype(np.uint8)
    nxt,st,_=cv2.calcOpticalFlowPyrLK(prev,cur,P.reshape(-1,1,2),None,winSize=(41,41),maxLevel=3)
    back,st2,_=cv2.calcOpticalFlowPyrLK(cur,prev,nxt,None,winSize=(41,41),maxLevel=3)
    nxt=nxt.reshape(-1,2); err=np.linalg.norm(back.reshape(-1,2)-P,axis=1)
    N=P.copy(); ok=[]
    for k in range(len(P)):
        r = refine(b,nxt[k],14) if (st[k][0] and err[k]<3) else None
        ok.append(r is not None)
        N[k]= r if r is not None else nxt[k]
    if not all(ok):
        good=[k for k in range(len(P)) if ok[k]]
        lost.append((i,[k for k in range(len(P)) if not ok[k]]))
        if len(good)>=2:
            M,_=cv2.estimateAffinePartial2D(P[good],N[good])
            for k in range(len(P)):
                if not ok[k]: N[k]=(M@np.array([*P[k],1]))
    pts.append(N.copy()); P=N; prev=cur
pts=np.array(pts); np.save('pts.npy',pts)
print('lost frames:',len(lost), lost[:20])
print(pts[0].round(1).tolist()); print(pts[75].round(1).tolist()); print(pts[149].round(1).tolist())
# visualize
for i in (0,40,75,110,149):
    im=cv2.imread(files[i])
    for k,p in enumerate(pts[i]): cv2.circle(im,tuple(int(v) for v in p),22,(0,255,0),3); cv2.putText(im,str(k),(int(p[0])+25,int(p[1])),0,1.2,(0,255,0),3)
    cv2.imwrite(f'f/t{i}.jpg',cv2.resize(im,(540,960)))
