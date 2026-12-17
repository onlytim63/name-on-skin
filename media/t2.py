import cv2,numpy as np
def detect(im):
    s=max(im.shape[:2])/1920
    ycc=cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb)
    skin=((ycc[...,1]>135)&(ycc[...,1]<185)&(ycc[...,2]>80)&(ycc[...,2]<135)&(ycc[...,0]>70)).astype(np.uint8)
    skin=cv2.morphologyEx(skin,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(0,0),1.5)
    k=int(41*s)|1
    bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    m=(bh>20).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m)
    out=[]
    for l in range(1,n):
        a=st[l,4]
        if a<40*s*s or a>1500*s*s: continue
        w,h=st[l,2],st[l,3]
        if max(w,h)>2.2*min(w,h): continue
        blob=(lab==l).astype(np.uint8)
        ring=cv2.dilate(blob,np.ones((int(25*s)|1,)*2,np.uint8))-cv2.dilate(blob,np.ones((int(9*s)|1,)*2,np.uint8))
        frac=skin[ring>0].mean()
        if frac<0.9: continue
        out.append((cen[l],a,int(bh[blob>0].max()),round(float(frac),2)))
    return out
if __name__=='__main__':
    im=cv2.imread('frames/001.png')
    for o in sorted(detect(im),key=lambda o:-o[2]): print(o[0].round(),o[1],o[2],o[3])
