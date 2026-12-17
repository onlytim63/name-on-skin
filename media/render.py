import cv2, numpy as np, sys, subprocess, glob
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter
HERE='/app/media/'
KB=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41))
HAND={'NothingYouCouldDo.ttf','CoveredByYourGrace.ttf','ShadowsIntoLight.ttf'}
def text_layer(name, font='GreatVibes-Regular.ttf', size=(1000,400)):
    W,H=size; S=3
    f=ImageFont.truetype(HERE+'fonts/'+font, 210*S//1)
    im=Image.new('L',(W*S,H*S),0); d=ImageDraw.Draw(im)
    bb=d.textbbox((0,0),name,font=f)
    tw,th=bb[2]-bb[0],bb[3]-bb[1]
    k=min(1,(W*S*.92)/tw)
    if k<1: f=ImageFont.truetype(HERE+'fonts/'+font,int(210*S*k)); bb=d.textbbox((0,0),name,font=f); tw,th=bb[2]-bb[0],bb[3]-bb[1]
    d.text(((W*S-tw)/2-bb[0],(H*S-th)/2-bb[1]),name,font=f,fill=255)
    return np.array(im.resize((W,H),Image.LANCZOS),np.float32)/255

def hand_layer(name, font, size=(1000,400), seed=None, real=False):
    W,H=size; S=2
    rng=np.random.RandomState(seed if seed is not None else (sum(map(ord,name))*7919)%2**31)
    fpath=HERE+'fonts/'+font
    base=190*S
    f0=ImageFont.truetype(fpath,base)
    # measure total width, scale to fit
    tmp=ImageDraw.Draw(Image.new('L',(10,10)))
    tw=tmp.textlength(name,font=f0)
    k=min(1.0,(W*S*0.9)/max(tw*1.15,1))
    base=int(base*k)
    cv=np.zeros((H*S,W*S),np.float32)
    x=W*S*0.05
    slope=rng.uniform(-0.012,0.012)
    widths=[]
    for ch in name:
        sz=int(base*(rng.uniform(0.86,1.12) if real else rng.uniform(0.88,1.1)))
        f=ImageFont.truetype(fpath,sz)
        w=tmp.textlength(ch,font=f)
        dy=rng.uniform(-0.035,0.035)*base
        ang=rng.uniform(-7,7)
        if real: dy=rng.uniform(-0.03,0.03)*base+slope*(x-W*S*0.05); ang=rng.uniform(-7,7)+slope*40
        pad=int(base*0.5)
        li=Image.new('L',(int(w)+2*pad,int(base*1.6)),0)
        ImageDraw.Draw(li).text((pad,int(base*1.1)),ch,font=f,fill=255,anchor='ls')
        li=li.rotate(ang,resample=Image.BICUBIC,center=(pad+w/2,base*1.1))
        la=np.array(li,np.float32)/255
        # thickness variation per letter
        t=rng.randint(1,3) if real else rng.randint(-1,3)
        kk=np.ones((3,3),np.uint8)
        if t>0: la=cv2.dilate(la,kk,iterations=t)
        elif t<0: la=cv2.erode(la,kk,iterations=1)
        y0=int(H*S/2+base*0.25-base*1.1+dy); x0=int(x-pad)
        yy0,xx0=max(y0,0),max(x0,0)
        yy1,xx1=min(y0+la.shape[0],H*S),min(x0+la.shape[1],W*S)
        if yy1>yy0 and xx1>xx0:
            cv[yy0:yy1,xx0:xx1]=np.maximum(cv[yy0:yy1,xx0:xx1],la[yy0-y0:yy1-y0,xx0-x0:xx1-x0])
        x+=w*(rng.uniform(1.0,1.1) if real else rng.uniform(0.95,1.06))+base*0.03
    # centre horizontally
    cols=np.where(cv.max(0)>0.1)[0]
    if len(cols):
        shift=int(W*S/2-(cols[0]+cols[-1])/2); cv=np.roll(cv,shift,axis=1)
    # hand wobble: smooth random displacement
    def noise(sig,amp):
        n=cv2.GaussianBlur(rng.randn(H*S,W*S).astype(np.float32),(0,0),sig); return n/ (n.std()+1e-6)*amp
    mx,my=np.meshgrid(np.arange(W*S,dtype=np.float32),np.arange(H*S,dtype=np.float32))
    cv=cv2.remap(cv,mx+noise(30,5),my+noise(30,5),cv2.INTER_LINEAR)
    # uneven pressure: blotchy opacity, slightly broken strokes
    press=np.clip(0.80+noise(18,0.12)+noise(3,0.07),0.45,1.0)
    cv=cv*press
    if real:
        # felt-tip: ink pools at stroke edges, streaky fill, dry spots
        sm=cv2.GaussianBlur(cv,(0,0),2.2)
        edge=np.clip(cv-sm,0,1)
        streak=cv2.GaussianBlur(rng.randn(H*S,W*S).astype(np.float32),(0,0),sigmaX=9,sigmaY=1.6)
        streak=streak/(streak.std()+1e-6)
        dry=(cv2.GaussianBlur(rng.randn(H*S,W*S).astype(np.float32),(0,0),2.5)>1.9).astype(np.float32)
        dens=np.clip(0.9+edge*1.0+streak*0.07-dry*0.3+noise(14,0.06),0.35,1.0)
        cv=cv2.GaussianBlur(cv,(0,0),0.9)*dens
    out=cv2.resize(cv,(W,H),interpolation=cv2.INTER_AREA)
    return np.clip(out,0,1)

def render(name,out,font='GreatVibes-Regular.ttf',src=HERE+'src.mp4',pts=HERE+'pts.npy',progress=None):
    P=np.load(pts); n=len(P)
    Praw=P.copy()
    P=savgol_filter(P,9,2,axis=0)
    ref=P[0]
    W,H=1080,1920
    TW,TH=1000,400
    mask=hand_layer(name,font,size=(TW,TH)) if font in HAND else text_layer(name,font=font,size=(TW,TH))
    # text canvas (TW x TH) -> reference frame: centred on dots, width ~340px
    c=ref.mean(0); sc=340/TW
    A=np.array([[sc,0,c[0]-TW*sc/2],[0,sc,c[1]-TH*sc/2+4],[0,0,1]])
    cap=cv2.VideoCapture(src)
    tmp=out+'.noaudio.mp4'
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',tmp],stdin=subprocess.PIPE)
    rng=np.random.RandomState(1)
    for i in range(n):
        ok,fr=cap.read()
        if not ok: break
        # remove markers
        dm=np.zeros((H,W),np.uint8)
        g=cv2.GaussianBlur(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY),(0,0),1.5)
        bhm=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,KB)
        for q in Praw[i]:
            x,y=int(q[0]),int(q[1]); r=46
            x0,y0=max(x-r,0),max(y-r,0)
            win=(bhm[y0:y+r,x0:x+r]>10).astype(np.uint8)
            nl,lab,st,_=cv2.connectedComponentsWithStats(win)
            cy,cx=y-y0,x-x0
            sub=np.zeros_like(win)
            # take components within 22px of the tracked centre
            for l in range(1,nl):
                ys,xs=np.where(lab==l)
                if np.min((ys-cy)**2+(xs-cx)**2)<22**2 and st[l,4]<2500: sub[lab==l]=1
            dm[y0:y+r,x0:x+r]|=(sub*255)
            cv2.circle(dm,(x,y),15,255,-1)
        dm=cv2.dilate(dm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
        fr=cv2.inpaint(fr,dm,7,cv2.INPAINT_TELEA)
        Hm,_=cv2.findHomography(ref,P[i],0)
        M=Hm@A
        a=cv2.warpPerspective(mask,M,(W,H),flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR)
        a=cv2.GaussianBlur(a,(0,0),0.8)
        # ink: dark brown, multiply-style so skin texture/shading shows through
        f=fr.astype(np.float32)/255
        ink=np.array([0.10,0.12,0.20],np.float32)  # BGR dark warm
        lum=cv2.GaussianBlur(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY).astype(np.float32)/255,(0,0),6)
        shade=(0.55+0.7*lum)[...,None]
        col=f*ink*2.2*shade+ink*0.25
        al=(a*0.88)[...,None]
        res=f*(1-al)+np.minimum(col,1)*al
        p.stdin.write((np.clip(res,0,1)*255).astype(np.uint8).tobytes())
        if progress: progress(i+1,n)
    p.stdin.close(); p.wait()
    subprocess.run(['ffmpeg','-v','error','-y','-i',tmp,'-i',src,'-map','0:v','-map','1:a?','-c','copy','-shortest',out],check=True)
    import os; os.remove(tmp)
if __name__=='__main__':
    render(sys.argv[1],sys.argv[2],font='NothingYouCouldDo.ttf')
