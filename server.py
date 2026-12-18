import sys, uuid, threading, os, time, base64, secrets, json
import cv2
sys.path.insert(0,'/app/media')
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
import pipeline as PL

os.makedirs('/app/uploads',exist_ok=True); os.makedirs('/app/out',exist_ok=True)
REAL={'real'}
FONTS={'real':'ShadowsIntoLight.ttf','hand':'NothingYouCouldDo.ttf','marker':'CoveredByYourGrace.ttf','pen':'ShadowsIntoLight.ttf','script':'GreatVibes-Regular.ttf'}
jobs={}
lock=threading.Lock()   # one render at a time
app=FastAPI()
PASSWORD=os.environ.get('APP_PASSWORD','')

@app.middleware('http')
async def auth(request,call_next):
    if request.url.path=='/health': return Response('ok')
    if PASSWORD:
        ok=False
        h=request.headers.get('authorization','')
        if h.lower().startswith('basic '):
            try: ok=secrets.compare_digest(base64.b64decode(h[6:]).decode().split(':',1)[1],PASSWORD)
            except Exception: ok=False
        if not ok:
            return Response('Password required',status_code=401,headers={'WWW-Authenticate':'Basic realm="Name on skin"'})
    return await call_next(request)

def cleanup():
    now=time.time()
    for d in ('/app/out','/app/uploads'):
        for f in os.listdir(d):
            p=os.path.join(d,f)
            try:
                if now-os.path.getmtime(p)>24*3600: os.remove(p)
            except OSError: pass

def work(jid,src,name,font,photo=False,markers=None):
    with lock:
        cleanup()
        try:
            ext='jpg' if photo else 'mp4'
            fn=PL.process_image if photo else PL.process
            fn(src,name,FONTS[font],f'/app/out/{jid}.{ext}',progress=lambda p: jobs[jid].update(progress=p),real=font in REAL,markers=markers)
            jobs[jid].update(status='done',progress=1,url=f'/out/{jid}.{ext}',kind='photo' if photo else 'video')
        except PL.NoMarkers:
            jobs[jid].update(status='error',error='Fewer than 3 marker dots. Click the dots on the preview frame and try again.')
        except Exception as e:
            jobs[jid].update(status='error',error='Could not process the file: '+str(e)[:120])

def find_upload(uid):
    if not uid.isalnum(): raise HTTPException(404)
    for ext in ('mp4','jpg'):
        p=f'/app/uploads/{uid}.{ext}'
        if os.path.exists(p): return p,ext=='jpg'
    raise HTTPException(404,'Upload expired, please upload the file again')

@app.post('/api/prepare')
async def prepare(video:UploadFile=File(...)):
    """Save the upload, grab its first frame and auto-detect the marker dots."""
    uid=uuid.uuid4().hex[:10]
    photo=(video.content_type or '').startswith('image/') or video.filename.lower().endswith(('.jpg','.jpeg','.png','.webp'))
    tmp=f'/app/uploads/{uid}.upload'; size=0
    with open(tmp,'wb') as f:
        while chunk:=await video.read(1<<20):
            size+=len(chunk)
            if size>400<<20: f.close(); os.remove(tmp); raise HTTPException(413,'too big')
            f.write(chunk)
    try:
        if photo:
            fr=cv2.imread(tmp)
            if fr is None: raise ValueError('image unreadable')
            m=max(fr.shape[:2])
            if m>3000: fr=cv2.resize(fr,None,fx=3000/m,fy=3000/m,interpolation=cv2.INTER_AREA)
            src=f'/app/uploads/{uid}.jpg'; cv2.imwrite(src,fr,[cv2.IMWRITE_JPEG_QUALITY,95]); os.remove(tmp)
        else:
            cap=cv2.VideoCapture(tmp); ok,fr=cap.read(); cap.release()
            if not ok: raise ValueError('video unreadable')
            src=f'/app/uploads/{uid}.mp4'; os.rename(tmp,src)
    except Exception as e:
        if os.path.exists(tmp): os.remove(tmp)
        raise HTTPException(400,'Could not read the file: '+str(e)[:100])
    cv2.imwrite(f'/app/out/{uid}_frame.jpg',fr,[cv2.IMWRITE_JPEG_QUALITY,88])
    pts,_=PL.find_markers(fr)
    return {'id':uid,'kind':'photo' if photo else 'video','frame':f'/out/{uid}_frame.jpg',
            'width':fr.shape[1],'height':fr.shape[0],'points':[[float(x),float(y)] for x,y in pts]}

@app.post('/api/preview')
def preview(name:str=Form(...),font:str=Form('hand'),upload:str=Form(...),points:str=Form('')):
    """Quick look: draw the name on the first frame only."""
    name=name.strip()
    if not name or len(name)>30 or font not in FONTS: raise HTTPException(400,'Name is empty or longer than 30 characters')
    find_upload(upload)
    try: markers=[[float(x),float(y)] for x,y in json.loads(points)] if points else None
    except Exception: raise HTTPException(400,'bad points')
    out=f'/app/out/{upload}_prev_{uuid.uuid4().hex[:6]}.jpg'
    try:
        PL.process_image(f'/app/out/{upload}_frame.jpg',name,FONTS[font],out,real=font in REAL,markers=markers)
    except PL.NoMarkers: raise HTTPException(400,'Need at least 3 dots')
    except Exception as e: raise HTTPException(400,str(e)[:100])
    return {'url':out.replace('/app','')}

@app.post('/api/render')
async def create(name:str=Form(...),font:str=Form('hand'),upload:str=Form(''),points:str=Form(''),video:UploadFile=File(None)):
    name=name.strip()
    if not name or len(name)>30 or font not in FONTS: raise HTTPException(400,'Name is empty or longer than 30 characters')
    jid=uuid.uuid4().hex[:10]
    src='/app/media/src.mp4'; photo=False; markers=None
    if upload:
        src,photo=find_upload(upload)
        if points:
            try: markers=[[float(x),float(y)] for x,y in json.loads(points)]
            except Exception: raise HTTPException(400,'bad points')
    elif video is not None and video.filename:
        photo=(video.content_type or '').startswith('image/') or video.filename.lower().endswith(('.jpg','.jpeg','.png','.webp'))
        src=f'/app/uploads/{jid}.'+('jpg' if photo else 'mp4'); size=0
        with open(src,'wb') as f:
            while chunk:=await video.read(1<<20):
                size+=len(chunk)
                if size>400<<20: f.close(); os.remove(src); raise HTTPException(413,'too big')
                f.write(chunk)
    jobs[jid]={'status':'running','progress':0}
    threading.Thread(target=work,args=(jid,src,name,font,photo,markers),daemon=True).start()
    return {'id':jid}

@app.get('/api/job/{jid}')
def job(jid:str):
    if jid not in jobs: raise HTTPException(404)
    return jobs[jid]

app.mount('/out',StaticFiles(directory='/app/out'),name='out')
app.mount('/',StaticFiles(directory='/app/public',html=True),name='pub')
