import sys, uuid, threading, os, time, base64, secrets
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

def work(jid,src,name,font,photo=False):
    with lock:
        cleanup()
        try:
            ext='jpg' if photo else 'mp4'
            fn=PL.process_image if photo else PL.process
            fn(src,name,FONTS[font],f'/app/out/{jid}.{ext}',progress=lambda p: jobs[jid].update(progress=p),real=font in REAL)
            jobs[jid].update(status='done',progress=1,url=f'/out/{jid}.{ext}',kind='photo' if photo else 'video')
        except PL.NoMarkers:
            jobs[jid].update(status='error',error='No marker dots found in the first frame. Needs 3-5 dark dots on the skin, clearly visible at the start.')
        except Exception as e:
            jobs[jid].update(status='error',error='Could not process the file: '+str(e)[:120])
        finally:
            if src.startswith('/app/uploads/'):
                try: os.remove(src)
                except OSError: pass

@app.post('/api/render')
async def create(name:str=Form(...),font:str=Form('hand'),video:UploadFile=File(None)):
    name=name.strip()
    if not name or len(name)>30 or font not in FONTS: raise HTTPException(400,'Name is empty or longer than 30 characters')
    jid=uuid.uuid4().hex[:10]
    src='/app/media/src.mp4'; photo=False
    if video is not None and video.filename:
        photo=(video.content_type or '').startswith('image/') or video.filename.lower().endswith(('.jpg','.jpeg','.png','.webp','.heic'))
        src=f'/app/uploads/{jid}.'+('img' if photo else 'mp4'); size=0
        with open(src,'wb') as f:
            while chunk:=await video.read(1<<20):
                size+=len(chunk)
                if size>400<<20: f.close(); os.remove(src); raise HTTPException(413,'too big')
                f.write(chunk)
    jobs[jid]={'status':'running','progress':0}
    threading.Thread(target=work,args=(jid,src,name,font,photo),daemon=True).start()
    return {'id':jid}

@app.get('/api/job/{jid}')
def job(jid:str):
    if jid not in jobs: raise HTTPException(404)
    return jobs[jid]

app.mount('/out',StaticFiles(directory='/app/out'),name='out')
app.mount('/',StaticFiles(directory='/app/public',html=True),name='pub')
