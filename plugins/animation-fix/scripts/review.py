"""Loopback-only project viewer. No arbitrary filesystem paths or remote assets."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
from threading import Lock
from studio import decide, export, load, path_for, require, visual_history
from feedback import reporter, registered
from passes import selection, MODEL, request_pass, restore, retime
from smooth import smooth_path, render
from persistent import Session
from project_history import in_use

UI = Path(__file__).resolve().parents[1]/'ui'


def comparison_path(p,m):
    # A candidate may be previewed at double rate. Only an accepted render
    # can reach the movie and report download routes.
    pending=[e for e in m['edits'] if e['status']=='pending']
    if pending:
        if any('sequence' not in e.get('checks',{}) for e in pending):return None
        m=dict(m,edits=[dict(e,status='applied') if e['status']=='pending' else e for e in m['edits']])
    path=smooth_path(p,m).with_suffix('.compare.mp4')
    return path if path.is_file() else None


def serve(p,port,automatic=None):
    load(p)
    prefix='/'+secrets.token_urlsafe(20)+'/'
    render_lock=Lock()
    notify=reporter(p)
    session=Session(p,render_lock,notify)
    mutations=Lock()
    chosen={}


    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def headers_for(self,code,typ,length):
            self.send_response(code)
            self.send_header('Content-Type',typ)
            self.send_header('Content-Length',str(length))
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',
                             "default-src 'self'; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'; base-uri 'none'")

        def reply(self,body,code=200):
            data=json.dumps(body).encode()
            self.headers_for(code,'application/json',len(data))
            self.end_headers()
            self.wfile.write(data)

        def media(self,path,typ,download=False):
            total=path.stat().st_size
            start,end=0,total-1
            part=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
            if part:
                start=int(part[1])
                end=min(end,int(part[2] or end))
                if start>end:
                    return self.send_error(416)
            self.headers_for(206 if part else 200,typ,end-start+1)
            self.send_header('Accept-Ranges','bytes')
            if part:
                self.send_header('Content-Range',f'bytes {start}-{end}/{total}')
            if download:
                self.send_header('Content-Disposition','attachment; filename="repaired'+path.suffix+'"')
            self.end_headers()
            with path.open('rb') as f:
                f.seek(start)
                while start<=end:
                    chunk=f.read(min(256*1024,end-start+1))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    start+=len(chunk)

        def handle_request(self,post):
            if self.headers.get('Host')!=host or not self.path.startswith(prefix):
                return self.send_error(404)
            route=self.path[len(prefix):]
            m=load(p)
            paired=p/'exports'/f"{Path(m['name']).stem}-repaired-{m['revision'][:8]}.compare.mp4"
            paired_ready=paired.is_file() and not any(e['status']=='pending' for e in m['edits'])
            smooth=smooth_path(p,m)
            has_smooth=smooth.is_file() and smooth.with_suffix('.compare.mp4').is_file() and not any(
                e['status']=='pending' for e in m['edits'])
            if post:
                require(self.headers.get('Origin')=='http://'+host and
                        self.headers.get('Content-Type')=='application/json','Invalid request.')
                length=int(self.headers.get('Content-Length',0))
                require(0<length<=4096,'Invalid request size.')
                data=json.loads(self.rfile.read(length))
                if route=='stop':
                    return self.reply(session.cancel(data['job']))
                require(not session.status()['running'],'Stop Persistent mode before changing this project.')
                require(data['revision']==m['revision'],'Project changed. Refresh before continuing.')
                if route in ('selection','feedback','persistent'):
                    span=selection(m,data)
                    if route=='selection':
                        chosen.update(span)
                        return self.reply(span)
                    options=request_pass(m,data) if route=='feedback' else data
                    source='chat' if route=='feedback' and data.get('source')=='chat' else 'player'
                    job=session.start(m,options,source)
                    chosen.update(span)
                    return self.reply(job,202)
                if route=='decision':
                    m=decide(p,data['id'],data['status'],data['revision'])
                elif route=='restore':
                    m=restore(p,data['revision'],data['id'])
                elif route=='retime':
                    with render_lock:
                        eid=retime(p,m,data['start'],data['end'])
                    return self.reply(dict(id=eid))
                elif route=='smooth':
                    require(not any(e['status']=='pending' for e in m['edits']),'Review pending edits first.')
                    with render_lock:
                        render(p,m,MODEL)
                    return self.reply(dict(ready=True))
                elif route=='export':
                    require(not any(e['status']=='pending' and e.get('priorIds') for e in m['edits']),
                            'Apply the proposed sequence or restore the previous pass before export.')
                    require(not data.get('smooth') or has_smooth,'Smooth preview unavailable. Reload first.')
                    with render_lock:
                        target=smooth if data.get('smooth') else export(p,m)
                    return self.reply(dict(file=str(target),revision=m['revision']))
                else:
                    return self.send_error(404)
            elif route=='progress':
                return self.reply(session.status())
            elif route in ('','studio.css','studio.js'):
                return self.media(UI/(route or 'index.html'),
                                  {'':'text/html; charset=utf-8','studio.css':'text/css','studio.js':'text/javascript'}[route])
            elif route=='paired/'+m['revision'] and paired_ready:
                return self.media(paired,'video/mp4')
            elif route=='source':
                return self.media(p/'preview.mp4','video/mp4')
            elif route=='comparison' and (preview:=comparison_path(p,m)):
                return self.media(preview,'video/mp4')
            elif match:=re.fullmatch(r'trial/([a-f0-9]{12})/([1-9][0-9]*)/([1-8])',route):
                status=session.status()
                if status.get('revision')!=m['revision'] or not any(
                        flag.get('preview')==route for flag in status.get('flags',[])):
                    return self.send_error(404)
                path=p/'runs'/match[1]/('section-'+match[2])/('pass-'+match[3])/'comparison'/'motion.mp4'
                return self.media(path,'video/mp4')
            elif route in ('smooth-movie','smooth-report') and has_smooth:
                return self.media(smooth if route=='smooth-movie' else smooth.with_suffix('.json'),
                                  'video/mp4' if route=='smooth-movie' else 'application/json',True)
            elif match:=re.fullmatch(r'patch/([a-f0-9]{12})/(\d+)',route):
                n=int(match[2])
                for e in m['edits']:
                    if e['id']==match[1] and e['start']<=n<=e['end']:
                        return self.media(path_for(p,e,n),'image/png')
                return self.send_error(404)
            elif route in ('movie','report'):
                target=p/'exports'/f"{Path(m['name']).stem}-repaired-{m['revision'][:8]}.mp4"
                return self.media(target if route=='movie' else target.with_suffix('.json'),
                                  'video/mp4' if route=='movie' else 'application/json',True)
            elif route!='state':
                return self.send_error(404)
            can_preview=comparison_path(p,m) is not None
            public={k:v for k,v in m.items() if k not in ('source','mtime','history','hints','size')}
            self.reply(dict(public,paired=paired_ready,smooth=can_preview,canRender=MODEL.is_file(),session=session.status(),
                            chatLinked=bool(notify),selection=dict(chosen) if chosen.get('revision')==m['revision'] else None,
                            visualHistory=visual_history(m)))

        def dispatch(self,post):
            try:
                if post:
                    with mutations:
                        self.handle_request(post)
                else:
                    self.handle_request(post)
            except (BrokenPipeError,ConnectionResetError):
                pass
            except Exception as error:
                self.reply({'error':str(error)},400)

        def do_POST(self):
            self.dispatch(True)

        def do_GET(self):
            self.dispatch(False)

    with in_use(p), ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        if automatic:
            session.start(load(p),automatic)
        with registered(p,server.server_port,prefix):
            print('http://'+host+prefix,flush=True)
            server.serve_forever()
