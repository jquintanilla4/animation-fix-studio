"""Loopback-only project viewer. No arbitrary filesystem paths or remote assets."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import ExitStack
from dataclasses import dataclass, field
import base64
import cv2 as cv
import json
from pathlib import Path
import re
import secrets
import shutil
import time
import numpy as np
from threading import Lock
from urllib.parse import quote
from studio import decide, export, frames, load, path_for, require, source_path, visual_history, write_movie
from feedback import reporter, registered
from passes import selection, MODEL, request_pass, restore, retime
from smooth import smooth_path, render
from persistent import Session
from project_history import DESKTOP, KEEP, in_use, managed, modified
from intake import create_project, preview_timing

UI = Path(__file__).resolve().parents[1]/'ui'


def recent_projects():
    """Only offer managed, self-contained cuts that this workspace can reopen."""
    root=Path.cwd()/'projects'
    if root.is_symlink() or not root.is_dir():
        return []
    recent=[]
    for p in root.iterdir():
        try:
            if not managed(p,DESKTOP) or any(f.is_symlink() or not f.is_file()
                                            for f in (p/'project.json',p/'preview.mp4')):
                continue
            m=load(p)
            if not re.fullmatch('[a-f0-9]{32}',m['revision']):
                continue
            source=p/'assets'/Path(m['name']).name
            if source.resolve()!=source or Path(m['source'])!=source:
                continue
            source_path(m)
            recent.append((p,dict(name=source.name,revision=m['revision'],
                                  updated=modified(p)//1_000_000,
                                  applied=sum(e['status']=='applied' for e in m['edits']))))
        except (ValueError,KeyError,OSError,TypeError,RuntimeError):
            continue
    return sorted(recent,key=lambda entry:entry[1]['updated'],reverse=True)[:KEEP]


@dataclass
class Player:
    project: Path
    resources: ExitStack
    render_lock: Lock = field(default_factory=Lock)
    mutations: Lock = field(default_factory=Lock)
    chosen: dict = field(default_factory=dict)
    downloads: dict = field(default_factory=dict)
    tabs: set | None = None
    last_seen: float = field(default_factory=time.monotonic)
    requests: int = 0
    session: Session = field(init=False)

    def __post_init__(self):
        self.session=Session(self.project,self.render_lock,reporter(self.project))


def comparison_path(p,m):
    # A candidate may be previewed at double rate. Only an accepted render
    # can reach the movie and report download routes.
    pending=[e for e in m['edits'] if e['status']=='pending']
    if pending:
        if any('sequence' not in e.get('checks',{}) for e in pending):return None
        m=dict(m,edits=[dict(e,status='applied') if e['status']=='pending' else e for e in m['edits']])
    path=smooth_path(p,m).with_suffix('.compare.mp4')
    return path if path.is_file() else None


def gaze_trials(p,m,status):
    """Resolve published crops for this job only. No directory discovery of partial renders."""
    job=status.get('job','')
    if (status.get('smooth') or status.get('revision')!=m['revision']
            or not re.fullmatch('[a-f0-9]{12}',job)):
        return {}
    audit=p/'runs'/(job+'.json')
    if not audit.is_file() or audit.is_symlink():
        return {}
    log=json.loads(audit.read_text())
    if log.get('revision')!=m['revision'] or log.get('job')!=job:
        return {}
    if status.get('running'):
        if (status.get('mode')!='gaze' or not log['running'] or status.get('kept')
                or log.get('initial')!=m['revision']):
            return {}
        rows=status.get('gazeRenders',[])
    else:
        if log['running']:
            return {}
        if status.get('kept') or log.get('initial')!=m['revision']:
            # A later accepted refinement may coexist with the original request
            # only on the revision that this very job committed.
            if (status.get('mode')!='gaze' or log.get('sections')!=1 or
                    not any(e.get('status')=='applied' and e.get('checks',{}).get('job')==job
                            for e in m.get('edits',[]))):
                return {}
        rows=log['attempts']
    trials={}
    for row in rows:
        proof=row.get('verdict',{}).get('fullVideo',{}).get('video')
        if row.get('edit') or not row.get('metrics',{}).get('track'):
            continue
        section,turn=row['section'],row['turn']
        if type(section)!=int or type(turn)!=int or section<1 or not 1<=turn<=8:
            continue
        if status.get('running') and (section!=status['section']
                or not status['start']<=row['start']<=row['end']<=status['end']
                or row.get('url')!=f'gaze-preview/{job}/{section}/{turn}'):
            continue
        folder=p/'runs'/job/f'section-{section}'/f'pass-{turn}'/'comparison'
        path=folder/'trial'
        if not path.is_dir() and proof:
            path=folder/'full-video'/'motion.mp4'
        if (path.is_dir() or (proof and path.is_file())) and path.resolve()==p.resolve()/path.relative_to(p):
            trials[f'gaze-preview/{job}/{section}/{turn}']=(row,path)
    return trials


def picker_session(p,m,status):
    # If the note could not produce a render, leave the original choices available.
    base=status.get('baseTrial')
    if (base and not status.get('running') and not status.get('kept') and
            not status.get('gazeRenders') and status.get('revision')==m['revision']
            and re.fullmatch('[a-f0-9]{12}',base['job'])):
        file=p/'runs'/(base['job']+'.json')
        if file.is_file() and file.resolve()==p.resolve()/file.relative_to(p):
            parent=json.loads(file.read_text())
            if parent['job']==base['job'] and not parent['running'] and parent['revision']==m['revision']:
                return parent
    return status


def feedback_base(p,m,status,data,span):
    """Resolve only a published selection. Never use a client-supplied file path."""
    url=data['baseTrial']
    if url=='':
        return None
    owner=picker_session(p,m,status)
    trial=gaze_trials(p,m,owner).get(url) if isinstance(url,str) else None
    require(trial and not status['running'] and not span['smooth'] and 'adjustment' not in data,
            'Selected pass is unavailable or superseded. Reload and select a pass.')
    row,_=trial
    require(row['start']<=span['start']<=span['end']<=row['end'],
            'Select frames within this pass or switch away from the trial.')
    return dict(job=owner['job'],session=status['job'],section=row['section'],turn=row['turn'],
                start=row['start'],end=row['end'],first=span['start'],last=span['end'])


def picker_rows(p,m,status):
    from gaze import picker_badges,review_evidence
    owner=picker_session(p,m,status)
    trials=[dict(url=url,turn=row['turn'],section=row['section'],start=row['start'],end=row['end'],
                 previous=owner is not status,
                 evidence=row.get('evidence') if owner.get('running') else review_evidence(row))
            for url,(row,_) in gaze_trials(p,m,owner).items()]
    # A later approval renders into Saved cut, never label its rejected sibling newest.
    if owner.get('kept') and trials:
        return [dict(t,newest=False,recommended=False) for t in trials],True
    return picker_badges(trials),False


def trial_crops(m,row,path):
    return {n:[x,y,base64.b64encode(data).decode('ascii')]
            for n,(x,y,data) in trial_images(m,row,path,encoded=True).items()}


def trial_images(m,row,path,*,encoded=False):
    """Decode the actual reviewed movie once, returning only the tracked regions."""
    track=row['metrics']['track']
    frames={}
    if path.is_dir():
        require(0<len(track)<=48,'Invalid trial length.')
        for number,entry in track.items():
            n=int(number)
            x,y,w,h=entry['box']
            file=path/f'{n}.png'
            require(row['start']<=n<=row['end'] and 0<=x<x+w<=m['width']
                    and 0<=y<y+h<=m['height'] and file.is_file() and not file.is_symlink(),
                    'Missing or invalid gaze region.')
            data=file.read_bytes()
            crop=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR) if data else None
            require(crop is not None and crop.shape[:2]==(h,w),'Invalid trial image.')
            frames[n]=(x,y,data if encoded else crop)
        return frames
    proof=row['verdict']['fullVideo']['video']
    cap=cv.VideoCapture(str(path))
    try:
        require(0<len(track)<=48 and proof['last']-proof['first']+1==proof['samples']
                and cap.get(cv.CAP_PROP_FRAME_COUNT)==proof['samples']<=64,
                'Incomplete gaze preview.')
        for n in range(proof['first'],proof['last']+1):
            ok,image=cap.read()
            require(ok and image.shape[:2]==(m['height'],m['width']),'Invalid gaze preview.')
            if str(n) not in track:
                continue
            x,y,w,h=track[str(n)]['box']
            require(row['start']<=n<=row['end'] and 0<=x<x+w<=m['width']
                    and 0<=y<y+h<=m['height'],'Invalid gaze region.')
            crop=image[y:y+h,x:x+w]
            frames[n]=(x,y,cv.imencode('.png',crop)[1] if encoded else crop.copy())
        require(len(frames)==len(track),'Missing gaze frames.')
        return frames
    finally:
        cap.release()


def view_frames(p,m,view,crops):
    """Match the player's full-resolution layers, independent of pan and zoom."""
    edits={n:e for e in m['edits'] if view=='proposed' and e['status']=='pending'
           for n in range(e['start'],e['end']+1)}
    for n,image in frames(p,m,view!='original'):
        if n in edits:
            image=cv.imread(str(path_for(p,edits[n],n)))
            require(image is not None and image.shape[:2]==(m['height'],m['width']),'Missing proposed frame.')
        if n in crops:
            x,y,crop=crops[n]
            h,w=crop.shape[:2]
            image[y:y+h,x:x+w]=crop
        yield n,image


def export_view(p,m,status,view):
    """Export a snapshot without applying an edit or replacing the accepted movie."""
    require(isinstance(view,str),'Choose a right-pane version.')
    source=source_path(m)
    pending=any(e['status']=='pending' for e in m['edits'])
    if view in ('smooth','smooth-proposal'):
        preview=comparison_path(p,m)
        require(preview and pending==(view=='smooth-proposal'),'Smooth preview unavailable. Reload first.')
        movie=preview.with_name(preview.name.removesuffix('.compare.mp4')+'.mp4')
        require(movie.is_file(),'Higher frame rate movie unavailable.')
        if not pending:
            return movie
    if view=='saved' and not pending and not status.get('running'):
        return export(p,m)
    out=p/'exports'
    out.mkdir(exist_ok=True)
    crops={}
    suffix=view
    metadata=dict(revision=m['revision'],view=view)
    if view in ('proposed','smooth-proposal'):
        require(pending,'The proposal is no longer available.')
        suffix='unapproved-'+view
        metadata['approved']=False
    elif view not in ('original','saved'):
        owner=picker_session(p,m,status)
        trial=gaze_trials(p,m,owner).get(view)
        require(trial,'Selected pass is unavailable or superseded. Reload and select it again.')
        row,path=trial
        crops=trial_images(m,row,path)
        require(crops and all(1<=n<=m['count'] for n in crops),'Invalid preview frames.')
        requested=row['turn']==1 and (owner.get('adjustment') or owner.get('baseTrial'))
        kind='requested-' if requested else ''
        suffix=f"unapproved-{kind}pass-{row['turn']}-s{row['section']}-{owner['job']}"
        metadata.update(approved=False,job=owner['job'],section=row['section'],turn=row['turn'],
                        start=row['start'],end=row['end'],frames=sorted(crops))
    target=out/f"{source.stem}-{suffix}-{m['revision'][:8]}.mp4"
    if view=='smooth-proposal' or (view=='original' and source.suffix.lower()=='.mp4'):
        tmp=out/(secrets.token_hex(16)+'.mp4')
        try:
            shutil.copyfile(movie if view=='smooth-proposal' else source,tmp)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        write_movie(target,m,view_frames(p,m,view,crops))
    target.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    return target


class Players:
    """Keep active jobs and tabs protected while the home page stays open."""
    def __init__(self,launch=None):
        self.launch=launch
        self.home='/'+secrets.token_urlsafe(20)+'/'
        self.active={}
        self.links={}
        self.lock=Lock()

    def register(self,project,port):
        with self.lock:
            prefix=next((key for key,path in self.links.items() if path==project),None)
            if not prefix:
                prefix='/'+secrets.token_urlsafe(20)+'/'
            self._open(prefix,project,port)
            return prefix

    def _open(self,prefix,project,port):
        # Under lock. Preserve links for Back and retry without keeping a project in use.
        if prefix not in self.active:
            with ExitStack() as resources:
                resources.enter_context(in_use(project))
                resources.enter_context(registered(project,port,prefix))
                load(project)
                player=Player(project,resources)
                player.resources=resources.pop_all()
                self.active[prefix]=player
                self.links[prefix]=project
        self.active[prefix].last_seen=time.monotonic()

    def acquire(self,prefix,port,*,reopen,tab,leave):
        with self.lock:
            if reopen and prefix not in self.active and prefix in self.links:
                project=self.links[prefix]
                if not project.is_dir() or project.is_symlink():
                    return None
                self._open(prefix,project,port)
            player=self.active.get(prefix)
            if player:
                player.requests+=1
                if tab and re.fullmatch('[a-f0-9-]{36}',tab):
                    if player.tabs is None:player.tabs=set()
                    if leave:player.tabs.discard(tab)
                    else:player.tabs.add(tab)
            return player

    def expire(self,*,before_create=False):
        # Progress polling renews even background tabs. Give refreshes a grace period.
        now=time.monotonic()
        with self.lock:
            for prefix,player in list(self.active.items()):
                if player.requests or player.session.status()['running']:
                    player.last_seen=now
                    continue
                if player.tabs is None and player.project==self.launch:
                    continue  # A direct CLI launch can be chat-only.
                closed=player.tabs is not None and not player.tabs
                if now-player.last_seen>120 or (closed and (before_create or now-player.last_seen>5)):
                    del self.active[prefix]
                    player.resources.close()

    def close(self):
        for player in self.active.values():
            player.resources.close()


def serve(p,port,automatic=None):
    players=Players(p)
    uploads=Lock()
    previews=Lock()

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
                             "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'; base-uri 'none'")

        def reply(self,body,code=200):
            data=json.dumps(body).encode()
            self.headers_for(code,'application/json',len(data))
            self.end_headers()
            self.wfile.write(data)

        def media(self,path,typ,download=False,filename=None):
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
            if filename:
                self.send_header('Content-Disposition',"attachment; filename*=UTF-8''"+quote(filename,safe=''))
            elif download:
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

        def handle_request(self,post,route,player):
            p,session=player.project,player.session
            render_lock,chosen=player.render_lock,player.chosen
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
                if route=='export' and 'view' in data:
                    require(data['revision']==m['revision'],'Project changed. Reload before exporting.')
                    target=export_view(p,m,session.status(),data['view'])
                    key=secrets.token_hex(16)
                    player.downloads[key]=target
                    return self.reply(dict(file=target.name,url='download/'+key,revision=m['revision']))
                require(not session.status()['running'],'Stop Persistent mode before changing this project.')
                require(data['revision']==m['revision'],'Project changed. Refresh before continuing.')
                if route=='repair':
                    job=session.start(m,dict(mode='auto',start=1,end=m['count']),'player')
                    chosen.clear()
                    return self.reply(job,202)
                if route in ('selection','feedback','persistent'):
                    span=selection(m,data)
                    if route=='selection':
                        chosen.clear()
                        if 'baseTrial' in data:
                            chosen['baseTrial']=data['baseTrial']
                        chosen.update(span)
                        return self.reply(span)
                    if route=='feedback':
                        options=request_pass(m,data)
                        if 'baseTrial' in data:
                            base=feedback_base(p,m,session.status(),data,span)
                            if base:
                                options.update(mode='gaze',baseTrial=base,start=base['start'],end=base['end'])
                            else:
                                options['savedCut']=True
                    else:
                        require('baseTrial' not in data,'Use Give feedback for a selected pass.')
                        options=dict(data,persistent=True)
                    source='chat' if route=='feedback' and data.get('source')=='chat' else 'player'
                    job=session.start(m,options,source)
                    chosen.clear()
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
            elif match:=re.fullmatch(r'download/([a-f0-9]{32})',route):
                target=player.downloads.get(match[1])
                if not target or not target.is_file() or target.resolve()!=p.resolve()/target.relative_to(p):
                    return self.send_error(404)
                return self.media(target,'video/mp4',filename=target.name)
            elif route=='progress':
                return self.reply(session.status())
            elif route in ('','studio.js','selection.js'):
                return self.media(UI/(route or 'index.html'),'text/javascript' if route else 'text/html; charset=utf-8')
            elif route=='paired/'+m['revision'] and paired_ready:
                return self.media(paired,'video/mp4')
            elif route=='source':
                return self.media(p/'preview.mp4','video/mp4')
            elif route=='comparison' and (preview:=comparison_path(p,m)):
                return self.media(preview,'video/mp4')
            elif route.startswith('gaze-preview/'):
                status=session.status()
                trial=gaze_trials(p,m,picker_session(p,m,status)).get(route)
                if not trial:
                    return self.send_error(404)
                crops=trial_crops(m,*trial)
                require(session.status().get('job')==status['job'] and load(p)['revision']==m['revision'],
                        'Preview superseded.')
                return self.reply(crops)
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
            status=session.status()
            trials,saved_newest=picker_rows(p,m,status)
            self.reply(dict(public,home=players.home,paired=paired_ready,smooth=can_preview,canRender=MODEL.is_file(),session=status,gazeTrials=trials,
                            savedNewest=saved_newest,
                            chatLinked=bool(session.notify),selection=dict(chosen) if chosen.get('revision')==m['revision'] else None,
                            visualHistory=visual_history(m)))

        def dispatch(self,post):
            player=None
            try:
                prefix,separator,route=self.path[1:].partition('/')
                prefix='/'+prefix+separator
                if self.headers.get('Host')!=host:
                    return self.send_error(404)
                player=players.acquire(prefix,server.server_port,tab=self.headers.get('X-Studio-Tab'),
                                       leave=post and route=='leave',
                                       reopen=not post and route in ('','new','state','progress'))
                if not player and prefix!=players.home:
                    if prefix in players.links and not post and route in ('','new'):
                        self.send_response(303)
                        self.send_header('Location',players.home)
                        return self.end_headers()
                    return self.send_error(404)
                if not post:
                    if route=='recent':
                        return self.reply([item for _,item in recent_projects()])
                    if route=='new' or (not player and not route):
                        return self.media(UI/'new.html','text/html; charset=utf-8')
                    if route in ('studio.css','new.css','new.js','scrub.js'):
                        return self.media(UI/route,'text/javascript' if route.endswith('.js') else 'text/css')
                elif route=='reopen':
                    require(self.headers.get('Origin')=='http://'+host and
                            self.headers.get('Content-Type')=='application/json','Invalid request.')
                    length=int(self.headers.get('Content-Length',0))
                    require(0<length<=128,'Invalid request size.')
                    revision=json.loads(self.rfile.read(length))['revision']
                    with uploads:
                        # Resolve a fresh listing. A browser cannot supply a filesystem path.
                        project=next((p for p,item in recent_projects() if item['revision']==revision),None)
                        require(project,'Project changed. Reopen Recent repairs to refresh the list.')
                        return self.reply(dict(player=players.register(project,server.server_port)))
                elif route in ('create','timing'):
                    require(self.headers.get('Origin')=='http://'+host and
                            self.headers.get('Content-Type')=='application/octet-stream','Invalid upload.')
                    length=int(self.headers.get('Content-Length',0))
                    if route=='timing':
                        with previews:
                            return self.reply(preview_timing(self.rfile,length))
                    with uploads:
                        players.expire(before_create=True)
                        project=create_project(self.rfile,length)
                        return self.reply(dict(player=players.register(project,server.server_port)),201)
                if not player:
                    return self.send_error(404)
                if post and route=='leave':
                    return self.reply({})
                if post and route!='stop':
                    with player.mutations:
                        self.handle_request(post,route,player)
                else:
                    self.handle_request(post,route,player)
            except (BrokenPipeError,ConnectionResetError):
                pass
            except Exception as error:
                self.reply({'error':str(error)},400)
            finally:
                if player:
                    with players.lock:
                        player.requests-=1
                        player.last_seen=time.monotonic()

        def do_POST(self):
            self.dispatch(True)

        def do_GET(self):
            self.dispatch(False)

    with ExitStack() as resources, ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        resources.callback(players.close)
        server.service_actions=players.expire
        prefix=players.register(p,server.server_port) if p else players.home
        if automatic:
            players.active[prefix].session.start(load(p),automatic)
        print('http://'+host+prefix,flush=True)
        server.serve_forever()
