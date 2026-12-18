"""Local frame repair project. All public frame numbers start at one."""
import argparse
from collections import deque
from contextlib import contextmanager
import fcntl
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess as sp
from uuid import uuid4

import cv2 as cv
import numpy as np
from continuity import detect, diff, small


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def frame_timing(path, *, upload=False):
    restrictions=['-protocol_whitelist','file','-format_whitelist','mov,matroska,webm'] if upload else []
    data = json.loads(sp.check_output([
        'ffprobe', '-v', 'error', *restrictions, '-select_streams', 'V:0', '-show_entries',
        'stream=avg_frame_rate,r_frame_rate,width,height,start_time:frame=best_effort_timestamp_time',
        '-of', 'json', str(path)],timeout=120 if upload else None))
    require(data.get('streams') and data.get('frames'), 'No playable video stream.')
    stream = data['streams'][0]
    times = np.array([float(f['best_effort_timestamp_time']) for f in data['frames']])
    rate = Fraction(stream['avg_frame_rate'])
    require(rate > 0 and len(times) >= 3, 'Need at least three timed frames.')
    require(np.max(abs(times-times[0]-np.arange(len(times))/float(rate))) < .002,
            'Variable frame timing. Make a constant-rate working copy first to preserve frame numbering.')
    return str(rate), len(times), float(times[0])


def probe(path):
    return frame_timing(path)[:2]


def write_image(path, data):
    if not cv.imwrite(str(path), data):
        raise OSError(f'Could not write {path}')


def raw_frames(source):
    video = cv.VideoCapture(str(source), cv.CAP_FFMPEG)
    try:
        require(video.isOpened(), 'Video cannot be opened with OpenCV.')
        while True:
            ok, f = video.read()
            if not ok:
                return
            yield f
    finally:
        video.release()


def load(p):
    m = json.loads((p/'project.json').read_text())
    if m.get('source') and not Path(m['source']).is_absolute():
        source = (p/m['source']).resolve()
        require(source.is_relative_to(p.resolve()), 'Bundled source must stay inside the project.')
        m['source'] = str(source)
    return m


def save(p, m):
    m['revision'] = uuid4().hex
    # Keep bundled media portable on disk, even after editing a moved project.
    saved = m.copy()
    if m.get('source') and Path(m['source']).is_relative_to(p.resolve()):
        saved['source'] = str(Path(m['source']).relative_to(p.resolve()))
    tmp = p/'project.tmp'
    tmp.write_text(json.dumps(saved, indent=2, ensure_ascii=False))
    tmp.replace(p/'project.json')


@contextmanager
def update(p):
    with (p/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        m = load(p)
        yield m
        save(p, m)


def source_path(m):
    f = Path(m['source'])
    require(f.stat().st_mtime_ns == m['mtime'] and f.stat().st_size == m['size'],
            'Original file changed. Start a separate scan.')
    return f


def path_for(p, edit, n):
    return p/'edits'/edit['id']/f'{n}.png'


def index(m):
    return {n:e for e in m['edits'] if e['status']=='applied'
            for n in range(e['start'], e['end']+1)}


def visual_history(m):
    previous={e['id']:e for e in m.get('history',[]) if 'start' in e}
    trail=[]
    for active in m['edits']:
        stack=[active]
        visited=set()
        while stack:
            e=stack.pop()
            if e['id'] in visited:continue
            visited.add(e['id'])
            checks=e.get('checks',{})
            if 'visualReview' in checks:
                trail.append(dict(edit=active['id'],frame=checks['plan']['frame'],box=e['box'],
                                  status=active['status'],method=e['method'],reviewer=checks['reviewer'],
                                  issue=checks['plan']['issue'],note=e['note'],run=checks['job']))
            stack.extend(previous[k] for k in e.get('priorIds',[e.get('prior')]) if k in previous)
    return trail


def frames(p, m, applied=True, start=1, end=None):
    edits = index(m) if applied else {}
    for n, frame in enumerate(raw_frames(source_path(m)), 1):
        if n < start:
            continue
        if n in edits:
            frame = cv.imread(str(path_for(p, edits[n], n)))
            require(frame is not None, f'Missing patch for frame {n}')
        yield n, frame
        if n == end:
            return


def store_edit(p, m, n, images, *, count=None, **info):
    length = len(images) if count is None else count
    end = n+length-1
    require(1 <= n <= end <= m['count'], 'Frame outside source.')
    require(all(e['end'] < n or e['start'] > end for e in m['edits']),
            'Overlapping edit. Remove or revise the previous proposal first.')
    e = dict(id=uuid4().hex[:12], start=n, end=end, **info)
    (p/'edits'/e['id']).mkdir(parents=True)
    for i, im in zip(range(n,end+1),images,strict=True):
        write_image(path_for(p,e,i), im)
    m['edits'].append(e)
    m['edits'].sort(key=lambda e:e['start'])
    return e


def sheet(p, images, cols=5, width=282):
    tiles = []
    h,w = images[0][1].shape[:2]
    scale = min(width/w, 278/h)
    size = round(w*scale),round(h*scale)
    for n, f in images:
        t = cv.resize(f, size, interpolation=cv.INTER_AREA)
        cv.rectangle(t, (0,0), (58,22), (18,15,10), -1)
        cv.putText(t,f'{n:04}',(4,16),cv.FONT_HERSHEY_SIMPLEX,.52,(180,255,205),1,cv.LINE_AA)
        tiles.append(t)
    cols = min(cols,len(tiles))
    tiles += [np.zeros_like(tiles[0])]*((-len(tiles))%cols)
    write_image(p, np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))


def repeat_hints(history, n, hints):
    # A near-return of a moving pose between dissimilar frames can indicate a reset.
    # Log evidence for visual review, never delete repeated poses automatically.
    if len(history) < 4:
        return
    now = history[-1]
    deltas = [float(cv.absdiff(now, old).mean()) for old in reversed(list(history)[:-1])]
    # Look for abrupt local jumps back to an earlier configuration, including
    # a repeated limb position while the rest of the frame keeps moving.
    if len(history) >= 9:
        changes = np.array([cv.absdiff(now, old).reshape(2,27,3,32,3).mean((1,3,4))
                            for old in reversed(list(history)[:-1])])
        baseline = np.median([cv.absdiff(history[i],history[i-1]).reshape(2,27,3,32,3).mean((1,3,4))
                              for i in range(-6,-1)],axis=0)
        jump = changes[0]
        mask = (jump > np.maximum(9,1.55*baseline)) & (changes[2:8].min(axis=0)<.85*jump)
        for row,col in np.argwhere(mask):
            distance = 3+int(changes[2:8,row,col].argmin())
            hints.append(dict(frame=n, type='local jump and return',previous=n-distance,
                              tile=[int(col),int(row)], ratio=round(float(jump[row,col]/max(1,baseline[row,col])),2)))
    lag = int(np.argmin(deltas))+1
    if lag == 1 and deltas[0] < .45 and deltas[1] > 4:
        hints.append(dict(frame=n, type='hold', previous=n-1))
    if lag >= 2 and deltas[lag-1] < .55*max(deltas[:lag-1]) and max(deltas[:lag-1]) > 5:
        hints.append(dict(frame=n, type='return', previous=n-lag,
                          lag=lag, distance=round(deltas[lag-1],2)))


def scan(p, source, automatic=False, *, sequence=False):
    source = source.resolve(strict=True)
    rate, count = probe(source)
    require(not sequence or count>=4,'Select at least four frames for a sequence.')
    p = p.resolve()
    p.mkdir(parents=True, exist_ok=False)
    if 'projects' in p.parent.parts:
        assets = p/'assets'
        assets.mkdir()
        source = shutil.copy2(source, assets/source.name)
    (p/'sheets').mkdir()
    m = dict(source=str(source), name=source.name, size=source.stat().st_size,
             mtime=source.stat().st_mtime_ns, rate=rate, fps=float(Fraction(rate)),
             count=count, edits=[], hints=[], history=[])
    stack, history = deque(maxlen=3), deque(maxlen=15)
    batch = []
    n = 0
    for n, f in enumerate(raw_frames(source), 1):
        if n == 1:
            h,w = f.shape[:2]
            require(w%2==h%2==0, 'MP4 export needs even dimensions.')
            m.update(width=w,height=h)
        thumb = small(f)
        batch.append((n,thumb))
        if len(batch)==25 or n==count:
            sheet(p/'sheets'/f'{batch[0][0]:05}.jpg',batch)
            batch=[]
        history.append(cv.resize(thumb,(96,54),interpolation=cv.INTER_AREA))
        repeat_hints(history,n,m['hints'])
        stack.append(f)
        if len(stack)==3 and not automatic:
            proposal = detect(*stack)
            if proposal:
                result, info = proposal
                store_edit(p,m,n-1,[result],**info)
                if info['status']=='applied':
                    stack[1]=result
    require(n==count, f'Decoded {n} of {count} frames.')
    sp.run(['ffmpeg','-v','error','-nostdin','-i',str(source),'-map','0:V:0','-map','0:a:0?',
            '-vf',"scale=w='min(1280,iw)':h=-2",'-c:v','libx264','-preset','veryfast',
            '-pix_fmt','yuv420p','-crf','15','-g','24','-c:a','aac','-movflags','+faststart',
            str(p/'preview.mp4')],check=True)
    require(probe(p/'preview.mp4')[1]==count,'Preview timing mismatch.')
    save(p,m)
    from project_history import DESKTOP, retain
    retain(p, DESKTOP, register=True)
    print(f"{count} frames, {len(m['edits'])} edits. Inspect {p}/sheets and {p}/project.json")


def context(p, start, end, proposed=False, original=False):
    m=load(p)
    require(1<=start<=end<=m['count'], 'Invalid frame range.')
    mode='original' if original else 'proposed' if proposed else 'applied'
    dest=p/'context'/f'{start}-{end}-{mode}'
    dest.mkdir(parents=True,exist_ok=True)
    overlay={i:e for e in m['edits'] if e['status']=='pending'
             for i in range(e['start'],e['end']+1)} if proposed else {}
    batch=[]
    for n,f in frames(p,m,not original,start,end):
        if n in overlay:
            f=cv.imread(str(path_for(p,overlay[n],n)))
        write_image(dest/f'{n}.png',f)
        batch.append((n,small(f)))
        if len(batch)==12 or n==end:
            sheet(dest/f'overview-{batch[0][0]}.jpg',batch,4,380)
            batch=[]
    print(dest)


def propose(p, args):
    with update(p) as m:
        first, last = args.frame, args.end or args.frame
        require(1<=first<=last<=m['count'], 'Invalid frame range.')
        w,h=m['width'],m['height']
        x,y,bw,bh = args.box or [0,0,w,h]
        require(0<=x<x+bw<=w and 0<=y<y+bh<=h,'Box must be x y width height in source pixels.')
        crop = np.s_[y:y+bh,x:x+bw]
        old, new, images = [], [], []
        for n,f in frames(p,m,True,max(1,first-1),min(last+1,m['count'])):
            old.append(small(f[crop]))
            if first<=n<=last:
                file = args.image/f'{n}.png' if args.image.is_dir() else args.image
                require(first==last or args.image.is_dir(),'For a range supply a folder of N.png files.')
                im=cv.imread(str(file))
                require(im is not None, f'Cannot read {file}')
                ih,iw = im.shape[:2]
                if (iw,ih) != (bw,bh):
                    require(abs((iw/ih)/(w/h)-1)<.015,'Expected a full frame or an exact box-sized patch.')
                    im=cv.resize(im,(w,h),interpolation=cv.INTER_AREA)[crop]
                f[crop]=im
                images.append(f)
            new.append(small(f[crop]))
        def jumps(seq):
            return [round(float(diff(a,b).mean()),2) for a,b in zip(seq,seq[1:])]
        a,b = jumps(old),jumps(new)
        checks=dict(before=a, after=b, warning=max(b)>max(12,max(a)*1.5))
        if args.replace:
            matches=[e for e in m['edits'] if e['id']==args.replace and (e['start'],e['end'])==(first,last)]
            require(matches,'Replacement must match the existing ID and span.')
            m['history'].append(matches[0])
            m['edits'].remove(matches[0])
        e=store_edit(p,m,first,images,box=[x,y,bw,bh],kind=args.kind,issue=args.issue,
                     method=args.method,note=args.note,status='pending',checks=checks,prior=args.replace)
        print(json.dumps(e,indent=2))


def decide(p, eid, status, revision=None):
    with update(p) as m:
        require(revision in (None,m['revision']), 'Project changed. Reload and retry.')
        require(status in ('pending','applied','original'),'Invalid decision.')
        e=next((e for e in m['edits'] if e['id']==eid),None)
        require(e is not None,'Unknown edit.')
        m['history'].append(dict(id=eid,previous=e['status'],decision=status))
        e['status']=status
    return m


def native_preview(p,m,target):
    """One clock for both halves, decoded from the actual deliverable and source."""
    dest=target.with_suffix('.compare.mp4')
    if dest.exists() or any(e['status']=='pending' for e in m['edits']):return
    tmp=dest.with_name(uuid4().hex+'.mp4')
    width=min(m['width'],1280)
    graph=(f'[0:v:0]setpts=PTS-STARTPTS,scale={width}:-2[l];'
           f'[1:v:0]setpts=PTS-STARTPTS,scale={width}:-2[r];[l][r]hstack=shortest=1[v]')
    try:
        sp.run(['ffmpeg','-v','error','-nostdin','-i',str(source_path(m)),'-i',str(target),
                '-filter_complex',graph,'-map','[v]','-map','1:a:0?','-c:a','copy',
                '-c:v','libx264','-crf','14','-preset','veryfast','-pix_fmt','yuv420p',
                '-g','24','-movflags','+faststart',str(tmp)],check=True)
        require(probe(tmp)==(m['rate'],m['count']),'Comparison timing mismatch.')
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def export(p, m, *, lossless=False):
    require(not any(e['status']=='pending' and e.get('priorIds') for e in m['edits']),
            'Apply the proposed sequence or restore the previous pass before export.')
    source=source_path(m)
    out=p/'exports'
    out.mkdir(exist_ok=True)
    suffix='-lossless' if lossless else ''
    target=out/f"{source.stem}-repaired-{m['revision'][:8]}{suffix}.mp4"
    if target.exists() and target.with_suffix('.json').exists():
        native_preview(p,m,target)
        return target
    write_movie(target,m,frames(p,m),lossless=lossless)
    native_preview(p,m,target)
    report={k:v for k,v in m.items() if k not in ('source','mtime','size','history','hints')}
    if lossless:
        report['videoEncoding']='H.264 lossless RGB'
    report['visualHistory']=visual_history(m)
    target.with_suffix('.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    return target


def write_movie(target,m,images,*,lossless=False):
    """Encode an explicit frame stream at the original cadence with the source audio."""
    source=source_path(m)
    temp=target.parent/(uuid4().hex+'.mp4')
    aac = sp.check_output(['ffprobe','-v','error','-select_streams','a:0','-show_entries',
                          'stream=codec_name','-of','csv=p=0',str(source)]).strip()==b'aac'
    # A 4:2:0 conversion changes even untouched pixels. Keep a separate RGB
    # master for exact decoded-pixel comparisons and the regular web cut for UI.
    codec=(['-c:v','libx264rgb','-crf','0','-pix_fmt','bgr24'] if lossless else
           ['-c:v','libx264','-crf','14','-pix_fmt','yuv420p'])
    cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',
         f"{m['width']}x{m['height']}",'-framerate',m['rate'],'-i','pipe:0','-i',str(source),
         '-map','0:v:0','-map','1:a:0?','-map_metadata','1',*codec,'-preset','fast',
         '-c:a','copy' if aac else 'aac','-movflags','+faststart',str(temp)]
    try:
        with sp.Popen(cmd,stdin=sp.PIPE) as ff:
            for _, f in images:
                ff.stdin.write(f.tobytes())
            ff.stdin.close()
            require(ff.wait()==0,'FFmpeg export failed.')
        require(probe(temp)==(m['rate'],m['count']), 'Output timing mismatch.')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('new',help='Open the new repair page').add_argument('--port',type=int,default=0)
    for action in ['scan','context','propose','decide','export','serve','auto']:
        s=sub.add_parser(action)
        s.add_argument('project',type=Path)
        if action in ('scan','auto'):
            s.add_argument('video',type=Path)
        if action=='auto':
            s.add_argument('--focus',default='')
            mode=s.add_mutually_exclusive_group()
            mode.add_argument('--sequence',action='store_true',help='Review whole movements together')
            mode.add_argument('--gaze',action='store_true',help='Track gaze at source rate')
            s.add_argument('--frames',nargs=2,type=int,metavar=('START','END'))
            s.add_argument('--passes',type=int,choices=range(1,9),help='Lower the pass limit for each section')
            s.add_argument('--persistent',action='store_true',help='Allow up to eight passes per motion or gaze section for this round')
        if action=='context':
            s.add_argument('start',type=int)
            s.add_argument('end',type=int)
            mode=s.add_mutually_exclusive_group()
            mode.add_argument('--proposed',action='store_true')
            mode.add_argument('--original',action='store_true')
        if action=='propose':
            s.add_argument('frame',type=int)
            s.add_argument('image',type=Path)
            s.add_argument('--end',type=int)
            s.add_argument('--box',type=int,nargs=4)
            s.add_argument('--replace')
            for k in ['kind','method','issue','note']:
                s.add_argument('--'+k,required=True)
        if action=='decide':
            s.add_argument('id')
            s.add_argument('status',choices=['pending','original','applied'])
        if action=='serve':
            s.add_argument('--port',type=int,default=0)
        if action=='export':
            s.add_argument('--lossless',action='store_true',help='Separate exact RGB master')
    a=parser.parse_args()
    if a.action=='new':
        from review import serve
        return serve(None,a.port)
    p=a.project.resolve()
    if a.action=='scan': scan(p,a.video)
    if a.action=='auto':
        from review import serve
        require(len(a.focus)<=400,'Review notes must fit in 400 characters.')
        require(a.sequence or a.gaze or (a.passes or 2)<=4,'Use at most four pose passes.')
        require(a.persistent or (a.passes or 2)<=4,'Use --persistent to request more than four passes.')
        if a.frames:
            require(1<=a.frames[0]<=a.frames[1]<=probe(a.video)[1],'Invalid source range.')
            require(not a.sequence or a.frames[1]-a.frames[0]>=3,'Select at least four frames for a sequence.')
        scan(p,a.video,automatic=True,sequence=a.sequence)
        start,end=a.frames or (1,load(p)['count'])
        options=dict(mode='gaze' if a.gaze else 'sequence' if a.sequence else 'astra',
                     start=start,end=end,focus=a.focus,persistent=a.persistent)
        if a.passes is not None:
            options['limit']=a.passes
        serve(p,0,options)
    if a.action=='context': context(p,a.start,a.end,a.proposed,a.original)
    if a.action=='propose': propose(p,a)
    if a.action=='decide': decide(p,a.id,a.status)
    if a.action=='export': print(export(p,load(p),lossless=a.lossless))
    if a.action=='serve':
        from review import serve
        serve(p,a.port)


if __name__=='__main__':
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as error:
        raise SystemExit(str(error))
