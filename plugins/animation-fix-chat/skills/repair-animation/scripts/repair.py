"""Process video in the host workspace. Only missing Python packages need a download."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess as sp
from uuid import uuid4


def check(ok,message):
    if not ok:
        raise ValueError(message)


def inspect(path):
    stream=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','V:0',
        '-show_entries','stream=avg_frame_rate,width,height:frame=best_effort_timestamp_time',
        '-of','json',str(path)]))
    s=stream['streams'][0]
    rate=Fraction(s['avg_frame_rate'])
    times=np.array([float(x['best_effort_timestamp_time']) for x in stream['frames']])
    check(len(times)>=3 and np.max(abs(times-times[0]-np.arange(len(times))/float(rate)))<.002,
          'Expected at least three frames at constant frame rate.')
    check(s['width']%2==s['height']%2==0,'Even source dimensions required.')
    return dict(rate=str(rate),count=len(times),width=s['width'],height=s['height'])


def read(p,m,a,b):
    cap=cv2.VideoCapture(str(p/'source.mp4'))
    try:
        if a>1:check(cap.set(cv2.CAP_PROP_POS_FRAMES,a-1),'Seek failed.')
        applied={e['frame']:e for e in m['edits'] if e['status']=='accepted'}
        for n in range(a,b+1):
            ok,frame=cap.read()
            check(ok and frame.shape[:2]==(m['height'],m['width']),'Source decode failed.')
            fixed=cv2.imread(str(p/(applied[n]['id']+'.png'))) if n in applied else frame
            check(fixed is not None,'Missing edit.')
            yield n,frame,fixed
    finally:
        cap.release()


def encode(p,m,path,images,count,compare=False,audio=False):
    args=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',
          f"{m['width']*(2 if compare else 1)}x{m['height']}",'-framerate',m['rate'],'-i','pipe:0']
    if audio:args+=['-i',str(p/'source.mp4'),'-map','0:v:0','-map','1:a:0?','-c:a','aac']
    args+=['-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-movflags','+faststart',str(path)]
    with sp.Popen(args,stdin=sp.PIPE) as ff:
        for f in images:ff.stdin.write(f.tobytes())
        ff.stdin.close()
        check(ff.wait()==0,'Encoding failed.')
    info=inspect(path)
    check((info['count'],info['rate'])==(count,m['rate']),'Output timing mismatch.')
    print(path)


def normalize_ranges(ranges, count):
    check(isinstance(ranges,list) and len(ranges)<=64,'Choose up to 64 ranges.')
    for pair in ranges:
        check(isinstance(pair,list) and len(pair)==2 and all(type(n) is int for n in pair)
              and 1<=pair[0]<=pair[1]<=count,'Invalid source range.')
    merged=[]
    for first,last in sorted(ranges):
        if merged and first<=merged[-1][1]:
            merged[-1][1]=max(last,merged[-1][1])
        else:
            merged.append([first,last])
    return merged


def review_sections(ranges):
    spans=[]
    for first,last in ranges:
        while last-first>=24:
            spans.append([first,first+23])
            first=min(first+22,last-3)
        spans.append([first,last])
    return spans


def snapshot(m):
    latest=next(reversed(m.get('feedback',[])),{})
    active=[e['id'] for e in m['edits'] if e['status']=='accepted']
    undo=next((e.get('group',e['id']) for e in reversed(m['edits']) if e['status']=='accepted'),None)
    return dict(last_edit=undo,revision=m['revision'],count=m['count'],fps=float(Fraction(m['rate'])),
                ranges=latest.get('ranges',[]),status=latest.get('status','ready'),
                applied_frames=len(active),changed_frames=len(set(latest.get('changes',active)).intersection(active)),
                flags=len(latest.get('flags',m['flags'])))


def check_scope(m,first,last):
    for request in reversed(m.get('feedback',[])):
        if request['status']=='reviewing':
            ranges=request.get('ranges',[[request['first'],request['last']]])
            check(any(a<=first<=last<=b for a,b in ranges),'Outside the current repair ranges.')
            break


def run(a):
    global cv2, np
    if a.action in ('start', 'window', 'refs', 'try', 'gaze', 'sequence', 'stride', 'bridge', 'pace', 'drive', 'halo', 'refine', 'finish', 'screen'):
        from media_runtime import ensure_media
        ensure_media()
        import cv2
        import numpy as np
    p=a.project
    if a.action == 'screen':
        import turn
        print(json.dumps(turn.screen(p/'check.mp4', False), indent=2))
        return
    log=p/'changes.json'
    if a.action=='start':
        m=inspect(a.source)
        p.mkdir(parents=True,exist_ok=False)
        import shutil
        shutil.copyfile(a.source,p/'source.mp4')
        m.update(edits=[],flags=[],sections=[[i,min(i+23,m['count'])] for i in range(1,m['count']+1,24)])
    else:
        m=json.loads(log.read_text())
    if a.action=='state':
        print(json.dumps(snapshot(m)))
        return
    if a.action in ('feedback','request'):
        check(m.get('revision')==a.revision,'This comparison is out of date. Open the current version.')
        check(not any(e['status']=='pending' for e in m['edits']),'Resolve the current proposal first.')
        check(not any(r['status']=='reviewing' for r in m.get('feedback',[])),
              'A repair is in progress. Finish the active review before starting another.')
        check(0<len(a.note.strip())<=400,'Invalid feedback.')
        marks=normalize_ranges(a.ranges if a.action=='request' else [[a.first,a.last]],m['count'])
        ranges=marks or [[1,m['count']]]
        request=dict(first=ranges[0][0],last=ranges[-1][1],ranges=ranges,automatic=not marks,
                     note=a.note.strip(),revision=a.revision,
                     sections=review_sections(ranges),status='reviewing',
                     acceptedBefore=[e['id'] for e in m['edits'] if e['status']=='accepted'],
                     flagsBefore=len(m['flags']))
        m.setdefault('feedback',[]).append(request)
        print(json.dumps(request))
    if a.action=='window':
        check(1<=a.first<=a.last<=m['count'] and a.last-a.first<24,'Select up to 24 frames.')
        lo,hi=max(1,a.first-8),min(m['count'],a.last+8)
        encode(p,m,p/'motion.mp4',(f for _,_,f in read(p,m,lo,hi)),hi-lo+1)
        print('First source frame',lo,'through',hi)
        return
    if a.action=='gaze':
        from threading import Event
        from iris import track,shift
        check_scope(m,a.first,a.last)
        check(not any(e['status']=='pending' for e in m['edits']),'Finish candidate review first.')
        check(1<=a.first<a.last<=m['count'] and a.last-a.first<48,'Choose 2–48 frames.')
        lo,hi=max(1,a.first-4),min(m['count'],a.last+4)
        check((hi-lo+1)*m['width']*m['height']<140_000_000,'Choose a shorter window.')
        seq={k:f for k,_,f in read(p,m,lo,hi)}
        poses=track(seq,a.first,a.last,a.spans,Event())
        check(all(abs(v[-1])*a.strength<=.30*(v[1]-v[0]) for v in poses.values()),
              'Shift too large for the visible eye.')
        patches={n:shift(seq[n],pose,a.strength) for n,pose in poses.items()}
        check(all(np.any(frame!=seq[n]) for n,(frame,_) in patches.items()),'No visible change.')
        group=uuid4().hex[:12]
        m.setdefault('gazeChecks',{})[group]=dict(target=a.target,spans=a.spans,strength=a.strength)
        for n,(frame,box) in patches.items():
            eid=uuid4().hex[:12]
            check(cv2.imwrite(str(p/(eid+'.png')),frame),'Candidate write failed.')
            m['edits'].append(dict(frame=n,id=eid,group=group,issue='Align '+a.target+' iris',
                                   status='pending',box=box,clipFirst=lo))
        pairs=(np.hstack([f,patches[k][0] if k in patches else f]) for k,f in seq.items())
        encode(p,m,p/'check.mp4',pairs,hi-lo+1,compare=True)
        print('Review group',group,'from frame',lo)
    if a.action in ('sequence','pace','stride','bridge','drive','halo','refine'):
        import recovery,tempo,halo,refinement,coat
        from trajectory import candidate
        from threading import Event
        pending=[e for e in m['edits'] if e['status']=='pending']
        if a.action=='refine':
            info=m.get('motionGroups',{}).get(a.group)
            check(info and pending and all(e.get('group')==a.group for e in pending),
                  'Choose the current pending motion group.')
            a.first,a.last=info['range']
            a.box=info['box']
        else:
            check(not pending,'Finish candidate review first.')
        check_scope(m,a.first,a.last)
        size=128 if a.action in ('stride','drive','halo','refine') else 64 if a.action=='pace' else 24
        check(1<=a.first<a.last<=m['count'] and 3<=a.last-a.first<size,f'Choose 4–{size} frames.')
        lo,hi=max(1,a.first-8),min(m['count'],a.last+8)
        check((hi-lo+1)*m['width']*m['height']<140_000_000,'Choose a shorter window.')
        source=recovery.profile({k:f for k,f,_ in read(p,m,lo,hi)})
        seq={k:f for k,_,f in read(p,m,lo,hi)}
        box=getattr(a,"box",None) or [0,0,m['width'],m['height']]
        x,y,w,h=box
        check(0<=x<x+w<=m['width'] and 0<=y<y+h<=m['height'],'Invalid box.')
        pace=None
        if a.action in ('stride','bridge','drive','halo','refine'):
            thumbs=[cv2.resize(f,(96,54)) for f in seq.values()]
            check(all(cv2.absdiff(l,r).mean()<=38 for l,r in zip(thumbs,thumbs[1:])),'Possible cut. Review each shot separately.')
            if a.action=='refine':
                import turn,projection
                parent=seq.copy()
                for edit in pending:
                    k=edit['frame']
                    im=cv2.imread(str(p/(edit['id']+'.png')))
                    check(a.first<=k<=a.last and im is not None and im.shape==seq[k].shape,
                          'Missing provisional frame or invalid range.')
                    parent[k]=im
                plan=dict(box=box,landings=info['landings'],frontalRun=a.frontal,
                          stride=m.get('strideChecks',{}).get(a.group,{}),
                          driveMetrics=m.get('projectionChecks',{}).get(a.group),
                          refinedFrames=info.get('refinedFrames',{}),refinement=info.get('refinement'))
                review=refinement.request(dict(coreImproved=True,confidence='high',turnFrames=a.turn,
                                          haloFrames=a.halo,jitterFrames=a.jitter),a.first,a.last)
                review=refinement.remaining(review,plan)
                check(review,'No new issues for refinement.')
                result,notes=refinement.refine(seq,parent,a.first,a.last,plan,review,m,Event())
            elif a.action=='halo':
                result=seq
            elif a.action=='drive':
                import projection,turn
                event=projection.detect(seq,a.first,a.last)
                if not event or projection.already_applied(m,event):
                    print('No untreated frontal motion dip with stable steps and sufficient context.')
                    return
                result=projection.apply(seq,event,a.amount*projection.strength(event),Event())
                fit=projection.evaluate(seq,result,event)
                original={k:f for k,f,_ in read(p,m,lo,hi)}
                fps=float(Fraction(m['rate']))
                fit['cadence']=recovery.pace_check(recovery.rhythm(original),result,fps)
                fit['turnTiming']=turn.playback(turn.signature(original),result,lo,fps)
                del original
                print(json.dumps(fit))
                check(all(row and row['safe'] for row in (fit,fit['cadence'],fit['turnTiming'])),
                      'Could not verify more motion with steady contacts and original turn timing.')
            elif a.action=='stride':
                pair=recovery.match(dict(landings=a.landings,repeat=a.repeat),seq,a.first,a.last)
                check(pair,'Need two consecutive repeated supports with stable surrounding steps.')
                donor=recovery.edge_cycle(seq,a.first,a.last,pair,m['count'])
                check(donor,'No matching edge step. Use a local crossing repair to preserve pace.')
                result,fit=recovery.stride(seq,a.first,a.last,pair,tempo.interpolate,Event(),donor)
                result,fit['cleanup']=recovery.clear_fragments(seq,result,a.first,a.last,Event())
                import turn
                original={k:f for k,f,_ in read(p,m,lo,hi)}
                rhythm=recovery.rhythm(original)
                timing=turn.playback(turn.signature(original),result,lo,float(Fraction(m['rate'])))
                if timing:
                    fit['turnTiming']=timing
                    check(timing['safe'],timing['reason'])
                del original
                fit['cadence']=recovery.pace_check(rhythm,result,Fraction(m['rate']))
                print(json.dumps(fit))
                if fit['cadence']:check(fit['cadence']['safe'],fit['cadence'].get('reason','Check the cadence.'))
            else:
                key=None
                if a.image:
                    generated=cv2.imread(str(a.image))
                    check(generated is not None and a.frame in seq,'Missing pose.')
                    hh,ww=generated.shape[:2]
                    check(abs((ww/hh)/(m['width']/m['height'])-1)<.045,'Framing changed.')
                    key=seq[a.frame].copy()
                    key[y:y+h,x:x+w]=cv2.resize(generated,(m['width'],m['height']))[y:y+h,x:x+w]
                result=recovery.bridge(seq,a.first,a.last,a.frame,tempo.interpolate,Event(),key)
        elif a.action=='pace':
            import tempo,cadence
            event=tempo.detect(seq,m,a.first,a.last)
            clock=tempo.clock_for(event,a.first,a.last,a.amount) if event else None
            if clock is None:
                print('No reliable local pace change.')
                return
            thumbs=[cv2.resize(f,(96,54)) for f in seq.values()]
            check(all(cv2.absdiff(l,r).mean()<=38 for l,r in zip(thumbs,thumbs[1:])),'Possible cut. Review each shot separately.')
            timed=cadence.respace(seq,clock,tempo.interpolate,Event())
            plan=dict(box=box,rebuild=[],landings=[],easeTiming=True)
            result=candidate(timed,a.first,a.last,plan,None,Event(),.92,0,0)
            pace=dict(event=tempo.brief(event),metrics=tempo.evaluate(seq,result,a.first,a.last,clock,event))
            print(json.dumps(pace))
            check(pace['metrics']['safe'],'Pace correction could not blend safely.')
        else:
            plan=dict(box=box,rebuild=[],compression=a.compression,landings=a.landings)
            result=candidate(seq,a.first,a.last,plan,None,Event(),a.strength,.12,.6)
        originals=((k,src) for k,src,_ in read(p,m,a.first,a.last)
                   if a.action=='halo' or not np.array_equal(seq[k],result[k]))
        result,restored=halo.clean(originals,result,Event(),review['haloFrames'] if a.action=='refine' else ())
        fabric=[]
        if a.action=='halo':
            result,fabric=refinement.restore_fabric(result,m,a.first,a.last,tempo.interpolate,Event())
            if fabric:print(json.dumps(dict(fabric=fabric)))
        result,spans=coat.repair(result,a.first,a.last,Event())
        if a.action=='refine':
            spans=m.get('coatChecks',{}).get(a.group,[])+spans
            fabric=list((plan.get('refinement') or {}).get('fabric',[]))
            isolated=refinement.edge_targets(review,m.get('haloChecks',{}).get(a.group,[]),restored,plan['refinedFrames'])
            isolated=coat.uncovered(isolated,spans)
            if isolated:
                result,notes['edgeFrames']=refinement.mend_edges(result,isolated,a.first,a.last,tempo.interpolate,Event(),fabric)
            if fabric:notes['fabric']=fabric
            check(any(not np.array_equal(f,parent[k]) for k,f in result.items()),
                  'No supported refinement. The original proposal is still pending.')
            original={k:f for k,f,_ in read(p,m,lo,hi)}
            fps=float(Fraction(m['rate']))
            notes.update(parent=a.group,turnTiming=turn.playback(turn.signature(original),result,lo,fps),
                         cadence=recovery.pace_check(recovery.rhythm(original),result,fps) if a.frontal or plan['stride'] else None)
            del original
            if notes.get('projection'):
                notes['projection']=projection.evaluate(parent,result,notes['projection'])
                check(notes['turnTiming'] and notes['cadence'],'Unable to verify the turn and step timing.')
            for key in ('projection','turnTiming','cadence'):
                check(not notes.get(key) or notes[key]['safe'],'Refinement failed the '+key+' check.')
            print(json.dumps(notes))
        initial={}
        if a.action=='stride':
            stride_plan=dict(frontalRun=bool(fit.get('turnLocked')),coatSpans=spans)
            result,initial=refinement.prepare_stride(result,a.first,a.last,stride_plan,m,restored,tempo.interpolate,Event())
            fabric=initial.get('fabric',[])
            if initial.get('projection'):
                initial['cadence']=recovery.pace_check(rhythm,result,Fraction(m['rate']))
                initial['turnTiming']=turn.playback(turn.signature({k:f for k,f,_ in read(p,m,lo,hi)}),
                                                    result,lo,float(Fraction(m['rate'])))
                check(all(r and r['safe'] for r in (initial['cadence'],initial['turnTiming'])),
                      'Cannot confirm stable footfalls and turn timing.')
            if initial:print(json.dumps(initial))
        if spans:print(json.dumps(dict(coatSpans=spans)))
        if restored:
            print(json.dumps(dict(halo=restored)))
        elif a.action=='halo' and not (fabric or spans):
            print('No supported composite halo detected. No soft fabric edge found.')
            return
        guard=recovery.preservation(source,result,lo)
        check(guard['safe'],recovery.reason(guard))
        group=uuid4().hex[:12]
        m.setdefault('sourceChecks',{})[group]=guard
        if a.action in ('stride','sequence','bridge'):
            m.setdefault('motionGroups',{})[group]=dict(range=[a.first,a.last],box=box,landings=getattr(a,'landings',[]))
        if initial:
            m.setdefault('refinements',{})[group]=initial
            m['motionGroups'][group].update(refinement=initial,refinedFrames=dict(haloFrames=initial.get('edgeFrames',[])))
            if initial.get('projection'):m.setdefault('projectionChecks',{})[group]=initial['projection']
        if a.action=='refine':
            m.setdefault('refinements',{})[group]=notes
            m['motionGroups'][group]=dict(info,refinedFrames=refinement.completed(plan,notes,review),refinement=notes)
            if plan.get('driveMetrics'):m.setdefault('projectionChecks',{})[group]=plan['driveMetrics']
            if notes.get('projection'):m.setdefault('projectionChecks',{})[group]=notes['projection']
            if plan['stride']:m.setdefault('strideChecks',{})[group]=plan['stride']
            merged={r['frame']:r for r in m.get('haloChecks',{}).get(a.group,[])+restored}
            restored=[merged[k] for k in sorted(merged)]
            for e in pending:e['status']='provisional'
        if spans:m.setdefault('coatChecks',{})[group]=spans
        if fabric:m.setdefault('fabricChecks',{})[group]=fabric
        if restored:m.setdefault('haloChecks',{})[group]=restored
        if a.action=='drive':m.setdefault('projectionChecks',{})[group]=fit
        if a.action=='stride':m.setdefault('strideChecks',{})[group]=fit
        for k,f in result.items():
            if np.array_equal(seq[k],f):continue
            eid=uuid4().hex[:12]
            check(cv2.imwrite(str(p/(eid+'.png')),f),'Candidate write failed.')
            m['edits'].append(dict(frame=k,id=eid,group=group,issue=a.note,status='pending',box=box,clipFirst=lo))
        check(any(e.get('group')==group for e in m['edits']),'No change.')
        pairs=(np.hstack([f,result[k]]) for k,f in seq.items())
        encode(p,m,p/'check.mp4',pairs,hi-lo+1,compare=True)
        if pace:
            m.setdefault('paceChecks',{})[group]=pace
        print('Review group',group,'from frame',lo)
    if a.action in ('refs','try'):
        n=a.frame
        check(1<n<m['count'],'Two-sided context required.')
        lo,hi=max(1,n-8),min(m['count'],n+8)
        seq={k:f for k,_,f in read(p,m,n-1,n+1)}
        if a.action=='refs':
            for i,im in seq.items():check(cv2.imwrite(str(p/f'F{i}.png'),im),'Reference write failed.')
            return
        check(not any(e['status']=='pending' for e in m['edits']),'Resolve previous candidate first.')
        check_scope(m,n,n)
        x,y,w,h=a.box
        check(0<=x<x+w<=m['width'] and 0<=y<y+h<=m['height'],'Invalid box.')
        replacement=cv2.imread(str(a.image))
        check(replacement is not None,'Unreadable replacement.')
        rh,rw=replacement.shape[:2]
        base=seq[n]
        if (rw,rh)!=(w,h):
            check(abs((rw/rh)/(m['width']/m['height'])-1)<.04,'Framing changed.')
            replacement=cv2.resize(replacement,(m['width'],m['height']))[y:y+h,x:x+w]
        result=base.copy()
        result[y:y+h,x:x+w]=replacement
        check(np.any(result!=base),'No change.')
        import recovery
        source=recovery.profile({k:f for k,f,_ in read(p,m,lo,hi)})
        guard=recovery.preservation(source,{k:result if k==n else f for k,_,f in read(p,m,lo,hi)},lo)
        check(guard['safe'],recovery.reason(guard))
        eid=uuid4().hex[:12]
        m.setdefault('sourceChecks',{})[eid]=guard
        check(cv2.imwrite(str(p/(eid+'.png')),result),'Candidate write failed.')
        pairs=(np.hstack([f,result if k==n else f]) for k,_,f in read(p,m,lo,hi))
        encode(p,m,p/'check.mp4',pairs,hi-lo+1,compare=True)
        m['edits'].append(dict(frame=n,id=eid,issue=a.note,status='pending',box=a.box,clipFirst=lo))
    if a.action in ('accept','reject','undo'):
        if a.action=='undo' and getattr(a,'revision',None):
            check(m['revision']==a.revision,'This comparison is out of date. Open the current version.')
        edits=[e for e in m['edits'] if e.get('group',e['id'])==a.id]
        check(edits,'Unknown edit or group.')
        for edit in edits:
            check_scope(m,edit['frame'],edit['frame'])
            if a.action=='undo':
                check(not any(e['status']=='pending' for e in m['edits']),'Finish candidate review first.')
                check(edit['status']=='accepted','Only current edits can be undone.')
                edit['status']='undone'
                for e in m['edits']:
                    if e['id']==edit.get('prior'):e['status']='accepted'
            else:
                check(edit['status']=='pending','Already reviewed.')
                if a.action=='accept':
                    for e in m['edits']:
                        if e['frame']==edit['frame'] and e['status']=='accepted':
                            edit['prior']=e['id']
                            e['status']='replaced'
                edit.update(status=a.action+'ed',review=a.note)
    if a.action=='flag':
        m['flags'].append(dict(frame=a.frame,note=a.note))
    if a.action=='finish':
        check(not any(e['status']=='pending' for e in m['edits']),'Finish candidate review first.')
        for compare,name in [(False,'repaired.mp4'),(True,'comparison.mp4')]:
            images=(np.hstack([o,f]) if compare else f for _,o,f in read(p,m,1,m['count']))
            encode(p,m,p/name,images,m['count'],compare,True)
        for request in m.get('feedback',[]):
            if request['status']=='reviewing':
                request.update(status='exported',changes=[e['id'] for e in m['edits'] if e['status']=='accepted'
                    and e['id'] not in request['acceptedBefore']],flags=m['flags'][request['flagsBefore']:])
    if a.action!='finish' or 'revision' not in m:
        m['revision']=uuid4().hex
    tmp=log.with_suffix('.tmp')
    tmp.write_text(json.dumps(m,indent=2))
    tmp.replace(log)
    if a.action in ('start', 'finish'):
        from project_history import CHAT, retain
        retain(p, CHAT, register=a.action == 'start')
    if a.action in ('start','finish'):
        print(json.dumps(snapshot(m)))
    print(log)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('project',type=Path)
    actions=cli.add_subparsers(dest='action',required=True)
    actions.add_parser('start').add_argument('source',type=Path)
    actions.add_parser('finish')
    actions.add_parser('state',help='Read the active revision and review scope without changing it.')
    request=actions.add_parser('request',help='Begin a chat or UI repair on the current revision.')
    request.add_argument('revision')
    request.add_argument('ranges',type=json.loads,help='JSON [[first,last], ...] or [] for automatic scope.')
    request.add_argument('note')
    gaze=actions.add_parser('gaze',help='Propose a tracked horizontal iris correction.')
    gaze.add_argument('first',type=int)
    gaze.add_argument('last',type=int)
    gaze.add_argument('target',choices=['screen-left','screen-right'])
    gaze.add_argument('spans',type=json.loads,help='JSON lists of visible eye landmarks, split at blinks.')
    gaze.add_argument('--strength',type=float,choices=[.72,1.,1.2],default=1.)
    actions.add_parser('screen', help='Check timing and motion in the current comparison.')
    feedback=actions.add_parser('feedback')
    feedback.add_argument('revision')
    feedback.add_argument('first',type=int)
    feedback.add_argument('last',type=int)
    feedback.add_argument('note')
    for command in ('stride','bridge'):
        action=actions.add_parser(command)
        action.add_argument('first',type=int)
        action.add_argument('last',type=int)
        action.add_argument('note')
        if command=='stride':
            action.add_argument('--repeat',type=int,nargs=2,required=True)
            action.add_argument('--landings',type=int,nargs='+',required=True)
        else:
            action.add_argument('frame',type=int)
            action.add_argument('--image',type=Path)
            action.add_argument('--box',type=int,nargs=4)
    refine=actions.add_parser('refine')
    refine.add_argument('group')
    refine.add_argument('--frontal',action='store_true')
    for item in ('turn','halo','jitter'):
        refine.add_argument('--'+item,nargs='+',type=int,default=[])
    refine.set_defaults(note='Refine a provisional motion repair')
    halo=actions.add_parser('halo')
    halo.add_argument('first',type=int)
    halo.add_argument('last',type=int)
    halo.set_defaults(note='Restore the background outside the edited silhouette')
    drive=actions.add_parser('drive')
    drive.add_argument('first',type=int)
    drive.add_argument('last',type=int)
    drive.add_argument('--amount',type=float,choices=[1,.65],default=1)
    drive.set_defaults(note='Ease in extra limb swing during a front-facing turn')
    pace=actions.add_parser('pace')
    pace.add_argument('first',type=int)
    pace.add_argument('last',type=int)
    pace.add_argument('--amount',type=float,choices=[1,.6],default=1)
    pace.set_defaults(note='Eased speed change at both ends')
    seq=actions.add_parser('sequence')
    seq.add_argument('first',type=int)
    seq.add_argument('last',type=int)
    seq.add_argument('note')
    seq.add_argument('--box',type=int,nargs=4)
    seq.add_argument('--landings',type=int,nargs='+',default=[])
    seq.add_argument('--compression',action='store_true')
    seq.add_argument('--strength',type=float,choices=[.9,1.35,1.8],default=1.8)
    window=actions.add_parser('window')
    window.add_argument('first',type=int)
    window.add_argument('last',type=int)
    for name in ('refs','try','accept','reject','undo','flag'):
        cmd=actions.add_parser(name)
        if name in ('refs','try','flag'):cmd.add_argument('frame',type=int)
        else:cmd.add_argument('id')
        if name=='undo':cmd.add_argument('--revision')
        if name=='try':
            cmd.add_argument('image',type=Path)
            cmd.add_argument('box',type=int,nargs=4)
        if name not in ('refs','undo'):cmd.add_argument('note')
    from project_history import in_use
    args = cli.parse_args()
    with in_use(args.project):
        if args.action=='start':
            run(args)
        else:
            # Serialize chat and component requests before checking their revisions.
            import fcntl,os
            directory=os.open(args.project,os.O_RDONLY)
            try:
                fcntl.flock(directory,fcntl.LOCK_EX)
                run(args)
            finally:
                os.close(directory)
