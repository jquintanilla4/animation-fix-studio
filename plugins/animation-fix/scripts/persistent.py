"""Bounded, on-device timing refinement. Each retained pass is independently reversible."""
from collections import deque
from datetime import datetime, timezone
from threading import Event, Lock, Thread
from uuid import uuid4
import json

import cv2 as cv
import numpy as np

from studio import frames, load, require, small, store_edit, update, export
from passes import DETAIL_FRAMES, MODEL, interpolator, ROUND_LIMIT, PERSISTENT_LIMIT
from smooth import render

TARGET = .135
GAZE_CHECK_LABELS = {'frames':'Close-up frames','closeVideo':'Close-up playback',
                     'fullFrames':'Full-shot frames','fullVideo':'Full-shot playback'}


def section_limit(state,maximum,section):
    """Share a normal round across sections, carrying unused passes forward."""
    if state['persistent']:
        return maximum
    remaining=max(0,ROUND_LIMIT-state['passes'])
    sections=state['sections']-section+1
    return min(maximum,(remaining+sections-1)//sections)


def motion(a, b):
    # RMS across tiles keeps a small moving subject visible against an empty background.
    delta = cv.absdiff(a, b)
    tiles = cv.resize(delta, (8, 6), interpolation=cv.INTER_AREA).astype(np.float32)
    return float(np.sqrt(np.mean(tiles ** 2)))


def unevenness(travel):
    a, b = travel[:-1], travel[1:]
    return np.abs(b-a)/(a+b+2)


def edge_strength(im):
    return float(np.mean(np.abs(cv.Laplacian(cv.cvtColor(im, cv.COLOR_BGR2GRAY), cv.CV_32F))))


def track_error(a, b, c):
    """Measure direction and speed changes at reliably tracked moving corners."""
    before, center, after = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (a,b,c)]
    points=cv.goodFeaturesToTrack(center,160,.008,5)
    if points is None:
        return None
    good=np.ones(len(points),dtype=bool)
    vectors=[]
    for endpoint in (before,after):
        dst,ok,err=cv.calcOpticalFlowPyrLK(center,endpoint,points,None)
        returned,valid,_=cv.calcOpticalFlowPyrLK(endpoint,center,dst,None)
        good &= ((ok[:,0]==1) & (valid[:,0]==1) & (err[:,0]<20) &
                 (np.linalg.norm((returned-points)[:,0],axis=1)<1))
        vectors.append((dst-points)[:,0])
    left,right=vectors
    travel=np.linalg.norm(left,axis=1)+np.linalg.norm(right,axis=1)
    active=good & (travel>2.5)
    if active.sum()<6:
        return None
    bend=np.linalg.norm(left+right,axis=1)/(travel+1)
    return round(float(np.percentile(bend[active],75)),4)


def intervals(m, start, end):
    require(type(start) is int and type(end) is int and 1 <= start <= end <= m['count'],
            'Choose a valid source frame range.')
    require(not any(e['status']=='pending' for e in m['edits']), 'Resolve pending proposals first.')
    ranges = []
    cursor = start
    for e in m['edits']:
        if e['end'] < start or e['start'] > end:
            continue
        require(e['status']=='applied', 'The range contains a reverted repair. Select another range or apply it first.')
        if cursor < e['start']:
            ranges.append((cursor, e['start']-1))
        ranges.append((max(start,e['start']), min(end,e['end'])))
        cursor = e['end']+1
    if cursor <= end:
        ranges.append((cursor,end))
    return ranges


def steps(m, start, end):
    # Bound memory for longer spans, keeping both sides of each transition as context.
    capacity = min(96, 120_000_000 // (m['width']*m['height'])-4)
    require(capacity>0, 'This video is too large for the local timing model.')
    result=[]
    for a,b in intervals(m,start,end):
        for lo in range(a,b+1,capacity):
            result.append((lo,min(b,lo+capacity-1)))
    return result


def writable_range(sections,index):
    """Split overlapping motion anchors once between adjacent appearance repairs."""
    plan,(a,b)=sections[index]
    if index and sections[index-1][0]==plan:
        a=(sections[index-1][1][1]+a)//2+1
    if index+1<len(sections) and sections[index+1][0]==plan:
        b=(b+sections[index+1][1][0])//2
    return a,b


def visual_capacity(m):
    capacity=140_000_000//(m['width']*m['height'])-4
    require(capacity>0,'This video exceeds the motion review memory limit.')
    return capacity


def visual_ranges(m,start,end,mode,smooth):
    capacity=visual_capacity(m)
    if mode=='sequence':
        from sequence import review_ranges
        return review_ranges(start,end,min(64 if smooth else 128,capacity))
    size=min(48 if mode=='gaze' else DETAIL_FRAMES,capacity)
    if mode=='gaze':
        require(size>=2 and m['count']>=2,'Gaze tracking needs a clip with at least two frames.')
    if start==end:return [(start,end)]
    # Balance slices to avoid lone poses whenever capacity allows it.
    length=end-start+1
    count=(length+size-1)//size
    if mode=='gaze':
        require(length>=2*count,'Insufficient memory for this gaze range.')
    return [(start+i*length//count,start+(i+1)*length//count-1) for i in range(count)]


def improve(p, m, start, end, between, stop, report, job, limit=ROUND_LIMIT):
    first, last = max(1,start-2), min(m['count'],end+2)
    images = [im for _,im in frames(p,m,True,first,last)]
    from recovery import source_profile,preservation,reason
    original=source_profile(p,m,dict(enumerate(images,first)))
    thumbs = [small(im) for im in images]
    # Do not retime across a scene boundary, or replace an intentional exact hold.
    cuts = {i for i,(a,b) in enumerate(zip(thumbs,thumbs[1:]))
            if cv.absdiff(a,b).mean() > 38 or motion(a,b)<.25}
    used = set()
    lo, hi = max(1,start-first), min(len(images)-2,end-first)
    if lo > hi:
        return m, 'No two-sided context'
    for turn in range(1,limit+1):
        if stop.is_set():
            return m, 'Stopped'
        previous = next((e for e in m['edits'] if e['start']<=start<=e['end']), None)
        v = np.array([motion(a,b) for a,b in zip(thumbs,thumbs[1:])])
        gaps = unevenness(v)
        candidates = [i for i in range(lo,hi+1) if i not in used and i-1 not in cuts and i not in cuts
                      and gaps[i-1] > TARGET and max(v[i-1:i+1]) > 2]
        candidates.sort(key=lambda i: -gaps[i-1])
        if not candidates:
            report(record=dict(start=start,end=end,turn=turn,trials=[]))
            if cuts:
                return m, 'No further candidates outside cuts or holds'
            if max(gaps[lo-1:hi])>TARGET:
                return m, 'No further safe changes'
            return m, 'Timing target reached'
        accepted = {}
        trials = []
        for i in candidates[:6]:
            if stop.is_set():
                return m, 'Stopped'
            if any(abs(i-other)<3 for other in accepted):
                continue
            report(message=f'Checking F {first+i} · pass {turn} of {limit}', turn=turn)
            # Move toward the larger transition, test a conservative and a stronger offset.
            sign = 1 if v[i] > v[i-1] else -1
            window = slice(max(0,i-2),min(len(gaps),i+1))
            old_cost = float(np.sum(gaps[window]**2))
            sharp = edge_strength(thumbs[i])
            bend = track_error(*thumbs[i-1:i+2])
            best = None
            for strength in (.58, 1.0):
                if stop.is_set():
                    return m, 'Stopped'
                offset = min(.42, gaps[i-1]/(1+gaps[i-1]))*strength
                left = i if sign==1 else i-1
                t = offset if sign==1 else 1-offset
                frame = between(images[left], images[left+1], float(t))
                require(frame.shape==images[i].shape and frame.dtype==np.uint8, 'Invalid interpolation output.')
                thumb = small(frame)
                changed = v.copy()
                changed[i-1:i+1] = [motion(thumbs[i-1],thumb), motion(thumb,thumbs[i+1])]
                new = unevenness(changed)
                cost = float(np.sum(new[window]**2))
                updated = track_error(thumbs[i-1],thumb,thumbs[i+1]) if bend is not None else None
                trial = dict(frame=first+i, offset=round(sign*offset,3), before=round(old_cost,5),
                             after=round(cost,5), trackBefore=bend,trackAfter=updated,kept=False)
                trials.append(trial)
                # Disallow smoothing by erasing detail, a new spike or motion collapse.
                if ((bend is not None and (updated is None or updated>bend+.015)) or
                    cost >= old_cost*.83 or new[i-1] >= gaps[i-1]*.8 or
                    max(new[window]) > max(gaps[window]) or
                    max(changed[i-1:i+1]) > max(v[i-1:i+1])*1.02 or
                    not .88 <= sum(changed[i-1:i+1])/sum(v[i-1:i+1]) <= 1.13 or
                    edge_strength(thumb) < sharp*.92 or
                    motion(thumb,thumbs[i]) > .58*max(v[i-1:i+1])):
                    continue
                if best is None or cost < best[0]:
                    best = (cost,frame,thumb,trial)
            if best:
                accepted[i]=best
            if len(accepted)==3:
                break
        if stop.is_set():
            return m, 'Stopped'
        for i,(_,frame,thumb,trial) in accepted.items():
            images[i],thumbs[i]=frame,thumb
            trial['kept']=True
        record=dict(start=start,end=end,turn=turn,trials=trials)
        if not accepted:
            report(record=record)
            return m, 'No safer improvement'
        guard=preservation(original,dict(enumerate(images,first)),first)
        record['sourceMotion']=guard
        if not guard['safe']:
            for t in trials:t['kept']=False
            report(record=record)
            return m,reason(guard)
        # A subrange replacement retains pixels outside the requested interval.
        a,b=(previous['start'],previous['end']) if previous else (start,end)
        def output():
            for n,im in frames(p,m,True,a,b):
                yield images[n-first] if start<=n<=end else im
        numbers = sorted(i+first for i in accepted)
        with update(p) as current:
            require(current['revision']==m['revision'], 'Project changed. Stopped before writing.')
            if previous:
                current['edits'].remove(previous)
                current['history'].append(previous)
            edit=store_edit(p,current,a,output(),count=b-a+1,box=previous['box'] if previous else [0,0,m['width'],m['height']],
                            kind=previous['kind'] if previous else 'Motion',
                            issue=previous['issue'] if previous else 'Uneven motion',
                            method='Persistent mode · RIFE',
                            note='Adjusted timing at F '+', '.join(map(str,numbers))+'. Checked adjoining transitions.',
                            status='applied',prior=previous['id'] if previous else None,
                            checks=dict(job=job,passNumber=turn,changes=[x for x in trials if x['kept']]))
            current['focus']=numbers[0]
        m=current
        used.update(accepted)
        record['edit']=edit['id']
        report(record=record,revision=m['revision'],kept=len(numbers))
    return m, 'Pass limit reached'


def observation(row):
    # Return review evidence, never the raw model transcript or filenames.
    plan=row['plan']
    verdict=row.get('verdict',{})
    result='Applied' if row.get('edit') else ('Rejected' if verdict or row.get('error') else
           'Preserved' if plan.get('action') in ('intentional','clean') and plan.get('confidence')=='high' else 'Needs review')
    if row.get('retained'):result='Provisional'
    check=row.get('metrics',{}).get('sourceMotion') or plan.get('sourceMotion')
    reason=row.get('error') or verdict.get('reason') or plan.get('issue','')
    scene={}
    for key in ('fullFrames','fullVideo'):
        evidence=(verdict or plan).get(key)
        if evidence:
            scene[key]={field:evidence[field] for field in ('decision','confidence','flagged','reason')}
    cadence=row.get('metrics',{}).get('cadence')
    timing=row.get('metrics',{}).get('turnTiming')
    if timing and not timing['safe']:
        reason=timing['reason']+' '+reason
    elif cadence and not cadence['safe']:
        reason=cadence['reason']+' '+reason
    elif check and not check['safe']:
        from recovery import reason as explanation
        reason=explanation(check)+' '+reason
        if result=='Preserved':result='Needs review'
    elif row.get('guardPassed') is False:
        reason=('The full motion still needs review. ' if not verdict.get('smooth') else 'The motion check failed. ')+reason
    elif verdict and result=='Rejected' and verdict.get('confidence') in ('medium','low'):
        reason='The comparison was inconclusive. '+reason
    return dict(frame=plan.get('frame',row.get('start')),approval=row.get('approval'),gazeScene=scene,
                gazeGoal=plan.get('goal') if plan.get('target')=='both' else None,
                coatSpans=plan.get('coatSpans',[]),halo=row.get('metrics',{}).get('halo',[]),
                parentPass=plan.get('parentPass'),refinement=plan.get('refinement'),
                cleaned=[item['frame'] for item in plan.get('cleanup',[])],
                section=row.get('section',1),turn=row.get('turn',1),
                method=plan.get('method','Motion review'),outcome=result,reason=reason,
                finding=plan.get('issue',''),confidence=verdict.get('confidence',plan.get('confidence')),
                protection=check,cadence=cadence,turnTiming=timing,projection=row.get("metrics",{}).get("projection"),playback=verdict.get("playback"),stride=plan.get('stride'),recheck=row.get('recheck',{}).get('issue',''))


def preview_turn(attempts,section):
    """Prefer a smooth, guarded refinement over its rough parent in the review UI."""
    fallback=None
    for trial in reversed(attempts):
        if trial.get('section')!=section or trial.get('edit'):break
        verdict=trial.get('verdict',{})
        if (trial.get('numericChecksPassed') and verdict.get('decision')=='better'
                and verdict.get('smooth')):
            return trial['turn']
        if fallback is None and (trial.get('retained') or
                (trial.get('metrics') and verdict.get('decision') in ('better','uncertain'))):
            fallback=trial['turn']
    return fallback


class Session:
    def __init__(self,p,render_lock,notify=None):
        self.notify=notify
        self.p=p
        self.render_lock=render_lock
        self.lock=Lock()
        self.stop=Event()
        self.state={'running':False}
        self.activity=deque(maxlen=120)
        # Reopen the last finished video audit only for the exact saved revision.
        audits=sorted((p/'runs').glob('*.json'),key=lambda file:file.stat().st_mtime_ns)
        if audits:
            try:
                last=json.loads(audits[-1].read_text())
                if (not last['running'] and last['revision']==load(p)['revision'] and
                        (last.get('output') or last.get('source')=='player' or last.get('gazeRenders'))):
                    self.state={k:v for k,v in last.items() if k!='attempts'}
                    if not self.state.get('observations'):
                        self.state['observations']=[observation(row) for row in last['attempts'] if row.get('plan')]
            except (ValueError,KeyError,OSError):
                pass

    def _log(self,text):
        # Keep short-lived steps between polls. Only publish review summaries,
        # never the CLI transcript, request or raw attempt data.
        if not text or (self.activity and self.activity[-1]['text']==text):
            return
        number=self.activity[-1]['id']+1 if self.activity else 1
        self.activity.append(dict(id=number,time=datetime.now(timezone.utc).isoformat(),text=text))

    def _snapshot(self):
        return dict(self.state,activity=list(self.activity))

    def status(self):
        with self.lock:
            return self._snapshot()

    def cancel(self,job):
        with self.lock:
            require(self.state.get('job')==job,'This run is no longer current.')
            self.stop.set()
            if self.state['running']:
                self.state['message']='Stopping after the current frame…'
                self._log(self.state['message'])
            return self._snapshot()

    def start(self,m,data,source='automatic'):
        start,end=data['start'],data['end']
        mode=data.get('mode','local')
        require(mode in {'local','astra','sequence','auto','gaze'},'Choose a review method.')
        require(MODEL.is_file() or (mode!='local' and not data.get('smooth')),'Local RIFE model missing.')
        request=None
        if mode=='auto':
            request=m.get('request')
            if 'focus' in data:
                # Feedback replaces the original note and marks for this job only.
                request=dict(focus=data['focus'],ranges=[[start,end]],
                             references=m.get('request',{}).get('references',[]))
            require(request and not data.get('smooth'),'Automatic repair requires a native-rate request.')
        require(mode!='gaze' or (not data.get('smooth') and m['count']>=2),'Gaze tracking needs multiple source-rate frames.')
        persistent=data.get('persistent',False)
        require(type(persistent) is bool,'Invalid Persistent mode setting.')
        maximum=PERSISTENT_LIMIT if persistent and mode!='astra' else ROUND_LIMIT
        limit=data.get('limit',2 if mode=='astra' else maximum)
        focus=request['focus'] if request else data.get('focus','')
        require(type(limit) is int and 1<=limit<=maximum,f'Use one to {maximum} visual passes.')
        require(isinstance(focus,str) and len(focus)<=400,'Review notes must fit in 400 characters.')
        if mode=='local':
            ranges=steps(m,start,end)
        else:
            # Validate prior decisions without imposing the local timing model's
            # memory budget on visual review. Auto sections follow planning.
            ranges=intervals(m,start,end)
            if mode=='auto':
                visual_capacity(m)  # Reject unsupported clips before sending any planning sheets.
            else:
                ranges=visual_ranges(m,start,end,mode,data.get('smooth'))
        adjustment=data.get('adjustment')
        require(not adjustment or (mode=='gaze' and len(ranges)==1),'Select one gaze section.')
        with self.lock:
            require(not self.state['running'],'A review is already running.')
            base=data.get('baseTrial')
            if base:
                require(mode=='gaze' and not adjustment and len(ranges)==1 and
                        self.state.get('job')==base['session'] and self.state.get('revision')==m['revision'],
                        'Selected pass has been superseded. Reload before giving feedback.')
            self.stop.clear()
            delivery=('pending' if self.notify else 'unlinked') if source=='player' else 'conversation'
            if mode=='local':
                delivery='offline'
            self.state=dict(running=True,job=uuid4().hex[:12],revision=m['revision'],start=start,end=end,
                            source=source,delivery=delivery,persistent=persistent,
                            message='Planning the repair…' if mode=='auto' else 'Reading frames…',
                            kept=0,passes=0,mode=mode,limit=limit,focus=focus,
                            sections=len(ranges),section=1,smooth=bool(data.get('smooth')),flags=[],samples=0,observations=[])
            if adjustment:self.state['adjustment']=adjustment
            if base:self.state['baseTrial']=base
            if data.get('savedCut'):self.state['savedCut']=True
            self.activity.clear()
            self._log(self.state['message'])
            self.state['created']=self.activity[0]['time']
            Thread(target=self.run,args=(m,ranges,bool(data.get('smooth')),request),daemon=True).start()
            return self._snapshot()

    def run(self,m,ranges,smooth,request):
        audit=dict(initial=m['revision'],attempts=[])
        file=self.p/'runs'/(self.state['job']+'.json')
        def save():
            tmp=file.with_suffix('.tmp')
            tmp.write_text(json.dumps(audit,indent=2))
            tmp.replace(file)
        def report(record=None,kept=0,**fields):
            with self.lock:
                if fields.get('running') is False:
                    audit.update(self.state,**fields)
                    self._log(fields['message'])
                    return
                if fields.get('finding') and fields['finding']!=self.state.get('finding'):
                    self._log(fields['finding'])
                for key,check in fields.get('gazeChecks',{}).items():
                    if check in ('passed','flagged','failed','cancelled') and check!=self.state.get('gazeChecks',{}).get(key):
                        self._log(f'{GAZE_CHECK_LABELS.get(key,key)} · {check}')
                self.state.update(fields)
                self.state['kept']+=kept
                if record:
                    audit['attempts'].append(record)
                    self.state['passes']+=1
                    if 'plan' in record:
                        row=observation(record)
                        self.state['observations']=[*self.state['observations'],row]
                        self._log(f"Pass {row['turn']} · {row['outcome']} · {row['reason']}")
                        self.state['finding']=record['plan']['issue']
                        self.state['verdict']=record.get('verdict',{}).get('reason','')
                        if 'recheck' in record:
                            self.state['finding']=record['recheck']['issue']
                            self._log(self.state['finding'])
                        for key in ('wide','plan','firstComparison','verdict','fullDrawingVerdict','recheck'):
                            proof=record.get(key,{}).get('video')
                            if proof:
                                self.state['samples']+=proof['samples']
                                self.state['fps']=proof['fps']
                        scene=record.get('verdict',{}).get('fullVideo',{}).get('video')
                        if scene:
                            self.state['samples']+=scene['samples']
                self._log(fields.get('message'))
                audit.update(self.state)
            if record:
                save()
        try:
            file.parent.mkdir(exist_ok=True)
            with self.lock:
                audit.update(self.state)
            save()
            self.work(m,ranges,smooth,audit,report,request)
            save()
            if audit['delivery']=='pending':
                with self.lock:
                    self.state['message']='Queuing the chat report…'
                    self._log(self.state['message'])
                try:
                    audit['delivery']=self.notify(audit)
                except Exception:
                    audit['delivery']='failed'
                save()
        except Exception as error:
            audit.update(running=False,message='Review stopped. '+str(error),delivery='failed')
        finally:
            with self.lock:
                self.state.update({k:v for k,v in audit.items() if k!='attempts'})
                self.state['running']=False

    def work(self,m,ranges,smooth,audit,report,request):
        try:
            with self.render_lock:
                if request:
                    import astra
                    if request['focus'] or request['references']:
                        report(message='Matching the repair request to the source frames…')
                    plans=astra.plan_repairs(self.p,dict(m,request=request),self.p/'runs'/self.state['job']/'plan',self.stop,
                                             maximum=self.state['limit'])
                    require(not self.stop.is_set(),'Stopped')
                    require(load(self.p)['revision']==m['revision'],'Project changed. Review stopped.')
                    # Subdivide each requested interval independently. Never bridge the gaps.
                    sections=[(i,span) for i,plan in enumerate(plans) for span in
                              visual_ranges(m,plan['start'],plan['end'],plan['mode'],smooth)]
                    report(ranges=plans,rangeIndex=0,sections=len(sections))
                else:
                    plans=[{key:self.state[key] for key in ('mode','start','end','limit')}]
                    sections=[(0,span) for span in ranges]
                if self.state['mode']!='local':
                    between=None
                    import astra,sequence,gaze
                    flags=[]
                    for section,(i,(a,b)) in enumerate(sections,1):
                        require(not self.stop.is_set(),'Stopped')
                        limit=section_limit(self.state,plans[i]['limit'],section)
                        if not limit:
                            flags.append(dict(start=a,end=b,frame=None,reason='Not reviewed · four-pass round limit reached'))
                            report(flags=list(flags))
                            continue
                        options=dict(plans[i],limit=limit)
                        engine={'sequence':sequence,'astra':astra,'gaze':gaze}[options['mode']]
                        if engine is not gaze and between is None and MODEL.is_file():
                            between=interpolator(MODEL)
                        focus=options.pop('instruction',self.state['focus'])
                        review={'sequence':'Motion','astra':'Drawing','gaze':'Gaze'}[options['mode']]
                        span=f'frame {a}' if a==b else f'frames {a}–{b}'
                        budget='one pass' if limit==1 else f'up to {limit} passes'
                        report(**options,rangeIndex=i,section=section,message=f'{review} review for {span} · {budget}')
                        with astra.reference_material(self.p,m):
                            extra=({k:self.state[k] for k in ('adjustment','baseTrial','savedCut') if k in self.state}
                                   if engine is gaze else {})
                            if engine is sequence and len(sections)>1:
                                writable=writable_range(sections,section-1)
                                if writable!=(a,b):extra['custom_range']=writable
                            reason=engine.run(self.p,m,a,b,smooth,between,self.stop,report,
                                              self.state['job'],limit,focus,section,**extra)
                        m=load(self.p)
                        require(m['revision']==self.state['revision'],'Project changed. Review stopped.')
                        if reason!='Astra found no further defect':
                            target=audit['attempts'][-1].get('plan',{}).get('frame') if audit['attempts'] else None
                            if type(target) not in (int,float) or not a<=target<=b:
                                target=None
                            flag=dict(start=a,end=b,frame=target,reason=reason)
                            preview=preview_turn(audit['attempts'],section)
                            if preview:flag.update(preview=f"trial/{self.state['job']}/{section}/{preview}")
                            flags.append(flag)
                            report(flags=list(flags))
                    require(not self.stop.is_set(),'Stopped')
                    report(message='Exporting accepted repairs…' if self.state['kept'] else 'Saving comparison · no new edits…')
                    target=render(self.p,m,MODEL,cancel=self.stop.is_set) if smooth else export(self.p,m)
                    require(not self.stop.is_set(),'Stopped')
                    applied=any(e['status']=='applied' for e in m['edits'])
                    outcome=('Repairs included' if self.state['kept'] else 'Earlier edits only' if applied
                             else 'Interpolation only' if smooth else 'No repairs applied')
                    summary='Export ready' if self.state['kept'] else outcome
                    if flags:summary+=f" · {len(flags)} section{'s' if len(flags)!=1 else ''} to check"
                    report(running=False,message=summary,output=target.name,exportKind=outcome)
                    return
                between=interpolator(MODEL)
                results=[]
                maximum=self.state['limit']
                for section,(a,b) in enumerate(ranges,1):
                    if self.stop.is_set():
                        break
                    limit=section_limit(self.state,maximum,section)
                    if not limit:
                        results.append('Remaining sections not reviewed · four-pass round limit reached')
                        break
                    report(section=section,limit=limit)
                    require(load(self.p)['revision']==m['revision'],'Project changed. Review stopped.')
                    m,reason=improve(self.p,m,a,b,between,self.stop,report,self.state['job'],limit)
                    results.append(reason)
                if smooth and self.state['kept'] and not self.stop.is_set():
                    report(message='Rebuilding the double-rate comparison…')
                    render(self.p,m,MODEL,cancel=self.stop.is_set)
                reason='Stopped' if self.stop.is_set() else ' · '.join(dict.fromkeys(results))
                report(running=False,message=reason)
        except Exception as error:
            report(running=False,message='Stopped' if self.stop.is_set() else 'Review stopped. '+str(error))
