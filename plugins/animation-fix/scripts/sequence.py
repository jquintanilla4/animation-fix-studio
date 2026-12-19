"""Persistent, whole-interval motion repair. Source coordinates are one-based."""
import json
import cv2 as cv
import numpy as np
import astra
import shot_tool
import cadence
import tempo
import recovery
import turn as turn_motion
import motion
import projection
import halo
import coat
import refinement
from studio import require, load, frames, write_image, update, store_edit
from smooth import midpoint_key, render
from trajectory import CUT_THRESHOLD, candidate, peak_change

PLAN=dict(frontalRun="boolean",repeat='array',target='integer',repairBox='array',correction='string',exchange='array',landings='array',compression='boolean',issue='string',motion='string',contacts='string',box='array',rebuild='array',
          action=['rebuild','smooth','cadence','clean','intentional','uncertain'],confidence=['high','medium','low'])
DECISION=dict(exchange='array',decision=['better','worse','uncertain'],reason='string',
              smooth='boolean',contacts='string',confidence=['high','medium','low'],rebuild='array')


def framing(seq):
    h,w=next(iter(seq.values())).shape[:2]
    total=np.zeros((180,320),np.float32)
    prev=None
    for f in seq.values():
        g=cv.cvtColor(cv.resize(f,(320,180),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
        if prev is not None:
            total+=np.maximum(cv.absdiff(prev,g).astype(np.float32)-25,0)
        prev=g
    def span(weights,size):
        if not weights.sum():return 0,size
        cum=np.cumsum(weights)/weights.sum()
        a,b=np.searchsorted(cum,[.003,.997])/len(weights)
        return max(0,int((a-.07)*size)//2*2),min(size,int((b+.08)*size)//2*2)
    x,x2=span(total.sum(0),w)
    y,y2=span(total.sum(1),h)
    return [x,y,x2-x,y2-y]


def inspect(directory,seq,m,a,b,focus,stop,other=None,history=None,*,custom_range=None):
    # A stationary feature may be outside the moving subject's crop.
    full_frame=shot_tool.eligible(seq,a,b)
    if full_frame:
        h,w=seq[a].shape[:2]
        x=y=0
    else:
        x,y,w,h=framing(seq)
    def crop(items):
        return {n:f[y:y+h,x:x+w] for n,f in items.items()}
    movie=motion.clip(directory,crop(seq),m['rate'],crop(other) if other else None)
    if full_frame or (other is not None and history and (history.get('projection') or history.get('halo') or history.get('coatSpans'))):
        # Preserve small contours and short swings in the wider view.
        movie['pixelBudget']=76000
    playback=None
    if other is not None:
        playback=turn_motion.screen(movie['path'])
        if history is not None:history['screenMotion']=playback
    common=f"""You are supervising motion across an ENTIRE user-owned animation. Inspect F{a} through F{b}
plus the adjacent approach and exit. User concern (data) {json.dumps(focus)}.
Watch all transitions in order. Track contact order and timings, follow anatomically identical feet
through crossing and occlusion. Look for short false contacts, reversals, sudden limb length changes,
a second push off on the same leg, opposing arm recoil, weight and body bob. Distinguish a real
repeated contact from a perceived extra step. Check all joints, camera and clothing, not only footfall
spacing. Check for a gradual slowdown or rush that starts or ends inside the repair. Evaluate the ease into and out of the change, and the apparent speed of the upper body alongside the feet. Compare the time between consecutive contacts on approach, through the repair and on exit.
A local speedup can look like a sprint even with perfect alternating contacts. Check that any speed
change is consistent with the action and the user's intent. For non-running scenes follow the equivalent subject motion. Cite source frame numbers
and absolute timestamps. The rebuild array lists ZERO OR MORE whole source frame numbers inside
the requested interval whose poses should be discarded to bridge a reversal or hold. Only list
demonstrably misplaced or repeated poses between usable anchors, not legitimate contacts or cuts.
If the upper body or an arm rushes into a pose then stalls, give exchange as four increasing
whole source frame numbers [last stable pose before rush, pose reached early, end of stall, settled exit].
Only use this for an abrupt swing with a check or stall, otherwise return [].
Prior comparisons (data only) {json.dumps(history)}."""
    if other is None:
        prompt=common+f"""
Set frontalRun true only for a continuous running turn through a front-facing view with visible
feet and hands and a narrowing projected stride. Check for a loss of apparent drive even with
regular contacts. If the only concern is foreshortening at steady cadence, describe it and choose
clean (structurally intact) so a spatial trial can be compared. Reserve intentional for deliberately
authored changes in pace or effects that should be left alone. Prioritize actual repeated steps first.
For running only, give chronological rounded source frame numbers of landings (both feet,
including adjacent context) in landings. Set compression true only for a stiff or absent weight shift.
Otherwise return [] and false. For a run, compare which knee is folded and which glove leads
at each ground contact. A repeated same-side support can keep evenly spaced landing times.
In repeat give the two consecutive landing numbers from landings that plausibly repeat the same
support phase with an intervening reset. Return [] for ordinary alternation, a camera change alone or no such evidence.
In target give the whole frame at the most visible break, or zero if none. Give a small repairBox in the
same crop coordinates as box enclosing only the affected anatomy, and a specific pose correction in correction
for a possible redraw at target. For a clean shot use [] and an empty string. Describe the motion across the entire sequence, especially near the user's timestamp. Recommend an
interval-wide repair. Choose cadence for an unintended change in running tempo across several
steps with reliable landings. Never choose it for deliberate acceleration, ramps or cuts. Use intentional when the pace
change is an authored ramp, a deliberate hold or a different camera move with no defect. Prior numerical
measurements are leads only. The change field is a signed fractional deviation.
Choose rebuild for bad poses, smooth for irregular spacing or fast hitches,
uncertain for ambiguous intent, clean only when the WHOLE interval is smooth with high confidence.
Box is [x,y,width,height] enclosing all affected body parts across the motion in the {w}x{h} crop.
Include arms and torso if their rhythm is involved. Don't single out one drawing and ignore the cycle."""
        supplements=[]
        peaks=(history or {}).get('nativeFrameChanges',[])
        for band in ('lower','upper'):
            peak=next((t['frame'] for t in peaks if t['region']==band),None)
            if peak is not None:
                samples={k:f for k,f in seq.items() if not k%1 and peak-8<=k<=peak+5}
                supplements+=astra.sheets(directory,samples,[x,y,w,h],band,5,252)
        if supplements:
            prompt+=' Supplemental reference sheets magnify automatically detected motion changes. Verify which are natural in the full timed video before proposing a repair.'
        fields=PLAN
        lo,hi=custom_range or (a,b)
        if full_frame and lo<hi:
            fields=dict(PLAN,action=[*PLAN['action'],'custom'])
            prompt+=f"""
For an appearance request or a recurring local drawing defect across several frames,
even with smooth motion, choose custom. Examples include a prop contour, inconsistent
texture or a light flicker. Set target to a representative affected frame, box to cover
the feature's travel and landmarks, and correction to the desired change. Do not use
custom for timing, anatomy reconstruction, gaze, or shots spanning a cut. For custom only,
target and repair F{lo}–F{hi} inclusive. Treat overlap outside this range as context."""
        plan=astra.invoke(directory,supplements,prompt,fields,stop,movie=movie)
        try:
            u,v,bw,bh=astra.bounds(plan['box'],(h,w))
            plan['box']=[x+u,y+v,bw,bh]
        except ValueError:
            plan['box']=[] if plan['action']=='custom' else [x,y,w,h]
        try:
            u,v,bw,bh=astra.bounds(plan['repairBox'],(h,w))
            plan['repairBox']=[x+u,y+v,bw,bh]
        except (ValueError,KeyError):
            plan['repairBox']=[]
        return plan
    prompt=common+"""
Synchronized LEFT = current best, RIGHT = proposed sequence. Check both ends and every contact and swing.
Decide better only for a clear improvement across the problem interval without new glitches, smearing,
flicker, pauses, loss of detail, changed identity or new skipped poses. Check the specifically reported time.
Smooth is true only when the RIGHT side looks smooth across the WHOLE interval. A partial improvement
must get smooth=false. Give specific residual defects if any and rebuild numbers for the next try."""
    crops=[]
    if history and history.get('target'):
        n=history['target']
        for key,items in [('current',seq),('candidate',other)]:
            crops+=astra.sheets(directory,{k:f for k,f in items.items() if abs(k-n)<=3},[x,y,w,h],key,4,280)
        for k,row in enumerate(history.get('checkContours',[])[:4]):
            u,v,bw,bh=row['box']
            border=int(max(40,h*.18))
            rect=[max(0,u-border),max(0,v-border),2*border+bw,2*border+bh]
            group={t:f for t,f in other.items() if abs(t-row['frame'])<=1}
            crops+=astra.sheets(directory,group,rect,f'contour-{k}',len(group),210)
        prompt+=' Supplemental detail sheets show current then candidate after the timed comparison. Reconstructed contacts may have shifted in time. Judge the leg order, motion amplitude, pace and seams independently of exact frame alignment. Additional small strips, if any, are close-ups of the candidate near interpolated outlines. Distinguish real holds from individual joints slowing at the apex of a swing. Do not favor either cut.'
    if history and history.get('projection'):
        prompt+="""
Judge how fast the run FEELS from approach through head-on to exit, separate from contact
intervals. Compare arm arcs, knee separation, lift and push-off through the indicated turn.
The trial adjusts the height of the running arc at the existing flight peaks and preserves footfall times.
Check for exaggerated bounce, stretch, twitch, a bent background, sliding planted boots or a new sprint.
An increase in pixel motion alone is insufficient. If indistinguishable choose uncertain."""
    if history and history.get('halo'):
        # A stride repair and the worst compositing spill may be far apart.
        peak=history.get('haloPeak')
        if peak and abs(peak-history.get('target',peak))>3:
            for title,items in [('before',seq),('after',other)]:
                crops+=astra.sheets(directory,{k:f for k,f in items.items() if abs(k-peak)<=1},
                                    [x,y,w,h],'halo-'+title,3,340)
        prompt+=f""" Inspect the area just outside the silhouette at frames {history['halo']}.
Check whether an unintended halo disappeared. Look closely for clipped hair or fabric,
seams in the moving background, lost intentional glow and any new edge shimmer.
For a background-only repair, identical motion is expected. Reject any change of gait."""
    if history and history.get('coatSpans'):
        for i,span in enumerate(history['coatSpans'][:2]):
            bounds=span['patches']
            left,top,_,_=map(min,zip(*(row['box'] for row in bounds)))
            right=max(u+bw for u,v,bw,bh in (row['box'] for row in bounds))
            bottom=max(v+bh for u,v,bw,bh in (row['box'] for row in bounds))
            pad=max(right-left,bottom-top)//2
            box=[max(0,left-pad),max(0,top-pad),right-left+2*pad,bottom-top+2*pad]
            lo,hi=span['anchors']
            crops+=astra.sheets(directory,{k:other[k] for k in range(lo,hi+1)},box,
                                f'coat-{i}',min(4,hi-lo+1),248)
        prompt+=""" The coat strips include both clean anchors and every intervening drawing
from the candidate. Check for flicker, remaining softness or changes in the moving seam.
Judge apparent running pace separately from fluttering fabric. Watch the knees, planted
boots and torso through the head-on view and both transitions."""
    if history and history.get('fabric'):
        for item in history['fabric'][:3]:
            center=item['frame']
            sx,sy,sw,sh=item['box']
            pad=max(sw,sh)//3
            box=[max(0,sx-pad),max(0,sy-pad),sw+2*pad,sh+2*pad]
            crops+=astra.sheets(directory,{k:f for k,f in other.items() if abs(k-center)<=1},
                                box,f'fabric-{center}',3,320)
        prompt+=""" Additional three-drawing close-ups show the candidate around a pale
fabric repair. Inspect the center outline and folds against both neighbors. Reject new
smearing, detached marks, broken seams or a flicker around the hand. For a fabric-only
repair check that the gait is unchanged."""
    if history and history.get('reconstructed'):
        prompt+=' The candidate uses an extra step from the same shot at the indicated clip edge. Inspect that seam, the background and the whole turn. Check for visible looping, global pace drift or a brief slowing of the torso and feet even if contact count agrees. An edge pose can differ. Reject a shift in turn timing. Compare when the viewer sees the frontal view, when it ends and whether the camera and head move continuously at source speed. Separately inspect individual drawings at the handoff for mismatched poses. Report the visual tradeoff.'
    prompt+=' Compare the continuous real-time action at the specified cadence first. Evaluate individual poses separately. The screenMotion measurement compares quarter-second bursts of activity in the encoded video. It is not a physical speed estimate.'
    prompt+="""
Assess progress separately from approval. Set coreImproved true if the proposal clearly resolves
the original problem or a major part of it, even if other faults still make it worse overall.
For a repeated stride, did the same-foot reset go away with a convincing alternating landing?
Identify remaining problems on the RIGHT using source frame numbers. List the affected frames
in turnFrames for an early or late shoulder turn, haloFrames for background spill and
jitterFrames for a small local hitch. Use [] for absent issues. Never mark a serious new pose
error as minor jitter. Do not relax the overall decision for a partial improvement."""
    if history and history.get('refinement'):
        prompt+="""
The right side is a combined repair. Judge it from scratch against the left side. Track
the face, shoulders, gloves, coat edges and feet separately. An opposite arm leading on a
corrected footfall can change the silhouette. Distinguish that from a premature torso turn.
Check the apparent pace head-on, the transition to profile and all residual defects."""
    fields=dict(DECISION,coreImproved='boolean',turnFrames='array',haloFrames='array',jitterFrames='array')
    verdict=astra.invoke(directory,crops,prompt,fields,stop,movie=movie)
    verdict['playback']=playback
    return verdict


def pace_review(directory,seq,result,m,a,b,box,stats,stop):
    """Resolve a subtle tie with a closer synchronized view of the new timing."""
    x,y,w,h=box
    w-=w%2
    h-=h%2
    def crop(frames):
        return {n:f[y:y+h,x:x+w] for n,f in frames.items() if a-2<=n<=b+2}
    movie=motion.clip(directory,crop(seq),m['rate'],crop(result))
    movie['pixelBudget']=76000
    prompt=f"""Compare the timing of this animation. LEFT is the current cut and RIGHT is a proposed
ease in and ease out between F{a} and F{b}. Track the apparent speed of the whole action, including
the upper body, camera and background. Check for abrupt entry or exit, an extended slowdown,
a short sprint, repeated steps and interpolation artifacts. Check whether the transition looks
more gradual without moving a hitch to another part of the shot. These timing estimates are data
about the proposed time map, not proof of visual improvement: {json.dumps(stats)}.
Choose better only if the RIGHT visibly improves the transition and preserves natural movement.
Use uncertain if the difference is imperceptible. Set smooth only for continuous movement with
no new visual issues. Explain the timing evidence. Return empty exchange and rebuild arrays."""
    return astra.invoke(directory,[],prompt,DECISION,stop,movie=movie)


def measures(seq,a,b,box):
    """Local changes in motion energy and reliable track acceleration, including seams."""
    from persistent import track_error
    x,y,w,h=box
    ims=[cv.resize(f[y:y+h,x:x+w],(288,320),interpolation=cv.INTER_AREA) for f in seq.values()]
    per_tick=[]
    for i,n in enumerate(seq):
        if not a<=n<=b or i==0 or i==len(ims)-1:continue
        before,mid,after=ims[i-1:i+2]
        tracked=track_error(before,mid,after)
        d1,d2=[cv.absdiff(mid,f).astype('float32') for f in (before,after)]
        # Compare broad regions independently so two out-of-phase gestures cannot cancel.
        p,q=[cv.resize(f,(2,4),interpolation=cv.INTER_AREA).mean(axis=2) for f in (d1,d2)]
        jump=float(np.linalg.norm(p-q)/(np.linalg.norm(p+q)+1))
        per_tick.append((n,jump,tracked))
    require(per_tick,'No transitions available.')
    spikes=np.array([j for n,j,t in per_tick])
    tracks=[t for n,j,t in per_tick if t is not None]
    score=.5*spikes.mean()+.25*np.percentile(spikes,90)+.25*(np.mean(tracks) if tracks else spikes.mean())
    return dict(score=round(float(score),5),peak=round(float(spikes.max()),5),
                peakFrame=per_tick[int(spikes.argmax())][0],tracked=len(tracks),
                transitions=[[n,round(j,4),t] for n,j,t in per_tick])


def approval(verdict,first=None):
    """Compare only reviews of this exact candidate against the same accepted cut."""
    if verdict.get('decision')!='better' or not verdict.get('smooth'):return None
    if any(r.get('playback',{}).get('holds') for r in (first or {},verdict)):return None
    if verdict.get('confidence')=='high':return 'high'
    if (first and first.get('decision')=='better' and first.get('smooth') and
            first.get('confidence')==verdict.get('confidence')=='medium'):
        return 'agreement'
    return None


def commit(p,m,a,b,seq,result,plan,verdict,job,turn,stop,metrics,proposal=False,*,first_review=None):
    basis=approval(verdict,first_review)
    require(proposal or basis,'Sequence approval required.')
    edge=plan.get('stride',{}).get('edge')
    outline=plan.get('action')=='halo'
    inclusive=outline or plan.get('action') in ('gaze','custom')
    changes=[n for n in seq if (a<n<b or (inclusive and a<=n<=b) or (edge=='opening' and n==a==1) or
            (edge=='ending' and n==b==m['count'])) and not np.array_equal(seq[n],result[n])]
    require(all(n in changes or np.array_equal(seq[n],result[n]) for n in seq),'Unexpected change outside the repair.')
    require(len(changes)>=(1 if inclusive else 2),'No sequence improvement.')
    old=[e for e in m['edits'] if e['start']<=b and a<=e['end']]
    require(all(e['status']=='applied' for e in old),'Review decisions changed.')
    first=min([a]+[e['start'] for e in old])
    last=max([b]+[e['end'] for e in old])
    def poses():
        for i,im in frames(p,m,True,first,last):
            require(not stop.is_set(),'Stopped')
            yield result[i] if i in changes else im
    with update(p) as current:
        require(current['revision']==m['revision'],'Project changed. Discarded stale sequence.')
        for edit in old:
            current['history'].append(edit)
            current['edits'].remove(edit)
        checks=dict(job=job,passNumber=turn,reviewer=astra.MODEL_ID,plan=plan,visualReview=verdict,
                    changes=[dict(frame=n) for n in changes],sequence=[a,b],metrics=metrics)
        if first_review:checks['firstComparison']=first_review
        if not proposal:checks['approval']=basis
        edit=store_edit(p,current,first,poses(),count=last-first+1,box=plan['box'],kind='Sequence',
                        status='applied',prior=old[0]['id'] if old else None,priorIds=[e['id'] for e in old],
                        method=plan.get('method','Astra · stride timing' if plan.get('action')=='cadence' else 'Astra · coordinated motion'),
                        issue=plan.get('issue') or f'Motion across F {a}–{b}',
                        note=verdict['reason'],checks=checks)
        key=midpoint_key(current)
        for n in changes:
            if n%1:
                file=p/'midpoints'/key(int(n))
                require(edit['id'] in file.name and not file.exists(),'Conflicting in-between version.')
                file.parent.mkdir(exist_ok=True)
                write_image(file,result[n])
        if proposal:
            edit['status']='pending'
        current['focus']=plan['frame']
        require(not stop.is_set(),'Stopped')
    return current,edit['id'],len(changes)


def review_ranges(start,end,size):
    require(size>=4 and end-start>=3,'Select at least four frames for a sequence.')
    # Overlap by two anchors so a seam can be adjusted on the next pass.
    ranges=[]
    while end-start+1>size:
        last=start+size-1
        ranges.append((start,last))
        start=min(last-1,end-3)
    return ranges+[(start,end)]


def choices(plan,a,b,between):
    times=plan.get('exchange',[])
    valid=(len(times)==4 and all(type(t) is int and a<=t<=b for t in times)
           and times==sorted(set(times)) and times[-1]-times[0]<=12)
    if valid:
        lo,peak,hold,hi=times
        extended=[max(a,min(lo,peak-3)),peak,hold,min(b,max(hi,hold+2))]
        if extended[-1]-extended[0]<=12:times=extended
    return dict(plan,exchange=times if valid and between else [],
                rebuild=plan['rebuild'] if between else [])


def drive_plan(plan,seq,m,a,b):
    """Test perspective separately after structural faults have been addressed."""
    if (plan['action'] not in ('clean','smooth','cadence') or not plan.get('frontalRun') or
            plan['confidence']!='high' or plan.get('exchange') or plan.get('rebuild') or
            plan.get('repeat') or len(recovery.contacts(plan,seq))<5):
        return plan
    dip=projection.detect(seq,a,b)
    if not dip:return plan
    if projection.already_applied(m,dip):return plan
    h,w=seq[a].shape[:2]
    return dict(plan,action='projection',projection=dip,frame=dip['frame'],box=[0,0,w,h],
                initialAssessment=plan['issue'],
                issue=f"Steady footfalls, but the legs cover less of the screen near F {dip['frame']} as the runner faces forward.")


def run(p,m,a,b,double,between,stop,report,job,limit,focus,section=1,*,custom_range=None):
    from passes import MODEL
    root=p/'runs'/job/f'section-{section}'
    require(not stop.is_set(),'Stopped')
    report(message=f'Astra tracing movement across F {a}–{b}',section=section,turn=1)
    seq=astra.timeline(p,m,a,b,double)
    def cleanup(candidate,existing=False,guided=()):
        # Double-rate previews are re-encoded and include synthetic exposures.
        # Only compare lossless edits to corresponding native source frames.
        if double:return candidate,[]
        originals=frames(p,m,False,a,b) if m.get('edits') else seq.items()
        matching=((k,f) for k,f in originals if a<=k<=b and
                  (existing or not np.array_equal(seq[k],candidate[k])))
        return halo.clean(matching,candidate,stop,guided)

    def recheck(current,row,count):
        report(message='Rendering accepted sequence…',revision=current['revision'])
        try:
            require(not stop.is_set(),'Stopped')
            if double:render(p,current,MODEL,cancel=stop.is_set)
            updated=astra.timeline(p,current,a,b,double)
            report(message='Astra rechecking the full updated sequence…')
            folder=root/f"pass-{row['turn']}"/'recheck'
            row['recheck']=inspect(folder,updated,current,a,b,focus,stop,custom_range=custom_range)
            return updated,row['recheck']
        finally:
            report(record=row,kept=count)

    def appearance_outcome(fresh):
        # An appearance-only cleanup must not silently start retiming.
        if fresh['action'] in ('clean','intentional') and fresh['confidence']=='high':
            return 'Astra found no further defect'
        return 'Needs visual input · '+fresh['issue']

    def custom(record):
        lo,hi=custom_range or (a,b)
        record=dict(record,start=lo,end=hi)
        def accepted(current,row,count):
            _,fresh=recheck(current,row,count)
            return appearance_outcome(fresh)
        return shot_tool.run(p,m,seq,record,focus,stop,report,job,limit,on_accept=accepted)

    outline,spill=(cleanup(seq,True) if m.get('edits') else (seq,[]))
    fabric=[]
    if not double and m.get('edits'):
        outline,fabric=refinement.restore_fabric(outline,m,a,b,between or tempo.interpolate,stop)
    spans=[]
    if not double:
        outline,spans=coat.repair(outline,a,b,stop)
    event=None if spill or fabric or spans else tempo.detect(seq,m,a,b)
    source=recovery.source_profile(p,m,seq)
    current=recovery.preservation(source,seq,min(seq))
    hints=recovery.discontinuities(seq,a,b)
    guidance=dict(nativeFrameChanges=hints,sourceMotion=current)
    if event:guidance.update(tempo.brief(event))
    if not current['safe']:report(message=recovery.reason(current),finding=recovery.reason(current))
    plan=inspect(root/'initial',seq,m,a,b,focus,stop,history=guidance,custom_range=custom_range)
    if plan['action']=='custom':
        first=dict(section=section,turn=1,start=a,end=b,plan=plan)
        return custom(first)
    # A simultaneous arm check, leg spike and abnormally long step justify
    # testing a repeated contact even when the foot is hidden at the crossing.
    if not plan.get('repeat') and plan.get('exchange') and plan['action'] in ('smooth','rebuild'):
        times=recovery.contacts(plan,seq)
        for hint in hints:
            n=hint['frame']
            if hint['region']!='lower' or not any(abs(n-j)<=2 for j in plan['exchange']):continue
            for l,r in zip(times,times[1:]):
                if l<n<=r and r-l>np.median(np.diff(times)) and r-n<=2:
                    plan.update(repeat=[l,r],inferredRepeat=True)
                    break
    if recovery.match(plan,seq,a,b):
        event=None
        if plan['action']=='cadence':plan['action']='rebuild'
    if event and plan['action'] in ('clean','cadence','smooth') and plan['confidence']!='low' and not plan.get('rebuild'):
        plan=dict(plan,action='cadence',initialAssessment=plan['issue'],issue=tempo.label(event),
                  paceEvent=guidance)
    else:
        event=None
    if spill or fabric or spans:
        h,w=seq[a].shape[:2]
        plan=dict(action='halo',confidence='high',box=[0,0,w,h],initialAssessment=plan['issue'],video=plan.get('video'),
                  issue=f"Possible composite halo on {len(spill)} frames",rebuild=[],exchange=[],landings=[],repeat=[])
        if fabric:
            plan['issue']=('Soft pale fabric near a restored edge on F '+', '.join(str(r['frame']) for r in fabric)
                           +(' and possible background spill' if spill else ''))
            plan['refinement']=dict(fabric=fabric)
        if spans:
            plan['coatSpans']=spans
            plan['issue']='Fading coat detail at '+', '.join(f"F {r['start']}–{r['end']}" for r in spans)+(
                ' and additional outline damage' if spill or fabric else '')
    elif not event:plan=drive_plan(plan,seq,m,a,b)
    plan=choices(plan,a,b,between)
    baseline=measures(seq,a,b,plan['box'])
    plan['frame']=min(seq,key=lambda n:abs(n-event['frame'])) if event else baseline['peakFrame']
    plan['frame']=recovery.center(plan,a,b,plan['frame']) if not event else plan['frame']
    if plan.get('projection'):plan['frame']=plan['projection']['frame']
    if fabric:plan['frame']=fabric[0]['frame']
    elif spans:plan['frame']=spans[0]['start']
    elif spill:plan['frame']=max(spill,key=lambda r:r['before'])['frame']
    plan['sourceMotion']=current
    plan['motionHints']=hints
    report(finding=plan['issue'],verdict='',target=plan['frame'])
    first=dict(section=section,start=a,end=b,turn=1,plan=plan)
    if plan['action'] in ('clean','intentional') and plan['confidence']=='high':
        report(record=first)
        return 'Astra found no further defect' if current['safe'] else recovery.reason(current)
    if plan['action'] in ('clean','uncertain','intentional') or plan['confidence']=='low':
        report(record=first)
        return 'Needs visual input · '+plan['issue']
    peak=peak_change(seq.values())
    if peak>CUT_THRESHOLD:
        report(record=first)
        return 'Possible cut · review each shot separately'
    if peak<.4 and not (spill or fabric or spans):
        report(record=first)
        return 'No visible movement'
    stalls=0
    # One generative call per unresolved section. Never retry a rejected edit on top of itself.
    kept=0
    # Never accept cumulative pace drift against a previous revision.
    rhythm=None
    timing_ref=None
    if recovery.match(plan,seq,a,b) or plan.get('frontalRun'):
        original=dict(frames(p,m,False,int(min(seq)),int(max(seq)))) if m.get('edits') else seq
        timing_ref=turn_motion.signature(original)
        rhythm=recovery.rhythm(original)
        del original
    best=baseline
    attempted=set()
    last_failure=''
    pending=None
    driveOrigin=None
    def strategies():
        if pending is not None:return ['refine']
        if plan['action']=='halo':return [] if attempted else ['halo']
        if plan['action']=='projection':return [k for k in ('drive','subtle') if k not in attempted]
        pair=recovery.match(plan,seq,a,b)
        options=[]
        if pair:options.append('stride')
        if plan['action']=='cadence':options+=['timing','gentle']
        elif not pair:
            bad=sorted({n for n in plan.get('rebuild',[]) if type(n) is int and a<n<b})
            if (len(bad)<=max(3,(b-a)//3) and
                    not any(v-u==3 for u,v in zip(bad,bad[3:]))):
                options.append('trajectory')
        if len(recovery.contacts(plan,seq))>=3 or plan.get('rebuild'):
            options.append('bridge')
        elif not pair and plan['action']!='cadence':options.append('release')
        if plan.get('repairBox') and plan.get('correction') and a<plan.get('target',0)<b:
            options.append('redraw')
        return [name for name in options if name not in attempted]
    for turn in range(1,limit+1):
        require(not stop.is_set(),'Stopped')
        require(load(p)['revision']==m['revision'],'Project changed. Review stopped.')
        d=root/f'pass-{turn}'
        report(message=f'Adjusting F {a}–{b} together · pass {turn}',turn=turn)
        config=choices(plan,a,b,between)
        if turn>1:config.pop('video',None)
        available=strategies()
        if not available:return 'No further verified improvement · '+last_failure
        approach=available[0]
        attempted.add(approach)
        if approach=='refine':
            parent,parentPlan,review,parentPass,previousHalo=pending
            pending=None
            config=dict(parentPlan,action='refine',parentPass=parentPass)
            config.pop('video',None)
        method={'refine':'Refine provisional repair','halo':'Remove background halo','drive':'Restore apparent running speed','subtle':'Try a smaller swing correction',
                'stride':'Rebuild stride at original pace','bridge':'Reconstruct crossing',
                'redraw':'GPT Image redraw','trajectory':'Smooth motion paths','release':'Adjust toe release',
                'timing':'Ease timing','gentle':'Reduce timing correction'}[approach]
        if approach=='halo' and fabric:method='Restore fabric and outline' if spill else 'Restore pale fabric detail'
        if approach=='halo' and spans:method='Restore consecutive coat edges'
        n=recovery.center(config,a,b,best['peakFrame'])
        if config.get('projection') or approach=='halo':n=config['frame']
        config.update(strategy=approach,method=method)
        report(strategy=method,target=n,message=f'{method} · F {n} · pass {turn}')
        if approach=='refine':
            try:
                result,settings=refinement.refine(seq,parent,a,b,config,review,m,stop)
                guided=review['haloFrames']
                result,extra=cleanup(result,guided=guided)
                result,more=coat.repair(result,a,b,stop)
                if more:config['coatSpans']=config.get('coatSpans',[])+more
                isolated=refinement.edge_targets(review,previousHalo,extra,config.get('refinedFrames',{}))
                isolated=coat.uncovered(isolated,config.get('coatSpans',[]))
                details=list((config.get('refinement') or {}).get('fabric',[]))
                if isolated:
                    result,settings['edgeFrames']=refinement.mend_edges(
                        result,isolated,a,b,between or tempo.interpolate,stop,details)
                if details:settings['fabric']=details
                config['refinedFrames']=refinement.completed(config,settings,review)
                require(any(not np.array_equal(parent[k],result[k]) for k in result),
                        'No supported refinement changed the provisional repair.')
            except ValueError as error:
                if stop.is_set():raise
                report(record=dict(section=section,start=a,end=b,turn=turn,plan=config,error=str(error)))
                del parent
                if not strategies():return 'No further verified improvement · '+str(error)
                continue
            by_frame={r['frame']:r for r in previousHalo+extra}
            restored=[by_frame[k] for k in sorted(by_frame)]
            settings.update(parentPass=parentPass,haloFrames=[r['frame'] for r in extra])
            config['refinement']=settings
        elif approach=='halo':
            result=outline
            settings=dict(backgroundOnly=not (fabric or spans),fabric=fabric)
        elif config['action']=='projection':
            dip=config['projection']
            amount=projection.strength(dip)*(1. if approach=='drive' else .65)
            settings=dict(amount=amount)
            try:
                result=projection.apply(seq,dip,amount,stop)
            except ValueError as error:
                if stop.is_set():raise
                report(record=dict(section=section,start=a,end=b,turn=turn,plan=config,error=str(error)))
                return str(error)
        elif approach in ('bridge','stride','redraw'):
            config.update(action='rebuild',frame=n)
            interp=between or tempo.interpolate
            if approach=='stride':
                pair=recovery.match(config,seq,a,b)
                donor=recovery.edge_cycle(seq,a,b,pair,m.get('count',max(seq)))
                if not donor:
                    last_failure='No matching step at a clip boundary. Stretching the run would change its pace.'
                    report(record=dict(section=section,start=a,end=b,turn=turn,plan=config,
                                       guardPassed=False,error=last_failure))
                    continue
                if donor.get('turnLocked'):
                    method='Preserve turn and rebuild exit stride'
                    config['method']=method
                    report(strategy=method,message='Keeping the approach and turn on their original frames…')
                try:
                    result,fit=recovery.stride(seq,a,b,pair,interp,stop,donor)
                except ValueError as exc:
                    if stop.is_set():raise
                    last_failure=str(exc)
                    report(record=dict(section=section,start=a,end=b,turn=turn,plan=config,
                                       guardPassed=False,error=last_failure))
                    continue
                config['stride']=fit
                config['frame']=round(fit['join'])
                settings=fit
            elif approach=='bridge':
                result=recovery.bridge(seq,a,b,n,interp,stop)
                settings=dict(key=n)
            else:
                drawing=dict(frame=n,issue=config['issue'],correction=config['correction'],box=config['repairBox'])
                config['boxDetail']=drawing['box']
                try:
                    generated=astra.redraw(d/'drawing',seq,drawing,stop)
                    key=astra.composite(seq[n],generated,drawing['box'])
                    result=recovery.bridge(seq,a,b,n,interp,stop,key)
                except (ValueError,OSError,RuntimeError) as error:
                    if stop.is_set():raise
                    reason='GPT Image could not supply a usable key pose. '+str(error)[:240]
                    report(record=dict(section=section,start=a,end=b,turn=turn,plan=config,
                                       guardPassed=False,error=reason))
                    return reason
                settings=dict(key=n,engine='GPT Image',region=drawing['box'])
        elif config['action']=='cadence':
            amount=1 if not stalls else .6
            clock=(tempo.clock_for(event,a,b,amount) if event else
                   cadence.ease_contacts(config['landings'],a,b,amount))
            if clock is None:
                report(record=dict(section=section,start=a,end=b,turn=turn,plan=config))
                last_failure='Need more reliable contacts on both sides of the pace change'
                attempted.update(['timing','gentle'])
                if strategies():continue
                return last_failure
            config['contactMap']=tempo.summarize(clock,a,b)
            config['easing']='Quintic ease in and out, fixed duration'
            report(message='Blending the pace at both ends of the range…')
            config['timingEngine']='RIFE' if between else 'Optical flow'
            timed=cadence.respace(seq,clock,between or tempo.interpolate,stop)
            # Interpolation can cause small local speed spikes even at the
            # right cadence. Smooth trajectories without altering the clock.
            strength=.92 if not stalls else 1.25
            neutral=dict(box=config['box'],rebuild=[],landings=[],easeTiming=True)
            result=candidate(timed,a,b,neutral,None,stop,strength,0,0)
            del timed
            settings=dict(strength=strength,amount=amount,easing=config['easing'])
        else:
            if config.get('exchange') and not stalls and double:
                config['bridge']=True
                strength,pace,bounce=1.8,.05,.35
            elif stalls and not config.get('exchange'):
                config['release']=True
                strength,pace,bounce=1.8,0,0
            elif stalls:
                strength,pace,bounce=1.35,0,.42
            else:
                strength,pace,bounce=1.72/(1+kept*.38),.12,.62
            result=candidate(seq,a,b,config,between or tempo.interpolate,stop,strength,pace,bounce)
            settings=[strength,pace,bounce]
        if approach=='stride':
            report(message='Checking the new exposures for detached outlines…')
            result,fixes=recovery.clear_fragments(seq,result,a,b,stop)
            config['cleanup']=fixes
            if fixes:report(cleanup=fixes)
        if approach=='halo':
            restored=spill
        elif approach!='refine':
            result,restored=cleanup(result)
            if not double:
                result,detected=coat.repair(result,a,b,stop)
                if detected:config['coatSpans']=detected
        if approach=='stride' and not double:
            # A confident first comparison can finish the section. Run the same
            # appearance and front-view checks that a later refinement would use.
            prior=result
            result,notes=refinement.prepare_stride(prior,a,b,config,m,restored,between or tempo.interpolate,stop)
            if notes:
                config['refinement']=notes
                if notes.get('edgeFrames'):
                    config['refinedFrames']=dict(haloFrames=notes['edgeFrames'])
                if notes.get('projection'):
                    driveOrigin=prior
                    config['driveMetrics']=notes['projection']
            del prior
        if config.get('coatSpans'):
            report(message='Checking coat edges and running pace through the repair…')
        if restored:report(message=f'Checking halo cleanup on {len(restored)} frames…')
        after=measures(result,a,b,config['box'])
        protection=recovery.preservation(source,result,min(seq))
        metrics=dict(before=best,after=after,sourceMotion=protection)
        if restored:metrics['halo']=restored
        if config.get('coatSpans'):metrics['coatSpans']=config['coatSpans']
        fabric_checks=(config.get('refinement') or {}).get('fabric')
        if fabric_checks:metrics['fabric']=fabric_checks
        if config['action']=='projection':
            metrics['projection']=projection.evaluate(seq,result,dip)
        if approach=='refine':
            if settings.get('projection'):
                driveOrigin=parent
                config['driveMetrics']=settings['projection']
            del parent
        if approach in ('stride','refine') and config.get('driveMetrics'):
            metrics['projection']=projection.evaluate(driveOrigin,result,config['driveMetrics'])
        if timing_ref is not None:
            view=turn_motion.playback(timing_ref,result,min(seq),m.get('fps',24))
            if view:metrics['turnTiming']=view
        if rhythm is not None:
            metrics['cadence']=recovery.pace_check(rhythm,result,m.get('fps',24))
        report(protection=protection)
        if config['action']=='cadence':
            metrics['pace']=tempo.evaluate(seq,result,a,b,clock,event)
        report(message=f'Astra comparing every transition · F {a}–{b} · pass {turn}')
        detail=dict(target=n,issue=plan['issue'],strategy=method,sourceMotion=protection)
        if config['action']=='projection':
            detail.update(projection=metrics['projection'],cadence=metrics.get('cadence'))
        if approach=='stride':
            detail.update(reconstructed=fit,target=config['frame'],checkContours=config['cleanup'],projection=metrics.get('projection'),
                          cadence=metrics.get('cadence'),turnTiming=metrics.get('turnTiming'))
        if approach=='refine':
            detail.update(refinement=settings,projection=metrics.get('projection'),
                          cadence=metrics.get('cadence'),turnTiming=metrics.get('turnTiming'))
            if config.get('stride'):detail.update(reconstructed=config['stride'],target=config['frame'])
        if restored:
            detail.update(halo=[r['frame'] for r in restored],haloPeak=max(restored,key=lambda r:r['before'])['frame'])
        if metrics.get('coatSpans'):detail['coatSpans']=metrics['coatSpans']
        if metrics.get('fabric'):detail['fabric']=metrics['fabric']
        verdict=inspect(d/'comparison',seq,m,a,b,focus,stop,result,detail)
        record=dict(section=section,start=a,end=b,turn=turn,plan=config,verdict=verdict,
                    metrics=metrics,settings=settings)
        # Numerical guard against moving a spike to a neighboring pose. The timed
        # visual judgment is always required, regardless of quantitative scores.
        changed=sum(not np.array_equal(seq[n],result[n]) for n in seq if a<n<b)
        safe=changed>=2 and after['score']<best['score']*.995 and after['peak']<=best['peak']*1.08
        if approach=='halo':
            safe=bool(restored or fabric or spans) and after['score']<=best['score']*1.025 and after['peak']<=best['peak']*1.08
        if 'pace' in metrics:
            safe=metrics['pace']['safe'] and changed>=2 and after['score']<=best['score']*1.02 and after['peak']<=best['peak']*1.08
        if approach in ('bridge','stride','redraw','refine'):
            # Local structural changes can fix a pose without reducing the global mean.
            safe=changed>=2 and after['score']<=best['score']*1.025 and after['peak']<=best['peak']*1.08
        if 'projection' in metrics:
            safe=(metrics['projection']['safe'] and changed>=2 and
                  after['score']<=best['score']*1.025 and after['peak']<=best['peak']*1.08 and
                  bool(metrics.get('cadence')) and bool(metrics.get('turnTiming')))
            if not safe:record['error']='Could not verify stronger movement with stable footfalls and turn timing.'
        safe=safe and protection['safe'] and metrics.get('cadence',{}).get('safe',True)
        safe=safe and metrics.get('turnTiming',{}).get('safe',True)
        if (safe and 'pace' in metrics and verdict.get('smooth') and
                (verdict['decision']=='uncertain' or
                 verdict['decision']=='better' and verdict['confidence']=='medium')):
            report(message='Checking both ends of the speed change in a closer view…')
            record['firstComparison']=verdict
            try:
                verdict=pace_review(d/'second-look',seq,result,m,a,b,config['box'],metrics['pace'],stop)
            except ValueError as exc:
                if stop.is_set():raise
                record.update(guardPassed=True,detailError=str(exc))
                report(record=record)
                return 'Close review incomplete. Compare the timing proposal before applying.'
            record['verdict']=verdict
        elif safe and verdict.get('smooth') and verdict['decision']=='better' and verdict['confidence']=='medium':
            report(message='Astra taking an independent look at the whole movement…')
            record['firstComparison']=verdict
            verdict=inspect(d/'second-look',seq,m,a,b,focus,stop,result,detail if 'projection' in metrics or restored or metrics.get('fabric') or metrics.get('coatSpans') else None)
            record['verdict']=verdict
        first_review=record.get('firstComparison')
        holds=((first_review or {}).get('playback',{}).get('holds') or
               verdict.get('playback',{}).get('holds'))
        if holds:
            safe=False
            record['error']='Unexpected still frame in the comparison at sample '+str(holds[0])+'.'
        record['numericChecksPassed']=bool(safe)
        # Carry progress forward only for newly actionable issues. A partial
        # is never committed, and its score never replaces the accepted baseline.
        approved=approval(verdict,first_review)
        if (safe and not approved and turn<limit and not double and
                approach in ('stride','bridge','trajectory','release','redraw','refine')):
            review=refinement.remaining(refinement.request(verdict,a,b),config)
            if review:
                pending=(result,config,review,turn,restored)
                record['retained']=True
                report(record=record,message=f'Keeping pass {turn} for refinement. The accepted cut stays unchanged.')
                continue
        driveOrigin=None
        if not verdict.get('smooth'):
            safe=False
        if approved and safe:
            event=None
            m,eid,count=commit(p,m,a,b,seq,result,config,verdict,job,turn,stop,metrics,
                               first_review=first_review)
            record['approval']=approved
            record['edit']=eid
            kept+=1
            stalls=0
            attempted.intersection_update({'redraw','stride'})
            seq,fresh=recheck(m,record,count)
            if fresh['action']=='custom':
                if turn==limit or fresh['confidence']=='low':
                    return 'Needs visual input · '+fresh['issue']
                return custom(shot_tool.next_attempt(record,fresh))
            if approach=='halo':
                return appearance_outcome(fresh)
            if 'projection' not in metrics:
                fresh=drive_plan(fresh,seq,m,a,b)
            if fresh['action'] in ('clean','intentional') and fresh['confidence']=='high':
                return 'Astra found no further defect'
            if fresh['action'] in ('clean','uncertain','intentional') or fresh['confidence']=='low':
                return 'Needs visual input · '+fresh['issue']
            best=measures(seq,a,b,fresh['box'])
            plan=fresh if fresh.get('projection') else dict(fresh,frame=recovery.center(fresh,a,b,best['peakFrame']))
        else:
            record['guardPassed']=safe
            report(record=record)
            stalls+=1
            last_failure=record.get('error') or metrics.get('turnTiming',{}).get('reason') or metrics.get('cadence',{}).get('reason') or recovery.reason(protection) or verdict['reason']
            if not strategies():return 'No further verified improvement · '+last_failure
            plan=dict(plan,rebuild=verdict.get('rebuild',[]) or plan.get('rebuild',[]),
                      exchange=verdict.get('exchange',[]) if not config.get('exchange') else [])
    return 'Review limit reached · motion still needs review'
