"""Measure pace before asking the reviewer to accept or dismiss a sequence."""
import numpy as np
import cv2 as cv

import cadence


def prior_clock(m,a,b):
    # Only use timing data belonging to this applied edit. Reverted or
    # unrelated passes must never influence the current sequence.
    for edit in m.get('edits',[]):
        if edit['status']!='applied' or edit['end']<a or edit['start']>b:continue
        plan=edit.get('checks',{}).get('plan',{})
        if plan.get('action')!='cadence':continue
        try:
            table=np.asarray(plan['contactMap'],float)
            if table.ndim!=2 or table.shape[0]!=2 or not 4<=table.shape[1]<=8192:continue
            if not np.isfinite(table).all() or np.any(np.diff(table)<=0):continue
            if not np.allclose(table[0,[0,-1]],table[1,[0,-1]]):continue
            if table[1,0]>b or table[1,-1]<a:continue
            return table
        except (ValueError,KeyError,TypeError):
            continue


def prior_event(m,a,b):
    clock=prior_clock(m,a,b)
    if clock is None or b-a<12:return None
    ticks=np.linspace(a,b,2*(b-a)+1)
    centers=(ticks[:-1]+ticks[1:])/2
    speed=cadence.map_rates(clock,ticks)
    if min(speed)<.55 or max(speed)>1.55:return None
    width=max(4,len(speed)//8)
    mean=np.convolve(speed,np.ones(width)/width,'valid')
    # A rate that persists up to a boundary is not a localized dip or surge.
    sides=[speed[:width].mean(),speed[-width:].mean()]
    eligible=np.flatnonzero((abs(mean-1)>=.117)&
        (np.sign(mean-1)*(mean-sides[0])>=.085)&
        (np.sign(mean-1)*(mean-sides[1])>=.085))
    eligible=eligible[(eligible>=width)&(eligible+2*width<=len(speed))]
    if not len(eligible):return None
    i=int(eligible[np.argmax(abs(mean[eligible]-1))])
    deviation=mean[i]-1
    return dict(kind='retime',frame=round(float(centers[i+width//2]),2),
                change=round(float(deviation),4),edgeRates=np.round(sides,4).tolist(),
                knots=centers.tolist(),rates=(.85*(1-speed)).tolist(),limit=.055)


def clock_for(event,a,b,strength=1.):
    return cadence.eased_clock(a,b,event['knots'],event['rates'],strength,event['limit'])


def brief(event):
    return {k:v for k,v in event.items() if k not in ('knots','rates')}


def label(event):
    name='Slowdown' if event['change']<0 else 'Speedup'
    return f"{name} near F {event['frame']:g} · {abs(event['change']):.0%} estimated speed difference"


def summarize(clock,a,b):
    # Half-frame knots suffice for display and for future reviews. Preserve
    # the exact dense curve for interpolation itself.
    labels=np.linspace(a,b,2*(b-a)+1)
    return [cadence.sample_times(labels,clock).round(6).tolist(),labels.tolist()]


def detect(seq,m,a,b):
    if b-a<10:return None
    return prior_event(m,a,b) or measured_event(seq,a,b)


def evaluate(seq,result,a,b,clock,event):
    ticks=np.array([k for k in seq if a<=k<=b],float)
    mapped=cadence.sample_times(ticks,clock)
    rates=np.diff(mapped)/np.diff(ticks)
    edge=float(max(abs(rates[0]-1),abs(rates[-1]-1)))
    drift=float(max(abs(mapped-ticks)))
    untouched=all(np.array_equal(seq[n],result[n]) for n in seq if n<=a or n>=b)
    good=untouched and edge<.012 and rates.min()>.85 and rates.max()<1.15
    stats=dict(unchangedOutside=untouched,maxEdgeRateChange=round(edge,6),
               maxOffsetFrames=round(drift,4),minRate=round(float(rates.min()),5),
               maxRate=round(float(rates.max()),5))
    if event:
        i=int(np.argmin(abs((ticks[1:]+ticks[:-1])/2-event['frame'])))
        intended=event['change']
        corrected=(1+intended)*rates[i]-1
        stats.update(initialChange=intended,estimatedChange=round(float(corrected),5))
        good=good and abs(corrected)<abs(intended)-.004
        if event['kind']=='cycle':
            phases=landmarks(result)
            if phases is None or len(phases[0])!=len(event['flight']):
                good=False
            else:
                flights,stances=phases
                old=np.array(event['contacts'])
                new=.55*stances+.225*(flights[:-1]+flights[1:])
                prior=float(np.std(np.diff(old)))
                revised=float(np.std(np.diff(new)))
                stats.update(stepSpreadBefore=round(prior,4),stepSpreadAfter=round(revised,4))
                good=good and revised<prior
        elif event['kind']=='travel':
            speeds=travel_profile(result)
            if speeds is None:
                good=False
            else:
                initial=1/(1+np.asarray(event['rates']))
                prior=float(np.std(initial)/np.mean(initial))
                revised=float(np.std(speeds)/np.mean(speeds))
                stats.update(travelSpreadBefore=round(prior,4),travelSpreadAfter=round(revised,4))
                good=good and revised<prior
    stats['safe']=bool(good)
    return stats


def landmarks(seq,minimum_depth=.32):
    """Find flight peaks and weighted stance centres on a contrasting silhouette.

    Reject missing contours, clipping, or a weakly periodic trace. The subject
    can face any direction. The lower background sets foreground polarity.
    """
    if len(seq)<20:return None
    trace=[]
    for frame in seq.values():
        h,w=frame.shape[:2]
        scale=min(1,320/h,640/w)
        g=cv.cvtColor(cv.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
        g=g[len(g)//2:]
        floor=float(np.median(g[-max(1,len(g)//12):]))
        lo,hi=np.percentile(g,[2,98])
        if max(hi-floor,floor-lo)<38:return None
        mask=(g<lo+.31*(floor-lo)) if floor-lo>hi-floor else (g>hi-.31*(hi-floor))
        stats=cv.connectedComponentsWithStats(mask.astype('uint8'))[2][1:]
        rows=[y+height for x,y,width,height,size in stats if size>=.00055*g.size and width<.8*g.shape[1]]
        if not rows or max(rows)>=len(g):return None
        trace.append(max(rows))
    y=np.asarray(trace,float)
    span=np.percentile(y,95)-np.percentile(y,5)
    if span<.035*len(g):return None
    peaks=[]
    for i in range(2,len(y)-2):
        if y[i]<y[i-1] and y[i]==min(y[i-2:i+3]) and min(max(y[i-2:i]),max(y[i+1:i+3]))-y[i]>.14*span:
            peaks.append(i)
    if len(peaks)<7:return None
    spacing=np.diff(peaks)
    period=np.median(spacing)
    if period<4 or min(spacing)<.63*period or max(spacing)>1.45*period:return None
    labels=np.asarray(list(seq),float)
    flights=[]
    for i in peaks:
        r=min(i,len(y)-1-i,max(1,round(.28*period)))
        window=slice(i-r,i+r+1)
        flights.append(np.average(labels[window],weights=np.maximum(0,.68*span+y[i]-y[window])))
    stances=[]
    for l,r in zip(peaks,peaks[1:]):
        z=y[l:r+1]
        if max(z)-max(z[0],z[-1])<minimum_depth*span:return None
        stances.append(np.average(labels[l:r+1],weights=np.maximum(0,z-max(z)+.31*span)))
    flights=np.array(flights)
    return flights,np.array(stances)


def cycle_event(flights,stances,a,b):
    # Both phases must independently support the same change. Measuring
    # only one low point can turn a long boot extension into a false contact.
    mid=(flights[:-1]+flights[1:])/2
    contacts=.55*stances+.45*mid
    gaps=np.diff(contacts)
    if len(gaps)<6 or min(gaps)<=0:return None
    centers=(contacts[:-1]+contacts[1:])/2
    best=None
    for i in range(2,len(gaps)-3):
        for j in range(i+2,len(gaps)-1):
            center=float((contacts[i]+contacts[j])/2)
            if not a+.15*(b-a)<center<b-.15*(b-a):continue
            before,after=np.mean(gaps[:i]),np.mean(gaps[j:])
            ref=(before+after)/2
            if abs(before-after)>.105*ref:continue
            change=ref/np.mean(gaps[i:j])-1
            if not .061<abs(change)<.34:continue
            evidence=[]
            for times in [mid,stances]:
                lengths=np.diff(times)
                local=np.mean(lengths[i:j])
                evidence.extend([np.mean(lengths[:i])/local-1,np.mean(lengths[j:])/local-1])
            if min(np.sign(change)*np.array(evidence))<.025:continue
            if np.mean(np.sign(change)*(ref-gaps[i:j])>.02*ref)<.66:continue
            score=abs(change)*np.sqrt(j-i)
            if best is None or score>best[0]:
                best=(score,dict(kind='cycle',frame=round(center,2),change=round(float(change),4),
                    contacts=contacts.round(3).tolist(),flight=flights.round(3).tolist(),
                    period=round(float(ref),3),knots=centers.tolist(),
                    rates=(gaps/ref-1).tolist(),limit=.105))
    return best[1] if best else None


def measured_event(seq,a,b):
    phases=landmarks(seq)
    if phases is not None:
        return cycle_event(*phases,a,b)
    return travel_event(seq,a,b)


def travel_profile(seq):
    """Estimate speed only when a set of features travels together.

    Split out stationary texture and require a consistent direction. Viewpoint
    changes, competing motions, pauses and weak tracks are left to review.
    """
    frames=[]
    for image in seq.values():
        h,w=image.shape[:2]
        scale=min(1,360/max(h,w))
        frames.append(cv.resize(cv.cvtColor(image,cv.COLOR_BGR2GRAY),
                                (round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA))
    vectors=[]
    for left,right in zip(frames,frames[1:]):
        points=cv.goodFeaturesToTrack(left,180,.012,4)
        if points is None or len(points)<6:return None
        moved,ok,error=cv.calcOpticalFlowPyrLK(left,right,points,None)
        back,valid,_=cv.calcOpticalFlowPyrLK(right,left,moved,None)
        reliable=(ok[:,0]>0)&(valid[:,0]>0)&(error[:,0]<16)&(np.linalg.norm((back-points)[:,0],axis=1)<.7)
        delta=(moved-points)[:,0]
        motion=delta[reliable & (np.linalg.norm(delta,axis=1)>.32)]
        if len(motion)<max(6,len(points)*.12):return None
        center=np.median(motion,axis=0)
        speed=np.linalg.norm(center)
        if speed<.4 or np.median(np.linalg.norm(motion-center,axis=1))>.22*speed:return None
        vectors.append(center)
    vectors=np.array(vectors)
    speeds=np.linalg.norm(vectors,axis=1)
    direction=vectors/speeds[:,None]
    if np.min(direction@direction.mean(axis=0))<.80:return None
    return speeds


def travel_event(seq,a,b):
    speeds=travel_profile(seq)
    if speeds is None or len(speeds)<12:return None
    ticks=np.asarray(list(seq),float)
    centers=.5*(ticks[1:]+ticks[:-1])
    left,right=np.split(speeds,[len(speeds)//2])
    width=max(3,len(speeds)//6)
    approach,exit=np.median(left[:width]),np.median(right[-width:])
    ref=(approach+exit)/2
    if abs(approach-exit)>.09*ref or min(speeds)<.5*ref or max(speeds)>1.65*ref:return None
    relative=speeds/ref-1
    medians=np.array([np.median(x) for x in np.lib.stride_tricks.sliding_window_view(relative,width)])
    i=int(np.argmax(abs(medians)))
    center=centers[i+width//2]
    change=float(medians[i])
    if abs(change)<.13 or not a+.18*(b-a)<center<b-.18*(b-a):return None
    if np.mean(np.sign(change)*relative[i:i+width]>.08)<.75:return None
    return dict(kind='travel',frame=float(center),change=round(change,4),
                knots=centers.tolist(),rates=(ref/speeds-1).tolist(),limit=.115)


def interpolate(first,last,t):
    """Bidirectional, flow-compensated fallback when RIFE isn't available."""
    h,w=first.shape[:2]
    scale=min(1,600/max(h,w))
    size=round(w*scale),round(h*scale)
    pair=[cv.resize(cv.cvtColor(f,cv.COLOR_BGR2GRAY),size,interpolation=cv.INTER_AREA) for f in (first,last)]
    def warp(frame,src,dst,fraction):
        vectors=cv.calcOpticalFlowFarneback(src,dst,None,.5,4,17,4,5,1.2,0)
        field=cv.resize(vectors,(w,h))
        field*=(-fraction*w/size[0],-fraction*h/size[1])
        field[:,:,0]+=np.arange(w)
        field[:,:,1]+=np.arange(h)[:,None]
        return cv.remap(frame,field,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT)
    return cv.addWeighted(warp(first,*pair,t),1-t,warp(last,*pair[::-1],1-t),t,0)
