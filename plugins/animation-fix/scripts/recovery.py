"""Source-relative movement checks and repair of a repeated support phase."""
import cv2 as cv
import numpy as np

from cadence import smootherstep
from trajectory import require


def profile(seq):
    """Compare equal physical time intervals even on a double-rate preview."""
    prev=None
    rows=[]
    for n,im in seq.items():
        if n%1:continue
        h,w=im.shape[:2]
        s=min(1,480/w,320/h)
        gray=cv.cvtColor(cv.resize(im,(max(8,round(w*s)),max(8,round(h*s))),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
        if prev is not None:
            delta=cv.absdiff(prev,gray)
            pt=cv.goodFeaturesToTrack(prev,650,.005,4)
            row=[]
            if pt is not None:
                dst,ok,err=cv.calcOpticalFlowPyrLK(prev,gray,pt,None,winSize=(19,19))
                back,good,_=cv.calcOpticalFlowPyrLK(gray,prev,dst,None,winSize=(19,19))
                valid=(ok[:,0]>0)&(err[:,0]<34)&(good[:,0]>0)&(np.linalg.norm((back-pt)[:,0],axis=1)<2)
                dist=np.linalg.norm((dst-pt)[:,0],axis=1)
            half=len(gray)//2
            for top,bottom in ((0,half),(half,len(gray))):
                d=np.nan
                if pt is not None:
                    use=valid&(pt[:,0,1]>=top)&(pt[:,0,1]<bottom)
                    if use.sum()>=6:d=float(np.percentile(dist[use],75))
                row.extend([d,float(delta[top:bottom].mean())])
            rows.append(row)
        prev=gray
    return np.asarray(rows,dtype=float).reshape(-1,2,2)


def source_profile(p,m,seq):
    if not m.get('edits'):return profile(seq)
    from studio import frames
    # Never use the last render as the original, even after a nested undo.
    return profile(dict(frames(p,m,False,int(min(seq)),int(max(seq)))))


def preservation(original,result,first):
    """Gate motion collapse in overlapping windows, independent of the last edit."""
    new=profile(result)
    require(new.shape==original.shape,'Source motion comparison lost frames.')
    length=len(new)
    width=min(length,16)
    checks=[]
    if width>=4:
        for i in sorted(set(range(0,length-width+1,4))|{length-width}):
            for k,name in enumerate(('upper','lower')):
                ref=original[i:i+width,k]
                out=new[i:i+width,k]
                delta0,delta1=ref[:,1].mean(),out[:,1].mean()
                if delta0<1.5 or (ref[:,1]>1).sum()<width*.55:continue
                change=delta1/delta0
                tracks=None
                good=np.isfinite(ref[:,0])
                if good.sum()>=.6*width and ref[good,0].mean()>.65:
                    tracks=np.nan_to_num(out[good,0]).mean()/ref[good,0].mean()
                ratio=change if tracks is None else .55*tracks+.45*change
                checks.append(dict(region=name,first=int(first+i),last=int(first+i+width),
                    motion=round(float(ratio),3),appearance=round(float(change),3),
                    travel=round(float(tracks),3) if tracks is not None else None))
    low=min(checks,key=lambda x:x['motion'],default=None)
    high=max(checks,key=lambda x:x['motion'],default=None)
    return dict(reference='original source at native fps',minimum=low,maximum=high,
                safe=not checks or (low['motion']>=.735 and high['motion']<=1.38))


def contacts(plan,seq):
    return sorted({n for n in plan.get('landings',[]) if type(n) is int and n in seq})


def match(plan,seq,a,b):
    """Constrain a visual diagnosis to consecutive, interior, periodic landings."""
    times=contacts(plan,seq)
    pair=plan.get('repeat',[])
    if len(times)<5 or len(pair)!=2 or not all(type(t) is int and t in times for t in pair):return None
    left,right=pair
    i=times.index(left)
    if i<1 or i+2>=len(times) or times[i+1]!=right:return None
    period=float(np.median(np.diff(times)))
    if not 3<=period<=20 or not .7*period<=right-left<=1.35*period:return None
    if not a+period<=left<right<=b-period or right-left>.137*(b-a):return None
    if min(np.diff(times[i-1:i+3]))<.62*period or max(np.diff(times[i-1:i+3]))>1.45*period:return None
    return dict(left=left,right=right,period=period)


def edge_cycle(seq,a,b,pair,count):
    """Find a matching full cycle at an actual clip boundary, never a section seam."""
    step=round(pair['period'])
    if abs(pair['right']-pair['left']-step)>max(1,.18*step):return None
    import turn
    exit_fit=turn.fit_exit(seq,a,b,pair,count)
    if exit_fit:return exit_fit
    options=[]
    for edge,anchor,sign,room in [('opening',a,1,pair['left']-a),('ending',b,-1,b-pair['right'])]:
        if anchor!=(1 if sign==1 else count) or room<4*step:continue
        # Compare several consecutive drawings. A single matching pose can
        # also occur in a reversal, a hold or a panning shot.
        band=[cv.resize(seq[anchor+sign*i],(192,108),interpolation=cv.INTER_AREA)
              for i in range(3*step+2)]
        speed=np.array([cv.absdiff(x,y).mean() for x,y in zip(band,band[1:])])
        if speed.min()<.4 or speed.max()>38:continue
        for lag in range(2*step-1,2*step+2):
            diff=np.array([cv.absdiff(band[i],band[lag+i]).mean() for i in range(step+1)])
            score=float(diff.mean()/speed.mean())
            if score>.88 or diff.max()>1.25*speed.mean():continue
            options.append(dict(edge=edge,step=step,cycle=lag,matchError=round(score,4)))
    return min(options,key=lambda x:x['matchError'],default=None)


def stride(seq,a,b,pair,between,stop,donor):
    """Exchange one false support for one clean edge step at native speed.

    Advance both paths by one tick per tick, easing only the transition
    between phases. The camera and body stay together. Never stretch time
    to fill the removed interval or change an interior selection endpoint.
    """
    require(donor is not None,'No matching boundary cycle. Keep the source pace.')
    if donor.get('turnLocked'):
        import turn
        return turn.reconstruct(seq,a,b,pair,between,stop,donor)
    step,cycle=donor['step'],donor['cycle']
    start=donor['edge']=='opening'
    join=pair['right'] if start else pair['left']
    require(0<step<cycle and a+step<=join<=b-step,'Unsafe stride span.')
    result=seq.copy()
    def blend(x,y,u):
        weight=float(smootherstep(u))
        if weight<.02:return seq[x]
        if weight>.98:return seq[y]
        return between(seq[x],seq[y],weight)
    for n in seq:
        require(not stop.is_set(),'Stopped')
        if n<a or n>b:continue
        inward=n-a if start else b-n
        direction=1 if start else -1
        shifted=n-direction*step
        if inward<step:
            result[n]=seq[shifted+direction*cycle]
        elif inward<2*step:
            result[n]=blend(shifted+direction*cycle,shifted,inward/step-1)
        else:
            result[n]=blend(shifted,n,.5+direction*(n-join)/step)
    return result,dict(**pair,**donor,join=join,minimumRate=1.,endpointRate=1.,
                       donorFrames=([a+cycle-step,a+cycle-1] if start else [b-cycle+1,b-cycle+step]))


def rhythm(seq):
    """Use source timestamps even for double-rate proposals."""
    from tempo import landmarks
    observed=landmarks({n:f for n,f in seq.items() if n%1==0},minimum_depth=.14)
    if observed is None:return None
    flights,stances=observed
    return .55*stances+.225*(flights[1:]+flights[:-1])


def pace_check(reference,result,fps):
    """Catch a missing step, a slower shot or a local dip over three steps."""
    if reference is None:return None
    actual=rhythm(result)
    scale=1000/float(fps)
    period=float(np.mean(np.diff(reference)))
    check=dict(sourceSteps=len(reference),sourceMs=round(period*scale,1),safe=False)
    if actual is None:
        return dict(check,reason='Could not verify the repaired footfalls.')
    after=float(np.mean(np.diff(actual)))
    check.update(resultSteps=len(actual),resultMs=round(after*scale,1))
    if len(reference)!=len(actual) or abs(after/period-1)>.025:
        return dict(check,reason='The repair changed the step count or overall pace.')
    windows=(actual[3:]-actual[:-3])/3
    baseline=(reference[3:]-reference[:-3])/3
    shifts=windows/baseline-1
    i=int(np.argmax(np.abs(shifts)))
    check.update(first=round(actual[i].item()),last=round(actual[i+3].item()),
                 localChange=round(float(shifts[i]),4))
    if abs(shifts[i])>.055:
        return dict(check,reason='The repair introduced a local change in pace.')
    return dict(check,safe=True)


def bridge(seq,a,b,n,between,stop,key=None):
    """Reconstruct a crossing with independent incoming and outgoing anchors."""
    require(a<n<b and n in seq,'No stable neighbors for the selected pose.')
    left=max(a,n-2)
    right=min(b,n+2)
    out=seq.copy()
    out[n]=key if key is not None else between(seq[left],seq[right],(n-left)/(right-left))
    for t in seq:
        require(not stop.is_set(),'Stopped')
        if left<t<n:out[t]=between(seq[left],out[n],(t-left)/(n-left))
        if n<t<right:out[t]=between(out[n],seq[right],(t-n)/(right-n))
    return out


def discontinuities(seq,a,b):
    """Locate sudden limb changes relative to movement in the adjacent half-cycle."""
    labels=[n for n in seq if n%1==0]
    if len(labels)<12:return []
    gray=[cv.resize(cv.cvtColor(seq[n],cv.COLOR_BGR2GRAY),(192,112),interpolation=cv.INTER_AREA) for n in labels]
    deltas=np.array([[np.mean(np.maximum(cv.absdiff(u[i:j],v[i:j]).astype(float)-12,0)) for i,j in ((12,56),(56,108))]
                     for u,v in zip(gray,gray[1:])])
    hits=[]
    for i,n in enumerate(labels[1:]):
        if not a<n<b or i<4 or i+4>=len(deltas):continue
        ref=np.sqrt(np.median(deltas[i-4:i],axis=0)*np.median(deltas[i+1:i+5],axis=0))
        ratio=(deltas[i]+1)/(ref+1)
        for k,r in enumerate(ratio):
            if r>1.48 and deltas[i,k]>3:
                hits.append(dict(frame=int(n),region=('upper','lower')[k],relativeChange=round(float(r),2)))
    return sorted(hits,key=lambda h:-h['relativeChange'])[:5]


def center(plan,a,b,default):
    if type(plan.get('target')) is int and a<plan['target']<b:return plan['target']
    for label in ('rebuild','exchange'):
        ns=[t for t in plan.get(label,[]) if type(t) is int and a<t<b]
        if ns:return int(np.median(ns))
    return max(a+1,min(b-1,int(round(default))))


def reason(stats):
    if stats['safe']:return ''
    row=stats['minimum'] if stats['minimum']['motion']<.735 else stats['maximum']
    return (f"Motion changed too much in the {row['region']} half at F {row['first']}–{row['last']} "
            f"({row['motion']:.0%} of original movement).")


def islands(im):
    """Small detached contours near a large dark silhouette on a light floor."""
    h,w=im.shape[:2]
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    floor=float(np.median(gray[-max(1,h//12):,::4]))
    ink=np.percentile(gray[h//2::4,::4],2)
    if floor-ink<90:return []
    cutoff=ink+.35*(floor-ink)
    count,ids,stats,centers=cv.connectedComponentsWithStats((gray<cutoff).astype('uint8'))
    if count>220:return []
    large=np.flatnonzero(stats[1:,4]>.012*h*w)+1
    if not len(large):return []
    result=[]
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        if not (max(6,.000036*h*w)<=area<.00072*h*w and max(bh,bw)<.058*h and y>h*.5):continue
        if x<.03*w or x+bw>.97*w or y+bh>.95*h:continue
        r=int(.09*h)
        near=ids[max(0,y-r):y+bh+r,max(0,x-r):x+bw+r]
        if not np.any(np.isin(near,large)):continue
        result.append((centers[i],(int(x),int(y),int(bw),int(bh)),ids==i,gray,cutoff))
    return result


def clear_fragments(original,trial,a,b,stop):
    """Remove transient interpolation debris only in flat background near a limb.

    Require no corresponding detached shape in the input or adjacent output
    poses. Never touch the main contour, drawing endpoints or static detail.
    """
    from functools import lru_cache
    dt=list(trial)[1]-min(trial)
    @lru_cache(maxsize=48)
    def nearby(n,source):
        return [c for c,*_ in islands((original if source else trial)[n])]
    cleaned=trial.copy()
    fixes=[]
    for n,f in trial.items():
        require(not stop.is_set(),'Stopped')
        if not a<n<b or f is original[n]:continue
        h,w=f.shape[:2]
        for center,box,component,gray,cutoff in islands(f):
            if any(np.linalg.norm(center-c)<h*.13 for k in (n-dt,n,n+dt)
                   for src in (True,False) if k!=n or src for c in nearby(k,src)):continue
            x,y,bw,bh=box
            r=max(3,round(.021*h))
            x0,y0=max(0,x-2*r),max(0,y-2*r)
            roi=np.s_[y0:y+bh+2*r,x0:x+bw+2*r]
            part=component[roi].astype('uint8')
            dark=((gray[roi]<cutoff)&~component[roi]).astype('uint8')
            dist=cv.distanceTransform(1-part,cv.DIST_L2,5)
            other=cv.distanceTransform(1-dark,cv.DIST_L2,5)
            ring=(dist>=r)&(dist<=1.5*r)&(other>r*.65)
            if ring.sum()<r*r:continue
            local=gray[roi][ring]
            mid=np.median(local)
            if mid<cutoff+45:continue
            ring&=np.abs(gray[roi].astype(float)-mid)<14
            if ring.sum()<.58*len(local):continue
            mask=((dist<=r)&(other>dist*.7+1)).astype('uint8')
            if np.any((part==1)&(mask==0)):continue
            # Interpolate just the background. Keep the neighboring limb's edge intact.
            patch=cleaned[n][roi].copy()
            # Keep the boundary of a broad shadow below the artifact.
            shadow=((gray[roi]<mid-30)&(dist>.4*r)).astype('uint8')
            connected,_,regions,_=cv.connectedComponentsWithStats(shadow)
            if connected>1:
                for xx,yy,ww,hh,area in regions[1:]:
                    if ww>3*r and yy>y-y0+bh:mask[yy:]=0
            yy,xx=np.indices(dist.shape)
            mat=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
            fit=np.linalg.lstsq(mat[ring],patch[ring].astype(float),rcond=None)[0]
            weight=(mask*smootherstep((r-dist)/(.45*r)))[...,None]
            patch=np.clip(.5+patch*(1-weight)+(mat@fit)*weight,0,255).astype('uint8')
            if cleaned[n] is f:cleaned[n]=f.copy()
            cleaned[n][roi]=patch
            fixes.append(dict(frame=float(n),box=box))
    return cleaned,fixes
