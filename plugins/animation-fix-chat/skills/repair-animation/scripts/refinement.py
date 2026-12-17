"""Refine a provisional repair without moving the accepted baseline."""
import cv2 as cv
import numpy as np
import projection, turn
from trajectory import candidate, require
from cadence import smootherstep


def request(verdict,a,b):
    """Only a positive, structured observation can justify saving a partial."""
    if not verdict.get('coreImproved') or verdict.get('confidence') not in ('medium','high'):
        return None
    fields={}
    for key in ('turnFrames','haloFrames','jitterFrames'):
        fields[key]=sorted({n for n in verdict.get(key,[]) if type(n) is int and a<n<b})
    return fields


def shoulders(source,trial,frames,a,b,stop):
    """Ease a premature change in shoulder width, leaving the head and feet pinned."""
    out=trial.copy()
    def width(im,anchor):
        h=im.shape[0]
        y,x=anchor
        band=turn.matte(im)[y+round(.035*h):y+round(.105*h),
                            max(0,x-round(.22*h)):x+round(.22*h)]
        return float(np.median(np.count_nonzero(band,axis=1)))
    # A shift in support also changes the arms. Limit the correction to
    # sustained narrowing/widening measured across several exposures.
    indices=sorted({k for n in frames for k in range(max(a+1,n-3),min(b,n+4))})
    gains={}
    for n in indices:
        require(not stop.is_set(),'Stopped')
        f=trial[n]
        if f is source[n] or np.array_equal(f,source[n]):continue
        h,w=f.shape[:2]
        anchor=turn.neckline(f)
        other=turn.neckline(source[n])
        if anchor is None or other is None:continue
        measured=width(f,anchor)
        expected=width(source[n],other)
        if min(measured,expected)<.075*h:continue
        gains[n]=float(np.clip(expected/measured-1,-.16,.16))
    adjusted=[]
    for n in indices:
        if n not in gains:continue
        require(not stop.is_set(),'Stopped')
        gain=sum(weight*gains.get(n+i-2,0.) for i,weight in enumerate((1,4,6,4,1)))/16
        gain*=.65*float(smootherstep(min(n-a,b-n)/3))
        if abs(gain)<.012:continue
        f=trial[n]
        h,w=f.shape[:2]
        y,x=turn.neckline(f)
        yy,xx=np.ogrid[:h,:w]
        off=(xx-x)/h
        level=(yy-y)/h
        envelope=smootherstep((level-.012)/.06)*smootherstep((.27-level)/.13)
        envelope=envelope*smootherstep((.27-abs(off))/.12)*smootherstep(abs(off)/.06)
        mask=cv.GaussianBlur(cv.dilate(turn.matte(f),turn.disk(h,.026)),(0,0),max(1,h*.01))
        dx=(xx-x)*envelope*gain*(mask/255.)
        out[n]=cv.remap(f,(xx-dx).astype('float32'),np.broadcast_to(yy,(h,w)).astype('float32'),
                        cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
        adjusted.append(n)
    return out,adjusted


def check_drive(parent,a,b,plan,m,stop):
    """Correct a supported projection dip once, even if the stride passes on its first try."""
    result=parent
    notes={}
    if plan.get('frontalRun') and not plan.get('projection') and not plan.get('driveMetrics'):
        dip=projection.detect(parent,a,b)
        if dip and not projection.already_applied(m,dip):
            for factor in (1.,.65):
                try:
                    amount=factor*projection.strength(dip)
                    test=projection.apply(parent,dip,amount,stop)
                    check=projection.evaluate(parent,test,dip)
                except ValueError:
                    if stop.is_set():raise
                    break
                if check['safe']:
                    result=test
                    notes.update(projection=check,amount=amount)
                    break
    return result,notes


def prepare_stride(parent,a,b,plan,m,restored,between,stop):
    """Check measured pace and residual outline damage before the first comparison."""
    import coat
    result,notes=check_drive(parent,a,b,plan,m,stop)
    targets=edge_targets(dict(haloFrames=[]),restored,[],plan.get('refinedFrames',{}))
    isolated=coat.uncovered(targets,plan.get('coatSpans',[]))
    if isolated:
        details=[]
        result,fixed=mend_edges(result,isolated,a,b,between,stop,details)
        if fixed:notes['edgeFrames']=fixed
        if details:notes['fabric']=details
    return result,notes


def refine(base,parent,a,b,plan,review,m,stop):
    """Every operation starts with the retained pixels. Never interpolate the old fault back in."""
    result,notes=check_drive(parent,a,b,plan,m,stop)
    if review['turnFrames'] and plan.get('stride',{}).get('turnLocked'):
        result,adjusted=shoulders(base,result,review['turnFrames'],a,b,stop)
        if adjusted:notes['turnFrames']=adjusted
    # A local arc correction can settle the remaining hitch. Keep all anchors
    # and the original clock, and leave distant poses alone.
    residual=review['jitterFrames']
    if residual and len(residual)<=8 and residual[-1]-residual[0]<=10:
        first=max(a,residual[0]-2)
        last=min(b,residual[-1]+2)
        window={n:f for n,f in result.items() if first<=n<=last}
        local=dict(box=plan['box'],landings=plan.get('landings',[]),rebuild=[],easeTiming=True)
        fixed=candidate(window,first,last,local,None,stop,.65,0,0)
        result=dict(result)
        result.update(fixed)
        notes['jitterFrames']=[first+1,last-1]
    return result,notes


def isolated_drawings(parent,frames,a,b,stop):
    """Only use adjacent, intact poses in the same shot."""
    for n in frames:
        require(not stop.is_set(),'Stopped')
        if not a<n<b or n-1 in frames or n+1 in frames:continue
        f=parent[n]
        h,w=f.shape[:2]
        anchors=[turn.neckline(parent[k]) for k in (n-1,n,n+1)]
        if None in anchors or np.max(np.linalg.norm(np.diff(anchors,axis=0),axis=1))>.055*h:continue
        if any(cv.absdiff(cv.resize(parent[k],(96,54)),cv.resize(f,(96,54))).mean()>32
               for k in (n-1,n+1)):continue
        yield n,f,anchors[1]


def mend_edges(parent,frames,a,b,between,stop,details=None):
    """Use clean adjacent drawings for a one-exposure break in an outer contour."""
    out=parent.copy()
    fixed=[]
    for n,f,anchor in isolated_drawings(parent,frames,a,b,stop):
        h,w=f.shape[:2]
        y,x=anchor
        # Protect head, central gestures, knees, contacts and reflections.
        yy,xx=np.ogrid[:h,:w]
        margin=smootherstep((abs(xx-x)/h-.163)/.086)
        band=smootherstep((yy-y)/(.10*h))*smootherstep((.65-yy/h)/.09)
        mask=band*margin*smootherstep((.6-abs(xx-x)/h)/.12)
        middle=between(parent[n-1],parent[n+1],.5)
        # Replace only connected areas of disagreement near a drawn edge.
        changed=cv.cvtColor(cv.absdiff(middle,f),cv.COLOR_BGR2GRAY)
        edge=cv.Canny(cv.cvtColor(middle,cv.COLOR_BGR2GRAY),30,80)
        points=(changed>12)&(mask>.25)&(cv.dilate(edge,turn.disk(h,.055))>0)
        if not .00015<points.mean()<.035:continue
        expanded=cv.dilate(points.astype('uint8')*255,turn.disk(h,.105))
        alpha=(mask*cv.GaussianBlur(expanded,(0,0),h*.014)/255).astype('float32')
        # A neighbouring boot or glove can sweep into the same area as a
        # pale garment. Never borrow its pixels or a feathered shadow of it.
        fixedGray=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
        midGray=cv.cvtColor(middle,cv.COLOR_BGR2GRAY)
        dark=(np.minimum(fixedGray,midGray)<94).astype('float32')
        density=cv.blur(dark,turn.disk(h,.035).shape)
        solid=cv.dilate((density>.15).astype('uint8'),turn.disk(h,.075))
        clearance=cv.distanceTransform(1-solid,cv.DIST_L2,3)
        alpha*=smootherstep(clearance/max(2,h*.026))
        alpha*=smootherstep((.55-yy/h)/.045)
        alpha[dark>0]=0
        if not np.any((alpha>.5)&points):continue
        out[n]=cv.blendLinear(f,middle,1-alpha,alpha)
        if details is not None:
            out[n],item=fabric_detail(out[n],middle,[parent[n-1],parent[n+1]],anchor)
            if item:details.append(dict(frame=n,**item))
        fixed.append(n)
    return out,fixed


def remaining(review,plan):
    # Allow another pass only for work that has not already been performed.
    if not review:return None
    done=plan.get('refinedFrames',{})
    fresh={k:[n for n in v if n not in done.get(k,[])] for k,v in review.items()}
    if any(fresh.values()) or (plan.get('frontalRun') and not plan.get('refinement')):
        return fresh


def edge_targets(review,prior,extra,done):
    # Refine a soft silhouette left by a plate restoration only when the
    # remaining exposure has clean neighbours. Never smooth an entire run.
    cleaned={x['frame'] for x in extra}
    residual={x['frame'] for x in prior+extra if x['after']>.5 and not x.get('trailingShadow')}
    residual.update(set(review['haloFrames'])-cleaned)
    return sorted(residual-set(done.get('haloFrames',[])))


def completed(plan,settings,review):
    done={k:set(v) for k,v in plan.get('refinedFrames',{}).items()}
    for key in ('turnFrames','jitterFrames'):
        done.setdefault(key,set()).update(review[key])
    done.setdefault('haloFrames',set()).update(settings.get('edgeFrames',[]))
    return {k:sorted(v) for k,v in done.items()}


def fabric_detail(f,middle,neighbors,anchor):
    """Recover an isolated lost line on pale fabric after silhouette compositing."""
    h,w=f.shape[:2]
    if h<144:return f,None
    y,x=anchor
    yy,xx=np.ogrid[:h,:w]
    gray=lambda im:cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    a,b=gray(f),gray(middle)
    def edges(g):
        return cv.Canny(cv.GaussianBlur(g,(3,3),.75),32,76)
    def bright(im):
        return cv.dilate(np.min(im,axis=2),turn.disk(h,.025))>218
    # A dark moving object can cross the coat. Protect its solid pixels and
    # a narrow margin, including anything found only in the new drawing.
    dark=cv.dilate((np.minimum(a,b)<90).astype('uint8'),turn.disk(h,.022))
    outer=(abs(xx-x)>.20*h)&(abs(xx-x)<.59*h)&(yy>y+.03*h)&(yy<.55*h)&(dark==0)
    common=outer&bright(f)&bright(middle)
    def contrast(g):
        return cv.magnitude(cv.Sobel(g,cv.CV_32F,1,0),cv.Sobel(g,cv.CV_32F,0,1))
    def missing(g):
        return cv.dilate(edges(g),turn.disk(h,.012))==0
    lost=common&(edges(b)>0)&missing(a)
    if lost.sum()<.06*h:return f,None
    diff=cv.absdiff(a,b)
    clusters=cv.findContours(cv.dilate(lost.astype('uint8'),turn.disk(h,.04)),
                             cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    seeds=np.zeros_like(a)
    for c in clusters:
        u,v,bw,bh=cv.boundingRect(c)
        if max(bw,bh)>.17*h:continue
        loc=np.s_[v:v+bh,u:u+bw]
        gap=lost[loc]
        if gap.sum()<.06*h or np.mean(diff[loc][gap])<26:continue
        # A sharp but displaced contour is motion, not lost detail. Require
        # a local loss of gradient and matching pale, lined material on both sides.
        if contrast(a[loc])[gap].mean()>.45*contrast(b[loc])[gap].mean():continue
        pad=round(.055*h)
        context=np.s_[max(0,v-pad):v+bh+pad,max(0,u-pad):u+bw+pad]
        def supported(im):
            patch=im[context]
            return np.sum((edges(gray(patch))>0)&bright(patch))>.06*h
        if not all(supported(im) for im in neighbors):continue
        seeds[loc][gap]=255
    if not seeds.any():return f,None
    u,v,bw,bh=cv.boundingRect(seeds)
    if max(bw,bh)>.17*h:return f,None
    # Register the intact fabric above the gap. A midpoint can follow the
    # moving hem well while missing the fixed fold next to the hand.
    r=round(h*.047)
    cx=u+bw//2
    left,right=cx-round(.071*h),cx+round(.025*h)
    top,bottom=v-round(.039*h),v+round(.038*h)
    if cx>x:left,right=2*cx-right,2*cx-left
    if min(left,top,w-right,h-bottom)<r:return f,None
    ref=a[top:bottom,left:right]
    valid=cv.erode((ref>95).astype('uint8'),turn.disk(h,.01))
    if valid.mean()<.45 or ref[valid>0].std()<12:return f,None
    scores=cv.matchTemplate(b[top-r:bottom+r,left-r:right+r],ref,cv.TM_SQDIFF,mask=valid)
    best,_,offset,_=cv.minMaxLoc(scores)
    dx,dy=offset[0]-r,offset[1]-r
    if np.hypot(dx,dy)>r:return f,None
    if best<.8*scores[r,r]:
        # Taper to zero toward the free end of the flap.
        along=(xx-cx)*np.sign(x-cx)
        weight=smootherstep((v+bh+.042*h-yy)/(.086*h))*smootherstep((along/h+.117)/.076)
        weight*=smootherstep((v+bh+.026*h-yy-along)/(.072*h))
        middle=cv.remap(middle,(xx+weight*dx).astype('float32'),(yy+weight*dy).astype('float32'),cv.INTER_CUBIC)
        b=gray(middle)
    dark=cv.dilate((np.minimum(a,b)<90).astype('uint8'),turn.disk(h,.012))
    allowed=(abs(xx-x)>.15*h)&(abs(xx-x)<.59*h)&(yy>y+.03*h)&(yy<.55*h)&(dark==0)
    clearance=cv.distanceTransform(allowed.astype('uint8'),cv.DIST_L2,3)
    distance=cv.distanceTransform(255-seeds,cv.DIST_L2,3)
    alpha=(smootherstep((.122-distance/h)/.056)*smootherstep(clearance/(.016*h))).astype('float32')
    alpha*=smootherstep((.55-yy/h)/.04)*smootherstep((abs(xx-x)/h-.15)/.048)
    # Leave flat scenery away from the stroke untouched.
    detail=cv.dilate((cv.absdiff(a,b)>12).astype('uint8'),turn.disk(h,.017))
    alpha*=cv.GaussianBlur(detail.astype('float32'),(0,0),.004*h)
    alpha[alpha<.01]=0
    target=(alpha>.9)&(edges(b)>0)&bright(middle)&missing(a)
    before=int(target.sum())
    if before<.035*h:return f,None
    out=cv.blendLinear(f,middle,1-alpha,alpha)
    out[alpha==0]=f[alpha==0]
    after=int(np.sum(target&missing(gray(out))))
    changed=np.any(out!=f,axis=2)
    if after>.2*before or not changed.any() or changed.mean()>.018:return f,None
    # A translated line can also fill the gap. Require a net gain in
    # well-defined strokes and local contrast across the full opaque patch.
    patch=(alpha>.85)&(b>120)
    def strength(im):
        g=contrast(im)[patch]
        return np.count_nonzero(g>125),float(g@g)/max(float(g.sum()),1.)
    count,score=strength(a)
    new_count,new_score=strength(gray(out))
    if new_count<=1.05*count or new_score<=1.04*score:return f,None
    return out,dict(box=list(cv.boundingRect(changed.astype('uint8'))),missingBefore=before,
                    missingAfter=after,pixels=int(changed.sum()))

def restore_fabric(parent,m,a,b,between,stop):
    """Recheck only previously reconstructed edges on the active cut."""
    frames=set()
    for e in m.get('edits',[]):
        if e['status']=='applied':
            plan=e.get('checks',{}).get('plan',{})
            notes=plan.get('refinement') or {}
            eligible=set(plan.get('refinedFrames',{}).get('haloFrames',[])+notes.get('edgeFrames',[]))
            eligible={n for n in eligible if e['start']<=n<=e['end']}
        elif e['status']=='accepted':
            group=e.get('group')
            notes=m.get('refinements',{}).get(group,{})
            done=m.get('motionGroups',{}).get(group,{}).get('refinedFrames',{})
            eligible={e['frame']}.intersection(notes.get('edgeFrames',[])+done.get('haloFrames',[]))
        else:continue
        frames.update(eligible-{item['frame'] for item in notes.get('fabric',[])})
    details=[]
    out=parent.copy()
    for n,f,anchor in isolated_drawings(parent,sorted(frames),a,b,stop):
        neighbors=[parent[n-1],parent[n+1]]
        middle=between(*neighbors,.5)
        out[n],item=fabric_detail(f,middle,neighbors,anchor)
        if item:details.append(dict(frame=n,**item))
    return out,details
