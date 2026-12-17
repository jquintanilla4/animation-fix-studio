"""Test a spatial correction for a foreshortened run. Never resample time."""
import cv2 as cv
import numpy as np

from cadence import smootherstep as ease
from recovery import rhythm, profile
from turn import neckline
from trajectory import require


def trace(seq):
    """Measure leg spread and silhouette area swept per exposure, at native fps."""
    rows=[]
    prev=None
    for n,f in seq.items():
        if n%1:continue
        h,w=f.shape[:2]
        g=cv.cvtColor(f[round(.56*h):round(.96*h)],cv.COLOR_BGR2GRAY)
        mask=g<78
        y,x=np.where(mask)
        if not .009*h*h<len(x)<.19*h*h or np.ptp(x)>.85*h:return None
        if x.min()<.08*w or x.max()>.92*w:return None
        swept=0 if prev is None else np.count_nonzero(prev!=mask)/h**2
        rows.append((x.std()/h,swept,y.max()+round(.56*h)))
        prev=mask
    return np.array(rows)


def detect(seq,a,b):
    contacts=rhythm(seq)
    if contacts is None:return
    step=round(float(np.median(np.diff(contacts))))
    if not 4<=step<=18 or len(contacts)<7:return
    data=trace(seq)
    if data is None or len(data)<8*step+1:return
    # Compare full cycles centred on the turn and three steps either side.
    # Both flanks must show greater travel AND width at comparable cadence.
    scores=[]
    first=int(min(seq))
    for i in range(4*step,len(data)-4*step+1):
        n=i+first
        if min(n-a,b-n)<2*step:continue
        def mean(j):return data[j-step:j+step,:2].mean(axis=0)
        base=np.minimum(mean(i-3*step),mean(i+3*step))
        if min(base)<.008:continue
        width,motion=mean(i)/base
        if width>.74 or motion>.76:continue
        local=contacts[abs(contacts-n)<=3.5*step]
        if len(local)<5 or max(abs(np.diff(local)/step-1))>.18:continue
        scores.append((width+motion,n,width,motion))
    if not scores:return
    _,center,width,motion=min(scores)
    start,end=max(a,center-3*step),min(b,center+3*step)
    h,w=seq[center].shape[:2]
    anchors=[neckline(seq[n]) for n in range(start,end+1)]
    if None in anchors or np.max(np.linalg.norm(np.diff(anchors,axis=0),axis=1))>.055*h:return
    floor=np.percentile(data[start-first:end-first+1,2],95)
    if not .85*h<floor<.95*h:return
    return dict(frame=center,start=start,end=end,step=step,spreadRatio=round(float(width),3),
                motionRatio=round(float(motion),3),floor=round(float(floor),2))


def apply(seq,event,amount,stop):
    """Reinforce the running arc at measured flight peaks, pinning each landing."""
    from turn import matte
    from tempo import landmarks
    start,center,end=(event[k] for k in ('start','frame','end'))
    out=seq.copy()
    h,w=seq[center].shape[:2]
    yy,xx=np.mgrid[:h,:w].astype('float32')
    y=yy/h
    floor=event['floor']
    phases=landmarks({n:f for n,f in seq.items() if not n%1},minimum_depth=.14)
    require(phases is not None,'Cannot locate the takeoffs.')
    flights=phases[0]
    for n,f in seq.items():
        if not start<n<end:continue
        require(not stop.is_set(),'Stopped')
        strength=amount*float(ease((n-start)/(.78*(center-start)))*ease((end-n)/(.78*(end-center))))
        g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
        hip=np.where(g[round(.45*h):round(.51*h)]<78)[1]
        foot=np.where(g[round(.70*h):round(.96*h)]<78)[0]
        require(len(hip) and len(foot),'Lost the runner silhouette.')
        x=(xx-np.median(hip).astype(np.float32))/h
        bottom=round(.70*h)+foot.max()
        flight=float(ease((floor-bottom-.014*h)/(.063*h)))
        # Smooth center-of-mass arc following the original airborne peaks.
        phase=np.interp(n,flights,np.arange(len(flights)))
        bob=float(.5+.5*np.cos(phase*np.pi*2))
        arms=ease((abs(x)-.015)/.10)*ease((.29-abs(x))/.08)*ease((y-.255)/.08)*ease((.56-y)/.09)
        legs=ease((y-.45)/.19)*ease((.28-abs(x))/.10)
        pin=ease((y-.65)/.18)
        legs*=1-pin*(1-flight)
        lift=(.021*bob-.004)*(1-pin)+.018*bob*flight*pin
        # Soft isolation for a figure moving against a lighter background.
        mask=matte(f)
        mask[round(.78*h):]=255*(g[round(.78*h):]<86).astype('uint8')
        size=max(3,2*round(h*.012)+1)
        mask=cv.morphologyEx(mask,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size)))
        # Keep only the central figure, avoiding isolated scene edges.
        count,labels,stats,centers=cv.connectedComponentsWithStats(mask)
        require(count>=2,'No isolated runner.')
        index=1+np.argmax(stats[1:,cv.CC_STAT_AREA])
        left,top,bw,bh,area=stats[index]
        require(.58*h<bh<.98*h and .03*h*h<area<.48*h*h and top>.03*h and
                left>.02*w and left+bw<.98*w,'Cannot isolate a full-height runner.')
        mask=(labels==index).astype('uint8')
        mask[round(.69*h):]=g[round(.69*h):]<86
        mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
        xp=xx-h*strength*.095*x*legs
        yp=yy-h*strength*(.14*(y-.39)*arms-lift)
        moved=cv.remap(f,xp,yp,cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
        # Replace only the old and new silhouettes, preserving background lines.
        target=cv.remap(mask,xp,yp,cv.INTER_NEAREST)
        union=cv.bitwise_or(mask,target)
        alpha=cv.GaussianBlur(cv.dilate(union,np.ones((3,3),np.uint8)).astype('float32'),(0,0),1)
        out[n]=cv.blendLinear(moved,f,alpha,1-alpha)
    return out


def evaluate(seq,out,event):
    before,after=trace(seq),trace(out)
    if before is None or after is None:return dict(event,safe=False)
    i=event['frame']-int(min(seq))
    r=event['step']
    region=slice(i-r,i+r)
    initial=before[region,1].mean()
    if initial<=0:return dict(event,safe=False)
    change=after[region,1].mean()/initial-1
    def travel(frames):
        period={n:f for n,f in frames.items() if event['frame']-r-1<=n<event['frame']+r}
        tracks=profile(period)[:,1,0]
        valid=tracks[np.isfinite(tracks)]
        return float(valid.mean()) if len(valid)>=1.5*r else 0.
    prior=travel(seq)
    gain=travel(out)/prior-1 if prior>.5 else None
    old,new=rhythm(seq),rhythm(out)
    shift=None if old is None or new is None or len(old)!=len(new) else float(max(abs(new-old)))
    return dict(event,sweptChange=round(float(change),4),maxStanceShift=shift,
                travelChange=round(gain,4) if gain is not None else None,
                safe=bool(gain is not None and .015<gain<.35 and shift is not None and shift<.32 and .02<change<.28))


def already_applied(m,dip):
    """Follow only active edit ancestry, so undo enables a new trial."""
    prior={e['id']:e for e in m.get('history',[]) if 'start' in e}
    prior.update({e['id']:e for e in m.get('edits',[]) if e.get('status')=='replaced'})
    active=[e for e in m.get('edits',[]) if e.get('status') in ('applied','accepted')]
    seen=set()
    while active:
        edit=active.pop()
        if edit.get('id') in seen:continue
        seen.add(edit.get('id'))
        event=(edit.get('checks',{}).get('metrics',{}).get('projection') or
               m.get('projectionChecks',{}).get(edit.get('group')))
        if event and event['start']<=dip['end'] and dip['start']<=event['end']:return True
        for key in edit.get('priorIds',[]) or [edit.get('prior')]:
            if key in prior:active.append(prior[key])
    return False


def strength(event):
    """Scale swing with the measured dip, capping severe foreshortening."""
    return float(np.clip(1.4-event['motionRatio'], .65, 1.))
