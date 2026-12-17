"""Rebuild a runner's exit on the original camera and head timeline."""
import cv2 as cv
import numpy as np
from cadence import smootherstep
from trajectory import require


def signature(seq):
    # Sample on native timestamps even when the preview has extra in-betweens.
    # The upper strip and outer background are less sensitive to gait phase.
    views=[]
    for n,im in seq.items():
        if n%1:continue
        g=cv.cvtColor(cv.resize(im,(160,90),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
        views.append(np.r_[g[:18].ravel(),g[18:65,:24].ravel(),g[18:65,-24:].ravel()])
    return np.asarray(views,dtype=np.float32)


def playback(ref,seq,first,fps):
    """Look for a persistent time shift over overlapping half-second windows."""
    trial=signature(seq)
    require(trial.shape==ref.shape,'Turn comparison lost samples.')
    radius=max(2,round(.3*fps))
    width=max(4,round(.5*fps))
    if len(ref)<2*radius+width:return None
    # Integrate over ~120 ms to suppress one-frame exposure noise.
    def integrate(v):
        r=max(1,round(.06*fps))
        return cv.blur(v,(1,2*r+1))
    ref,trial=integrate(ref),integrate(trial)
    losses=[]
    for lag in range(-radius,radius+1):
        d=np.abs(trial[radius:len(ref)-radius]-ref[radius-lag:len(ref)-radius-lag]).mean(axis=1)
        losses.append(np.convolve(d,np.ones(width)/width,'valid'))
    losses=np.array(losses)
    best=losses.argmin(axis=0)
    base=losses[radius]
    gain=base-losses.min(axis=0)
    supported=(base>1.5)&(gain>.55*base)&(np.abs(best-radius)>1)
    i=int(np.argmax(gain*supported))
    lag=int(best[i]-radius) if supported.any() else 0
    start=int(first+radius+i)
    return dict(safe=lag==0,lagFrames=lag,lagMs=round(1000*lag/fps,1),
                first=start if lag else None,last=start+width-1 if lag else None,
                samples=len(ref),fps=fps,window=width,
                reason=f'Turn timing shifted by {lag:+d} frames near F {start}.' if lag else '')


def neckline(f):
    """Conservative support for a dark costume against a light plain background."""
    h,w=f.shape[:2]
    g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    if np.median(g[-max(1,h//12):,::6])<120:return None
    count,ids,stats,_=cv.connectedComponentsWithStats((g<73).astype('uint8'))
    if count>220:return None
    options=[]
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        if .12*h<y<.29*h and y+bh>.29*h and area>.00045*h*w:
            center=np.median(np.where(ids[y:y+max(2,round(h*.02))]==i)[1])
            if .25*w<center<.75*w:options.append((int(y),round(center)))
    return min(options,default=None)


def fit_exit(seq,a,b,pair,count):
    """Only exchange phase after the crossing when a usable exit cycle exists."""
    if b!=count:return None
    step=round(pair['period'])
    if step<4 or b-pair['right']<4*step or abs(pair['right']-pair['left']-step)>1:return None
    # Align the exchange with an observed flight, not a fixed clip timestamp.
    from tempo import landmarks
    native={n:f for n,f in seq.items() if not n%1}
    phases=landmarks(native,minimum_depth=.14)
    if phases is None:return None
    flights=phases[0]
    join=round(float(flights[np.argmin(abs(flights-(pair['right']-step*.33)))]))
    if not pair['left']<join<pair['right'] or join-a<step:return None
    anchors=[neckline(native[i]) for i in range(join,b+1)]
    if None in anchors or abs(anchors[-1][1]-anchors[0][1])<.014*seq[b].shape[1]:return None
    h,w=seq[a].shape[:2]
    if np.max(np.linalg.norm(np.diff(anchors,axis=0),axis=1))>.055*h:return None
    # A widening leg silhouette signals the exit from a foreshortened view.
    def spread(i):
        g=cv.cvtColor(native[i][round(h*.57):round(h*.83)],cv.COLOR_BGR2GRAY)
        xs=np.where(g<78)[1]
        return float(np.std(xs)) if len(xs)>.002*h*w else 0
    widths=np.array([spread(i) for i in range(join,b+1)])
    if widths.min()<.012*h:return None
    ratio=float(np.median(widths[-2*step:])/np.median(widths[:step]))
    if ratio<1.28:return None
    return dict(edge='ending',step=step,cycle=2*step,join=join,turnLocked=True,
                compression=min(.24,(ratio-1)*.3),unchangedThrough=join-max(2,round(step/3))-1,
                donorFrames=[b-2*step+1,b-step])


def disk(h,fraction):
    size=max(3,2*round(h*fraction/2)+1)
    return np.ones((size,size),np.uint8)


def matte(f):
    h,w=f.shape[:2]
    gray=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    edges=cv.Canny(cv.GaussianBlur(gray,(5,5),1.15),45,105)
    cs=cv.findContours(cv.dilate(edges,disk(h,.011)),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    mask=np.zeros_like(edges)
    cv.drawContours(mask,[c for c in cs if cv.contourArea(c)>.001*h*w],-1,255,-1)
    return mask


def arm_and_coat(frame,n,join,step,side,late):
    """Ease the leading arm out of the crossing, and carry the coat into profile."""
    h,w=frame.shape[:2]
    anchor=neckline(frame)
    require(anchor is not None,'No stable shoulder for the arm exchange.')
    y,x=anchor
    yy,xx=np.mgrid[:h,:w].astype('float32')
    dx=(xx-x)*side/h
    dy=(yy-y)/h
    # The outgoing arm must follow the elbow into the lead over several
    # exposures. Confine the correction to the forearm side of the torso.
    pos=(n-join)*6/step
    move=np.interp(pos,[-3,-2,-1,0,1,2],[0,.009,.029,-.027,-.009,0])
    envelope=smootherstep((dx-.01)/.119)*smootherstep((dy-.02)/.080)*smootherstep((.245-dy)/.095)
    # The free end of a garment trails at a wider angle in profile. Let
    # the earlier and later cycles have distinct paths with the same cadence.
    wing=smootherstep((-dx-.16)/.23)*smootherstep((dy-.06)/.10)*smootherstep((.45-dy)/.11)
    lift=late*.032*wing
    pull=late*.038*wing
    xp=xx-side*h*(move*envelope-pull)
    yp=yy+h*lift
    return cv.remap(frame,xp.astype('float32'),yp.astype('float32'),cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)


def register(source,pose,amount):
    """Keep the source head and peripheral camera motion, fit the moving torso under it."""
    h,w=source.shape[:2]
    anchors=neckline(source),neckline(pose)
    require(None not in anchors,'Cannot align the torso with the original turn.')
    (y,x),(v,u)=anchors
    require(np.hypot(x-u,y-v)<.09*h,'Torso alignment is ambiguous.')
    yy,xx=np.mgrid[:h,:w].astype('float32')
    taper=smootherstep((yy-y)/(.23*h))
    xp=xx-(x-u)*(1-taper*.6)+(xx-w/2)*smootherstep((yy-y)/(.55*h))*amount
    yp=yy-(y-v)*(1-taper)
    layer=cv.remap(pose,xp.astype('float32'),yp.astype('float32'),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    union=cv.bitwise_or(matte(source),matte(layer))
    mask=cv.GaussianBlur(cv.dilate(union,disk(h,.026)),(0,0),h*.009)/255.
    # Protect a connected warm head above the dark collar. Reject weak mattes.
    warm=(source[:,:,2].astype(float)-source[:,:,0]>13)&(abs(xx-x)<.16*h)&(yy<y+.045*h)&(yy>y-.23*h)
    cs=cv.findContours(warm.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    parts=[c for c in cs if cv.contourArea(c)>.00015*h*h]
    require(parts,'Cannot isolate the head for this turn.')
    hull=cv.convexHull(np.vstack(parts))
    require(.003*h*h<cv.contourArea(hull)<.07*h*h,'Uncertain head contour.')
    face=cv.fillConvexPoly(np.zeros_like(mask),hull,1.)
    face=cv.GaussianBlur(cv.dilate(face,disk(h,.011)),(0,0),h*.0025)
    alpha=mask*smootherstep((yy-y+h*.03)/(.025*h))*(1-face)
    # Include the shadow and reflection, keeping the sides at the original time.
    alpha+=smootherstep((yy-h*.82)/(.1*h))*(1-alpha)
    alpha*=smootherstep((.46*w-abs(xx-w/2))/(.085*w))
    alpha=alpha.astype('float32')
    return cv.blendLinear(source,layer,1-alpha,alpha)


def reconstruct(seq,a,b,pair,between,stop,fit):
    result=seq.copy()
    step,join=fit['step'],fit['join']
    dt=list(seq)[1]-min(seq)
    final,entry=neckline(seq[b]),neckline(seq[join])
    require(final is not None and entry is not None,'Turn direction is unclear.')
    side=1 if final[1]>entry[1] else -1
    early=join-max(2,round(step/3))
    for n in seq:
        require(not stop.is_set(),'Stopped')
        if not early<=n<=b:continue
        if n<join:
            result[n]=arm_and_coat(seq[n],n,join,step,side,0)
            continue
        if n<join+1:
            # Transfer support through flight. Both poses are at the same
            # point of the leg cycle but the arms already lead into the exit.
            pose=seq[n+step]
            lower=between(seq[n],pose,float(.55+.45*(n-join)))
            h=pose.shape[0]
            alpha=smootherstep((np.arange(h)/h-.44)/.12).astype('float32')[:,None]
            alpha=np.broadcast_to(alpha,pose.shape[:2]).copy()
            pose=cv.blendLinear(pose,lower,1-alpha,alpha)
        elif n>b-step:pose=seq[n-step]
        elif n<=join+step+2:pose=seq[n+step]
        else:
            span=b-step+dt-(join+step+2)
            phase=(n-join-step-2)/span
            weight=float(.65*phase+.35*smootherstep(phase))
            pose=between(seq[n+step],seq[n-step],weight)
        amount=fit['compression']*smootherstep((n-join+1)/step)*smootherstep((join+step*8/3-n)/(step*5/3))
        # Restore the increasing projected stride length toward profile.
        late=smootherstep((n-b+2.3*step)/(1.7*step))
        amount+=.085*smootherstep((n-join-step)/step)*(1-late)-.13*late
        layer=register(seq[n],pose,amount)
        result[n]=arm_and_coat(layer,n,join,step,side,late) if late or n<join+2 else layer
    return result,dict(**pair,**fit,minimumRate=1.,endpointRate=1.)


def screen(path,realtime=False):
    """Decode a paired video on one presentation clock and compare short motion bursts.

    Runs faster than playback in persistent mode. Real-time mode paces the
    decoder to the MP4 timestamps for a separate local playback check.
    """
    import time
    cap=cv.VideoCapture(str(path))
    times=[]
    energy=[]
    previous=None
    try:
        require(cap.isOpened(),'Cannot decode the paired video.')
        fps=cap.get(cv.CAP_PROP_FPS)
        count=round(cap.get(cv.CAP_PROP_FRAME_COUNT))
        require(fps>0 and count>=2,'Missing playback timing.')
        start=time.monotonic()
        while True:
            ok,im=cap.read()
            if not ok:break
            pts=cap.get(cv.CAP_PROP_POS_MSEC)/1000
            if realtime:time.sleep(max(0.,start+pts-time.monotonic()))
            times.append(pts)
            # Suppress codec noise and integrate over the moving regions in
            # each half. Measure in seconds, independently of playback FPS.
            g=cv.cvtColor(cv.resize(im,(512,144),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            g=cv.GaussianBlur(g,(5,5),1)
            if previous is not None:
                delta=np.maximum(cv.absdiff(g,previous).astype(np.float32)-4,0)
                energy.append(np.mean(delta.reshape(144,2,256)**2,axis=(0,2))**.5)
            previous=g
    finally:
        cap.release()
    require(len(times)==count and np.max(np.abs(np.diff(times)-1/fps))<.002,
            'Playback has a missing sample or irregular timestamps.')
    width=min(count-1,max(2,round(fps*.25)))
    values=np.array(energy)
    windows=np.lib.stride_tricks.sliding_window_view(values,width,axis=0).mean(axis=-1)
    ratio=(windows[:,1]+1)/(windows[:,0]+1)
    i=int(ratio.argmin())
    return dict(fps=round(fps,5),samples=count,realTime=realtime,
                seconds=round(times[-1]+1/fps,4),windowMs=round(width*1000/fps),
                minimumActivity=round(float(ratio[i]),3),first=i+1,last=i+width+1,
                holds=[int(k)+2 for k in np.flatnonzero((values[:,0]>3)&(values[:,1]<.25))])


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description='Check a synchronized original / repair MP4.')
    parser.add_argument('video')
    parser.add_argument('--realtime',action='store_true')
    args=parser.parse_args()
    print(json.dumps(screen(args.video,args.realtime),indent=2))
