"""Local trajectory smoothing for frame-indexed sequences. No model or network dependencies."""
import cv2 as cv
import numpy as np


def require(ok,message):
    if not ok:raise ValueError(message)


def ease(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def distance(a,b):
    return float(cv.absdiff(a,b).mean())


CUT_THRESHOLD = 38


def peak_change(images):
    """Largest adjacent-frame difference at the motion review resolution."""
    thumbs = [cv.resize(im,(96,54)) for im in images]
    return max((distance(a,b) for a,b in zip(thumbs,thumbs[1:])),default=0)


def stride_clock(seq,box,a,b,landings,strength):
    """Monotone redistribution of action within each step, holding contacts fixed."""
    x,y,w,h=box
    labels=np.array(list(seq),float)
    images=[cv.resize(f[y:y+h,x:x+w],(192,224),interpolation=cv.INTER_AREA) for f in seq.values()]
    pace=[]
    for first,last in zip(images,images[1:]):
        delta=cv.absdiff(first,last).astype('float32')
        # Discount background noise while keeping both arm sweeps in the measure.
        bands=np.maximum(0,delta-4).mean(axis=(1,2))
        pace.append([bands[31:105].mean(),bands[105:].mean()])
    pace=np.array(pace)
    pace/=np.maximum(np.median(pace,axis=0),.5)
    pace=np.clip(1+strength*(pace-1),.33,2.3)
    anchors=sorted({a,b,*[n for n in landings if a<n<b]})
    clocks=[]
    for band in pace.T:
        progress=np.r_[0,np.cumsum(band)]
        values=np.interp(labels,anchors,np.interp(anchors,labels,progress))
        offsets=np.interp(values,progress,labels)-labels
        offsets=np.convolve(np.pad(offsets,1),[.18,.64,.18],'valid')
        offsets-=np.interp(labels,anchors,np.interp(anchors,labels,offsets))
        clocks.append(labels+np.clip(offsets,-.82,.82))
    return np.array(clocks).T


def rebuild(seq,labels,a,b,between,stop):
    """Replace a misplaced pose and its old in-betweens using the nearest stable anchors."""
    bad={i for i in labels if type(i) is int and a<i<b}
    require(len(bad)<=max(3,(b-a)//3),'Too few stable poses to bridge this sequence.')
    result=seq.copy()
    for i in sorted(bad):
        if i-1 in bad:continue
        j=i+1
        while j in bad:j+=1
        require(j-i<=3,'Cannot bridge more than three consecutive missing poses safely.')
        for n in seq:
            if i-1<n<j:
                require(not stop.is_set(),'Stopped')
                result[n]=between(seq[i-1],seq[j],(n-i+1)/(j-i+1))
    return result


def guides(seq,box,stop):
    x,y,w,h=box
    scale=min(1,480/h,800/w)
    width,height=max(24,round(w*scale)),max(24,round(h*scale))
    imgs=[cv.resize(cv.cvtColor(im[y:y+h,x:x+w],cv.COLOR_BGR2GRAY),(width,height),
                    interpolation=cv.INTER_AREA) for im in seq.values()]
    algo=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    algo.setFinestScale(0)
    fw=[];bw=[]
    for a,b in zip(imgs,imgs[1:]):
        require(not stop.is_set(),'Stopped')
        fw.append(algo.calc(a,b,None))
        bw.append(algo.calc(b,a,None))
    return imgs,fw,bw


def travel(flow,grid):
    return cv.remap(flow,grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)


def arc_field(i,grid,fw,bw,strength):
    # Follow features forward and backward. A symmetric correction leaves constant-speed
    # translation unchanged. Downweight inconsistent flow near crossing limbs.
    total=np.zeros_like(grid)
    left=right=grid
    conf=np.ones(grid.shape[:2],np.float32)
    for j,weight in enumerate((.235,.075,.026),1):
        if i<j or i+j>len(fw):break
        l=left+travel(bw[i-j],left)
        r=right+travel(fw[i+j-1],right)
        err=np.linalg.norm(l+travel(fw[i-j],l)-left,axis=2)+np.linalg.norm(r+travel(bw[i+j-1],r)-right,axis=2)
        conf*=1/(1+(err/6)**2)
        total+=weight*(l+r-2*grid)*conf[...,None]
        left,right=l,r
    return cv.GaussianBlur(total,(0,0),3.8)*strength


def weight_curve(imgs,fw,landings,labels):
    """Transfer a small amount of vertical weight onto each stance. Keep feet grounded."""
    height,width=imgs[0].shape
    if len(landings)<3:return np.zeros(len(labels))
    beat=np.median(np.diff(landings))
    if beat<3 or max(abs(np.diff(landings)-beat))>beat*.32:return np.zeros(len(labels))
    phase=np.interp(labels,landings,np.arange(len(landings)))
    yy,xx=np.indices((height,width))
    region=(abs(xx-width*.5)<width*.23)&(yy<height*.28)
    dy=[]
    for f,g in zip(fw,imgs):
        mask=region & (cv.morphologyEx(g,cv.MORPH_GRADIENT,np.ones((5,5),'uint8'))>32)
        dy.append(float(np.median(f[mask,1])) if mask.sum()>50 else 0)
    measured=np.r_[0,np.cumsum(dy)]
    size=max(2,round(beat/(labels[1]-labels[0])*.5))
    base=np.convolve(np.pad(measured,size,'edge'),np.ones(2*size+1)/(2*size+1),'valid')
    goal=.013*height*np.cos(2*np.pi*(phase-.16))
    return np.clip(goal-(measured-base),-.018*height,.018*height)


def exchange(seq,box,a,b,times,between,stop,bridge=False):
    """Give a rushed arm exchange time to finish. Compress only the redundant dwell."""
    require(len(times)==4 and all(type(t) is int and a<=t<=b for t in times),
            'Invalid exchange anchors.')
    lo,peak,hold,hi=times
    require(lo<peak<hold<hi and hi-lo<=12,'Invalid exchange spacing.')
    delay=min((peak-lo)*.34,(hold-peak)*.52,1.35)
    dest=[lo,lo+(peak-lo)*.28,peak+delay,hold,hi]
    src=[lo,lo+(peak-lo)*.26,peak,hold,hi]
    x,y,w,h=box
    H,W=next(iter(seq.values())).shape[:2]
    height=min(H,int(y+.68*h))
    # Match the camera and keep the legs on their original clock. Only the upper
    # body is re-exposed. Feather the overlap across the waist, not the hands.
    v,u=np.indices((height,W),dtype=np.float32)
    alpha=(ease((.66-(v-y)/h)/.14)*ease(((v-y)/h-.06)/.14)*
           ease((.6-abs((u-x)/w-.5))/.22))[...,None]
    labels=list(seq)
    dt=labels[1]-labels[0]
    result=seq.copy()
    if bridge and peak-lo>=2 and dt==.5 and hold-peak>=2:
        # Expand the fast approach into the hold, preserving the endpoint poses.
        # Stay on adjacent samples during the fast part to avoid a crossfade.
        span=hold-peak
        dest=[lo,peak-1,peak-.5,peak+.5,peak+span*.62,hold,hi]
        src=[lo,peak-1.3,peak-1,peak-.5,peak,hold-.3,hi]
    for t in labels:
        require(not stop.is_set(),'Stopped')
        if not lo<t<hi:continue
        tick=np.interp(t,dest,src)
        k=np.floor(tick/dt)*dt
        r=(tick-k)/dt
        if abs(tick-t)<.02:continue
        finish=k+dt
        if r<.035:sample=seq[k]
        elif r>.965:sample=seq[finish]
        else:sample=between(seq[k],seq[finish],float(r))
        frame=seq[t].copy()
        frame[:height]=np.uint8(np.round((1-alpha)*frame[:height]+alpha*sample[:height]))
        result[t]=frame
    return result


def candidate(seq,a,b,plan,between,stop,strength=1,pace=1,bounce=1):
    require(b-a>=2,'Sequence repair needs at least three frames.')
    h,w=next(iter(seq.values())).shape[:2]
    x,y,box_width,bh=plan['box']
    pad=max(16,int(.11*bh))
    left,top=max(0,x-pad),max(0,y-pad)
    width,height=min(w,x+box_width+pad)-left,min(h,y+bh+pad)-top
    box=left,top,width,height
    labels=list(seq)
    dt=labels[1]-labels[0]
    landings=sorted({n for n in plan.get('landings',[]) if type(n) is int and min(seq)<=n<=max(seq)})
    original=rebuild(seq,plan['rebuild'],a,b,between,stop)
    if plan.get('exchange'):
        original=exchange(original,plan['box'],a,b,plan['exchange'],between,stop,plan.get('bridge',False))
    require(not stop.is_set(),'Stopped')
    clocks=stride_clock(original,plan['box'],a,b,landings,min(1,strength)*pace)
    imgs,fw,bw=guides(original,box,stop)
    H,W=imgs[0].shape
    grid=np.stack(np.meshgrid(np.arange(W),np.arange(H)),axis=-1).astype('float32')
    curve=weight_curve(imgs,fw,landings,labels) if plan.get('compression') else np.zeros(len(labels))
    u=(grid[:,:,0]*width/W+left-x)/box_width
    v=(grid[:,:,1]*height/H+top-y)/bh
    weight=ease((v-.38)/.23)
    # Bring the recovery forward between contacts. Zero offset and velocity
    # at each landing keep the alternation and the step lengths intact.
    release=np.zeros(len(labels))
    if plan.get('release') and len(landings)>=3:
        phase=np.interp(labels,landings,np.arange(len(landings)))
        release=.74*np.sin(np.pi*phase)**2
    mask=ease(np.minimum.reduce((grid[:,:,0],W-1-grid[:,:,0],grid[:,:,1],H-1-grid[:,:,1]))/(.065*H))
    torso=ease((.88-v)/.46)*ease((.53-abs(u-.5))/.27)
    full_grid=np.stack(np.meshgrid(np.arange(left,left+width),np.arange(top,top+height)),axis=-1).astype('float32')
    revised=seq.copy()
    for i,n in enumerate(labels):
        if n<=a or n>=b:continue
        require(not stop.is_set(),'Stopped')
        # Inverse-map a point toward adjacent poses on a continuous local clock.
        shift=((clocks[i,0]-n)*(1-weight)+(clocks[i,1]-n)*weight)/dt
        shift=np.clip(shift,-.75,.75)*(1-.62*weight)
        shift+=weight*release[i]
        field=arc_field(i,grid,fw,bw,strength)
        field+=fw[i]*np.maximum(shift,0)[...,None]+bw[i-1]*np.maximum(-shift,0)[...,None]
        field[:,:,1]+=curve[i]*torso*min(1,strength)*bounce
        field=cv.GaussianBlur(field,(0,0),max(3.,H*.022))
        field*=np.minimum(1,H*.036/(np.linalg.norm(field,axis=2)+1e-4))[...,None]
        field*=mask[...,None]*ease(min(n-a,b-n)/1.65)
        if plan.get('easeTiming'):
            u=min(1.,min(n-a,b-n)/(.26*(b-a)))
            field*=u**3*(10+u*(-15+6*u))
        # Scale and square a low-gradient field. A discontinuous inverse map can
        # otherwise tear a boot away from its cuff at an occlusion.
        field=-field/8
        for _ in range(3):
            field=field+travel(field,grid+field)
        inverse=full_grid+cv.resize(field,(width,height))*np.array([width/W,height/H],np.float32)
        revised[n]=original[n].copy()
        revised[n][top:top+height,left:left+width]=cv.remap(original[n],inverse,None,cv.INTER_CUBIC,
                                                            borderMode=cv.BORDER_REFLECT)
    if plan.get('refresh') and dt==.5 and between:
        # Regenerate the upper-body half frames from the adjusted keys. The
        # independently drawn foot contacts keep their existing exposure.
        rows=(np.arange(h)-y)/bh
        alpha=np.float32(ease((.57-rows)/.097)*ease((rows+.05)/.08))[:,None,None]
        mask_x=ease(np.minimum(np.arange(w)-left,left+width-1-np.arange(w))/pad)
        alpha=alpha*np.float32(mask_x)[None,:,None]
        for k in range(a,b):
            require(not stop.is_set(),'Stopped')
            sample=between(revised[k],revised[k+1],.5)
            existing=revised[k+.5]
            # Large disagreements often correspond to a missing glove or a
            # doubled elbow. Preserve the drawn exposure at those occlusions.
            delta=cv.cvtColor(cv.absdiff(existing,sample),cv.COLOR_BGR2GRAY)
            radius=max(2,round(.016*bh))
            discrepancy=cv.blur(delta,(radius,radius))
            if np.any((discrepancy>85)&(alpha[:,:,0]>.8)):continue
            revised[k+.5]=np.uint8(.5+alpha*sample+(1-alpha)*existing)
    return revised
