"""Detect compositing spill against the same source exposure, without retiming."""
import cv2 as cv
import numpy as np
from turn import disk, smootherstep, neckline
from trajectory import require


def silhouette(gray):
    h,w=gray.shape
    if min(h,w)<120:return None
    edge=cv.Canny(cv.GaussianBlur(gray,(5,5),1.1),41,97)
    rough=cv.dilate(edge,disk(h,.008))|cv.inRange(gray,0,83)
    contours=cv.findContours(rough,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return None
    largest=max(contours,key=cv.contourArea)
    if sum(cv.contourArea(c)>.018*w*h for c in contours)>1:return None
    full=cv.drawContours(np.zeros_like(gray),[largest],-1,255,-1)
    size=disk(h,.02).shape
    full=cv.morphologyEx(full,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,size))
    full=cv.erode(full,disk(h,.006))
    x,y,bw,bh=cv.boundingRect(full)
    if not (.025<full.mean()/255<.36 and bh>.48*h and x>0 and x+bw<w and y<h*.32):return None
    return full


def evidence(src,f,guided=False):
    if np.array_equal(src,f):return None
    h,w=src.shape[:2]
    g=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
    a=silhouette(g)
    if a is None:return None
    b=silhouette(cv.cvtColor(f,cv.COLOR_BGR2GRAY))
    if b is None or cv.countNonZero(a&b)<.25*cv.countNonZero(a|b):return None
    # Sample only background visible in both exposures. A shifted limb or a
    # global lighting change alone is insufficient evidence of a halo.
    y=np.arange(h)[:,None]/h
    band=(y>.16)&(y<.58)
    near=band&(cv.dilate(b,disk(h,.115))>0)&(cv.dilate(b,disk(h,.016))==0)&(cv.dilate(a,disk(h,.025))==0)
    far=band&(cv.dilate(a|b,disk(h,.21))==0)
    if near.sum()<.006*h*w or far.sum()<.04*h*w:return None
    residual=cv.absdiff(src,f)
    # High contrast at the fringe can be fine clothing or hair.
    near &= cv.cvtColor(residual,cv.COLOR_BGR2GRAY)<=32
    if near.sum()<.006*h*w:return None
    exterior=residual[near].mean(1)
    before=float(exterior.mean())
    # A reviewer can narrow the search to a trailing echo. Always require
    # a visible, localized excess over the surrounding background.
    ambient=float(residual[far].mean())
    if before<.6 or before<(2.7 if guided else 7)*ambient:return None
    fraction=float((exterior>6).mean())
    if fraction<.01 or ambient>(.8 if guided else .55):return None
    if np.mean(cv.Canny(g,20,44)[near]>0)>.03 or np.median(g[near])<105:return None
    return a,b,near,before,fraction


def illumination(src,occ):
    """Estimate a long background lighting boundary from unobscured samples."""
    h,w=occ.shape
    g=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
    edges=cv.Canny(cv.GaussianBlur(g,(5,5),1),12,28)
    edges[occ>0]=0
    edges[round(.59*h):]=0
    lines=cv.HoughLinesP(edges,1,np.pi/360,max(15,round(.055*h)),
                         minLineLength=.09*h,maxLineGap=.035*h)
    if lines is None or not lines.size:return 0
    x,y,u,v=max(lines.reshape(-1,4),key=lambda r:abs(r[2]-r[0]))
    if abs(u-x)<w*.1:return 0
    ys,xs=np.where(edges>0)
    co=[(v-y)/(u-x),y-x*(v-y)/(u-x)]
    for tol in (.017,.008,.006):
        use=np.abs(np.polyval(co,xs)-ys)<max(2,h*tol)
        if use.sum()<.04*w or np.ptp(xs[use])<.09*w:return 0
        co=np.polyfit(xs[use],ys[use],1)
    top=np.polyval(co,np.arange(w))
    gap=max(2,round(h*.006))
    xx=np.where((top>gap)&(top<h*.54))[0]
    yy=top[xx].round().astype(int)
    good=(occ[yy-gap,xx]|occ[yy+gap,xx])==0
    if good.sum()<.05*w:return 0
    xx,yy=xx[good],yy[good]
    delta=np.median(src[yy+gap,xx].astype('float32')-src[yy-gap,xx],axis=0)
    row=np.arange(h,dtype='float32')[:,None]
    step=smootherstep(.5+(row-top.astype('float32'))/(1.5*gap))
    return (step*smootherstep((.595-row/h)/.20))[:,:,None]*delta


def background(src,a):
    # Extend the gradients of a smooth wall behind the original silhouette.
    h,w=a.shape
    occ=cv.dilate(cv.morphologyEx(a,cv.MORPH_CLOSE,disk(h,.04)),disk(h,.032))
    shade=illumination(src,occ)
    flat=(src-shade).astype('float32')
    samples=flat[:,::6]
    valid=occ[:,::6]==0
    if valid.sum(1).min()<2:return None
    ramp=np.nanmedian(np.where(valid[:,:,None],samples,np.nan),axis=1)[:,None,:]
    ramp=cv.GaussianBlur(ramp,(1,25),5)
    ok=(occ==0).astype('float32')
    levels=[((flat-ramp)*ok[:,:,None],ok)]
    while min(ok.shape)>5:
        arr,ok=levels[-1]
        ok=cv.pyrDown(ok)
        levels.append((cv.pyrDown(arr),ok))
    pred=None
    for arr,weight in reversed(levels):
        mix=weight[:,:,None]
        target=arr/np.maximum(mix,1e-6)
        pred=target if pred is None else cv.resize(pred,weight.shape[::-1])
        for _ in range(7):
            pred=target*mix+cv.blur(pred,(5,5))*(1-mix)
    bg=np.clip(np.rint(pred+shade+ramp),0,255).astype('uint8')
    bg[occ==0]=src[occ==0]
    return bg


def restore(src,f,a,b):
    h,w=a.shape
    bg=background(src,a)
    if bg is None:return None
    gray=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    strong=cv.Canny(cv.GaussianBlur(gray,(3,3),.7),28,64)
    pale=(gray>218)&(cv.subtract(gray,cv.cvtColor(bg,cv.COLOR_BGR2GRAY))>30)
    body=cv.dilate(strong,disk(h,.007))|b
    body[pale]=255
    body=cv.morphologyEx(body,cv.MORPH_CLOSE,disk(h,.009))
    cs=cv.findContours(body,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    body=cv.drawContours(np.zeros_like(b),[max(cs,key=cv.contourArea)],-1,255,-1)
    body=cv.morphologyEx(body,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,disk(h,.014).shape))
    core=cv.erode(b,disk(h,.006))
    body=cv.erode(body,disk(h,.008))|core
    y=np.arange(h,dtype='float32')[:,None]/h
    fade=smootherstep((.66-y)/.056)*smootherstep((y-.105)/.04)
    alpha=(1-cv.GaussianBlur(body,(5,5),.75).astype('float32')/255)*fade
    # Feather across low-contrast, pale tips which can escape the main contour.
    soft=cv.GaussianBlur(((pale&(b==0))*255).astype('uint8'),(0,0),max(1,h*.018))
    alpha*=1-np.minimum(1,soft.astype('float32')/85)
    # Never modify the foreground, footfalls, reflections or distant scenery.
    alpha[(gray<84)|(core>0)|(cv.dilate(a|b,disk(h,.21))==0)]=0
    return cv.blendLinear(f,bg,1-alpha,alpha)


def trailing_shadow(src,f):
    """Check dark trails separately when camera movement brightens the distant wall."""
    h,w=f.shape[:2]
    if h<180:return
    anchor=neckline(f)
    if anchor is None:return
    gray=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    g=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
    loss=cv.subtract(g,gray)
    if np.count_nonzero(loss>6)<.001*h*h:return
    a,b=silhouette(g),silhouette(gray)
    if a is None or b is None or cv.countNonZero(a&b)<.25*cv.countNonZero(a|b):return
    y,x=anchor
    yy,xx=np.ogrid[:h,:w]
    band=(abs(xx-x)>.24*h)&(yy>y-.045*h)&(yy<.52*h)
    pale=(f.min(axis=2)>224)&(b>0)&band
    if pale.sum()<.004*h*h:return
    near=(band&(cv.dilate(pale.astype('uint8'),disk(h,.14))>0)&
          (cv.dilate(b,disk(h,.016))==0)&(cv.dilate(a,disk(h,.025))==0))
    far=band&(cv.dilate(a|b,disk(h,.21))==0)
    if near.sum()<.006*h*h or far.sum()<.05*h*h:return
    if np.mean(loss[far]>6)>.005 or np.mean(cv.Canny(g,20,44)[near]>0)>.01:return
    # Look for a solid patch of lost light, not isolated compression noise.
    signal=near&(loss>6)&(loss<=28)&(gray>110)
    solid=cv.morphologyEx(signal.astype('uint8'),cv.MORPH_OPEN,disk(h,.006))
    if solid.sum()<.0005*h*h:return
    plate=restore(src,f,a,b)
    if plate is None:return
    dist=cv.distanceTransform(1-solid,cv.DIST_L2,3)
    mask=smootherstep((.148-dist/h)/.084)
    mask*=smootherstep((abs(xx-x)/h-.225)/.035)*smootherstep((.54-yy/h)/.028)
    mask[gray<96]=0
    mask=mask.astype('float32')
    out=cv.blendLinear(f,plate,1-mask,mask)
    out[mask==0]=f[mask==0]
    before=float(cv.absdiff(src,f)[signal].mean())
    after=float(cv.absdiff(src,out)[signal].mean())
    if after>.35*before:return
    return out,dict(before=round(before,3),after=round(after,3),trailingShadow=True)


def clean(originals,seq,stop,guided=()):
    """Stream matching source frames. Confirm weak tails only next to strong evidence."""
    out=seq.copy()
    candidates={}
    shadows={}
    strong=set()
    for n,src in originals:
        require(not stop.is_set(),'Stopped')
        info=evidence(src,seq[n],n in guided)
        if info is None:
            if not np.array_equal(src,seq[n]):
                shadow=trailing_shadow(src,seq[n])
                if shadow:shadows[n]=shadow
            continue
        a,b,near,before,fraction=info
        repaired=restore(src,seq[n],a,b)
        if repaired is None:continue
        after=float(cv.absdiff(src,repaired)[near].mean())
        if after>.35*before:continue
        candidates[n]=(repaired,dict(frame=n,before=round(before,3),after=round(after,3)))
        if before>=1.5 and fraction>=(.06 if n in guided else .08):strong.add(n)
    rows=[]
    for n,(frame,row) in candidates.items():
        if not any(n+offset in strong and n+int(offset/2) in candidates for offset in range(-2,3)):continue
        out[n]=frame
        rows.append(row)
    # Require independent evidence on adjacent exposures before using this
    # more local test. Never extend a repair into a clean neighbor.
    for n,(frame,row) in shadows.items():
        if n-1 in shadows or n+1 in shadows:
            out[n]=frame
            rows.append(dict(row,frame=n))
    return out,sorted(rows,key=lambda r:r['frame'])
