"""Recover brief contrast losses on a moving pale flap, without resampling poses."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np

import turn
from trajectory import require


@dataclass
class Panel:
    top: int
    xs: np.ndarray
    columns: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    level: float
    contrast: float
    color: np.ndarray
    tip: tuple


def panel(f,anchor,side):
    """Follow a pale band between two distinct strokes outside the torso."""
    h,w=f.shape[:2]
    y,x=anchor
    xs=x+side*np.arange(round(.59*h),round(.23*h),-1)
    top=y+round(.025*h)
    if min(xs)<0 or max(xs)>=w or top>.42*h:return
    strip=f[top:round(.54*h),xs]
    z=cv.GaussianBlur(cv.cvtColor(strip,cv.COLOR_BGR2GRAY).astype('float32'),(3,3),.65)
    d=max(2,round(.0055*h))
    delta=z[2*d:]-z[:-2*d]
    yy=np.arange(len(delta))[:,None]
    col=np.arange(len(xs))
    # Find the first transition into light material, then the first return
    # to shadow. Ignore columns interrupted by a glove or a dark sleeve.
    rise=(z[:-2*d]>103)&(z[:-2*d]<206)&(delta>17)&(z[2*d:]>165)
    search=np.where(rise&(yy<=rise.argmax(axis=0)+.016*h),delta,-1)
    upper=search.argmax(axis=0)
    fall=(yy>upper+.009*h)&(yy<upper+.106*h)&(delta<-11)
    lower=np.where(fall&(yy<=fall.argmax(axis=0)+2*d),delta,1).argmin(axis=0)
    inside=(yy>upper+d)&(yy<lower-d)
    peak=np.where(inside,z[d:-d],0).max(axis=0)
    below=z[lower+2*d,col]
    valid=col[(search.max(axis=0)>0)&(lower>upper+.015*h)&(below>116)&(below<208)]
    if len(valid)<.052*h:return
    gaps=(np.diff(valid)>max(2,round(.007*h)))|(abs(np.diff(upper[valid]))>.019*h)
    parts=[v for v in np.split(valid,np.where(gaps)[0]+1)
           if len(v)>.052*h and np.sum(peak[v]>234)>.012*h]
    if not parts:return
    q=max(parts,key=len)
    tip=q[:round(.051*h)]
    fill=strip[d:-d,q][inside[:,q]&(z[d:-d,q]>234)]
    if not len(fill):return
    color=np.median(fill,axis=0)
    if np.ptp(color)>16:return
    return Panel(top,xs,q,upper+d,lower+d,float(np.median(peak[tip])),
                 float(np.median(delta[upper[tip],tip])),color,
                 (int(xs[q[0]]),int(top+d+np.median(upper[tip]))))


def recover(f,band,color):
    """Use this drawing's boundaries and only borrow the clean fill color."""
    h=f.shape[0]
    xs,q=band.xs,band.columns
    strip=f[band.top:round(.54*h),xs]
    z=cv.GaussianBlur(cv.cvtColor(strip,cv.COLOR_BGR2GRAY).astype('float32'),(3,3),.65)
    yy=np.arange(len(z))[:,None]
    xp=np.arange(len(xs))
    dy=cv.Sobel(z,cv.CV_32F,0,1)
    gap=round(h*.008)
    upper=np.where(abs(yy-band.upper)<=gap,dy,-1).argmax(axis=0)
    lower=np.where(abs(yy-band.lower)<=gap,dy,1).argmin(axis=0)
    keep=q[lower[q]-upper[q]>.009*h]
    if len(keep)<.045*h:return
    def curve(values):
        return cv.GaussianBlur(values[None,:],(5,1),.85)[0]
    up=curve(np.interp(xp,keep,upper[keep]))
    lo=curve(np.interp(xp,keep,lower[keep]))
    # Continue around the corner using horizontal gradients where the two
    # vertical crossings get too close to separate.
    end=keep[0]
    rows=np.arange(max(0,int(up[end])-2),min(len(z),int(lo[end])+1))
    if not len(rows):return
    dx=cv.Sobel(z,cv.CV_32F,1,0)
    start=max(0,end-round(.02*h))
    peaks=start+dx[rows,start:end+3].argmax(axis=1)
    valid=(dx[rows,peaks]>21)&(peaks<end)
    bound=end
    if valid.sum()>3 and np.max(np.diff(peaks[valid]))<=1:
        points,ids=np.unique(peaks[valid],return_index=True)
        up[:end]=np.interp(xp[:end],np.r_[points,end],np.r_[rows[valid][ids],up[end]])
        bound=points[0]
    up=curve(up)
    fade=turn.smootherstep((xp-bound+2)/4)*turn.smootherstep((keep[-1]-xp)/(.027*h))
    white=float(color.mean())
    area=(yy-up>.008*h)&(lo-yy>.006*h)
    peak=np.where(area,z,0).max(axis=0)
    shade=cv.GaussianBlur(np.clip(white-peak[None,:],0,60),(11,1),2.4)[0]
    mask=turn.smootherstep((yy-up+1.5)/3.3)*turn.smootherstep((lo-yy+1.6)/3.7)*fade
    mask*=turn.smootherstep((white-z-1)/7)
    ink=turn.smootherstep((shade-7)/34)*np.exp(-.5*((yy-up+2.3)/1.36)**2)*fade
    proposed=strip+(color-strip)*mask[:,:,None]*.94-ink[:,:,None]*23
    dark=cv.dilate((strip.min(axis=2)<96).astype('uint8'),turn.disk(h,.025))
    protected=(dark>0)|(np.ptp(strip,axis=2)>35)
    proposed[protected]=strip[protected]
    patch=np.uint8(np.clip(proposed+.5,0,255))
    changed=np.any(patch!=strip,axis=2)
    if not .00008*h*h<changed.sum()<.015*h*h:return
    out=f.copy()
    out[band.top:band.top+len(z),xs]=patch
    v,u=np.where(changed)
    box=[int(xs[u].min()),int(v.min()+band.top),int(np.ptp(xs[u])+1),int(np.ptp(v)+1)]
    return out,box,int(changed.sum())


def repair(seq,a,b,stop):
    """Accept a short span atomically, with clean references on both sides."""
    out=seq.copy()
    changes=[]
    h=seq[a].shape[0]
    if h<180 or b-a<3:return out,changes
    anchors={}
    for n in range(a,b+1):
        require(not stop.is_set(),'Stopped')
        anchors[n]=turn.neckline(seq[n])
    for side in (-1,1):
        tracks={}
        for n,anchor in anchors.items():
            require(not stop.is_set(),'Stopped')
            if anchor is not None:tracks[n]=panel(seq[n],anchor,side)
        faded=[n for n,t in tracks.items() if t and t.level<235]
        for run in np.split(faded,np.where(np.diff(faded)>1)[0]+1):
            if not 2<=len(run)<=6:continue
            left,right=int(run[0])-1,int(run[-1])+1
            pre,post=tracks.get(left),tracks.get(right)
            if not pre or not post or min(pre.level,post.level)<237:continue
            if np.max(abs(pre.color-post.color))>9:continue
            contrast=min(pre.contrast,post.contrast)
            if contrast<65 or min(tracks[n].contrast for n in run)>.85*contrast:continue
            # No cuts, lost anchors, region switches or sudden lighting changes.
            window=range(left,right+1)
            if any(np.max(np.linalg.norm(np.diff(track,axis=0),axis=1))>limit*h for track,limit in
                   (([anchors[n] for n in window],.055),([tracks[n].tip for n in window],.075))):continue
            thumbs=[cv.resize(seq[n],(96,54)) for n in window]
            if any(cv.absdiff(l,r).mean()>32 for l,r in zip(thumbs,thumbs[1:])):continue
            trial={}
            rows=[]
            for n in range(left+1,right):
                require(not stop.is_set(),'Stopped')
                t=tracks[n]
                color=pre.color+(post.color-pre.color)*((n-left)/(right-left))
                change=recover(out[n],t,color)
                if change is None:break
                f,box,pixels=change
                after=panel(f,anchors[n],side)
                if (after is None or after.level<236 or after.level<t.level+3 or
                        after.contrast<t.contrast or after.contrast>1.4*max(pre.contrast,post.contrast)
                        or np.linalg.norm(np.subtract(after.tip,t.tip))>.015*h):break
                trial[n]=f
                rows.append(dict(frame=n,box=box,pixels=pixels,before=round(t.contrast,1),
                                 after=round(after.contrast,1)))
            if len(rows)==len(run):
                out.update(trial)
                changes.append(dict(start=left+1,end=right-1,anchors=[left,right],patches=rows))
    return out,changes


def uncovered(frames,spans):
    """Keep the isolated-edge interpolator off the recovered panels."""
    fixed={row['frame'] for span in spans for row in span['patches']}
    return [n for n in frames if n not in fixed]
