"""Re-space successive running contacts while keeping the cut duration fixed."""
import numpy as np


def contact_clock(landings, start, end, strength=1.0):
    """Use a smooth transition into and out of the surrounding step rhythm.

    Coordinates are continuous source frames. Adjacent intervals constrain
    the end slopes. The first and last in-range contact remain fixed.
    """
    times=np.array(sorted({x for x in landings if type(x) in (int,float) and np.isfinite(x)}),float)
    inside=np.flatnonzero((times>=start)&(times<=end))
    if len(inside)<4:return None
    lo,hi=inside[0],inside[-1]
    old=times[lo:hi+1]
    gaps=np.diff(old)
    typical=np.median(np.diff(times))
    if typical<=0 or min(gaps)<.65*typical or max(gaps)>1.45*typical:return None
    left=old[0]-times[lo-1] if lo else gaps[0]
    right=times[hi+1]-old[-1] if hi+1<len(times) else gaps[-1]
    if not .65*typical<=min(left,right)<=max(left,right)<=1.45*typical:return None
    # Penalize adjacent changes in cadence, while retaining some original
    # phrasing. Constrain the sum to avoid moving either boundary.
    count=len(gaps)
    A=2.02*np.eye(count)-np.eye(count,k=1)-np.eye(count,k=-1)
    rhs=.02*gaps
    rhs[0]+=left
    rhs[-1]+=right
    fitted=np.linalg.solve(A,rhs)
    ones=np.linalg.solve(A,np.ones(count))
    fitted+=ones*((gaps.sum()-fitted.sum())/ones.sum())
    fitted=gaps+np.clip(strength,0,1)*(fitted-gaps)
    new=old[0]+np.r_[0,np.cumsum(fitted)]
    new[-1]=old[-1]
    if np.max(np.abs(new-old))<.08 or np.any(abs(fitted/gaps-1)>.25):return None
    return old,new


def sample_times(labels,clock):
    old,new=clock
    slope=np.diff(old)/np.diff(new)
    speeds=np.r_[1,2/(1/slope[1:]+1/slope[:-1]),1]
    a=np.asarray(labels,dtype=float)
    k=np.clip(np.searchsorted(new,a)-1,0,len(new)-2)
    width=new[k+1]-new[k]
    u=np.clip((a-new[k])/width,0,1)
    t=old[k]+(old[k+1]-old[k])*u*u*(3-2*u)+width*u*(1-u)*((1-u)*speeds[k]-u*speeds[k+1])
    return np.where((a>new[0])&(a<new[-1]),t,a)


def respace(seq,clock,between,stop,progress=None):
    labels=list(seq)
    out=seq.copy()
    src=sample_times(labels,clock)
    for i,(n,t) in enumerate(zip(labels,src)):
        if stop.is_set():raise ValueError('Stopped')
        if abs(n-t)<1e-6:continue
        j=np.searchsorted(labels,t)
        a,b=labels[j-1],labels[j]
        f=float((t-a)/(b-a))
        if f<.025:out[n]=seq[a]
        elif f>.975:out[n]=seq[b]
        else:out[n]=between(seq[a],seq[b],f)
        if progress:progress(i,len(labels))
    return out

def smootherstep(x):
    u=np.clip(x,0.,1.)
    return u**3*(10+u*(-15+6*u))


def eased_clock(start,end,knots,rates,amount=1.,limit=.08):
    """Integrate a signed speed correction with zero area and flat joins.

    Rates are fractional changes at source frame coordinates. Use a dense
    quadrature grid so both shoulders have zero velocity and acceleration
    error, even if the incoming landmarks are far from the boundaries.
    """
    if end-start<3 or len(knots)<2 or len(knots)!=len(rates):return None
    if not np.all(np.isfinite(rates)) or not np.all(np.diff(knots)>0):return None
    grid=np.linspace(start,end,1+int(np.ceil(16*(end-start))))
    mid=(grid[1:]+grid[:-1])/2
    wish=np.interp(mid,knots,rates)
    # Low-pass only the rates, never blend two drawings together.
    radius=max(2,round(.145*len(mid)))
    kernel=np.hanning(radius*2+1)
    wish=np.convolve(np.pad(wish,radius,mode='edge'),kernel/kernel.sum(),'valid')
    shoulder=.26*(end-start)
    weight=smootherstep((mid-start)/shoulder)*smootherstep((end-mid)/shoulder)
    change=weight*(wish-np.average(wish,weights=weight))
    change*=min(1.,limit/max(1e-8,np.max(np.abs(change))))*np.clip(amount,0.,1.)
    old=grid+np.r_[0,np.cumsum(change*np.diff(grid))]
    old[-1]=end
    if np.max(abs(old-grid))<.045:return None
    return old,grid


def ease_contacts(contacts,start,end,amount=1.):
    """Convert irregular contact intervals to a bounded, feathered speed curve."""
    clock=contact_clock(contacts,start,end)
    if clock is None:return None
    old,new=clock
    return eased_clock(start,end,(new[1:]+new[:-1])/2,np.diff(old)/np.diff(new)-1,amount,.12)


def map_rates(clock,points):
    return np.diff(sample_times(points,clock))/np.diff(points)
