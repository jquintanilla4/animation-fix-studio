"""Re-time a cycle from source poses. Inspect all generated candidates before use."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from studio import frames, load, require, write_image


def silhouette(frame, threshold):
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    mask=gray<abs(threshold) if threshold>0 else gray>abs(threshold)
    count,labels,stats,_=cv.connectedComponentsWithStats(mask.astype('uint8'))
    require(count>1,'No subject at this threshold.')
    component=(labels==(stats[1:,cv.CC_STAT_AREA].argmax()+1)).astype('uint8')
    require(0.005<component.mean()<.85,'Unreliable matte. Adjust threshold or box.')
    return component


def mix(a,b,alpha):
    opacity=np.clip(alpha[...,None],0,1)
    return np.uint8(a*(1-opacity)+b*opacity+.5)


def transfer(target, donor, threshold, reflection=0):
    """Match at the upper seam. Assumes a simple background across the selected area."""
    dst,src=silhouette(target,threshold),silhouette(donor,threshold)
    h,w=dst.shape

    def center(mask):
        xs=np.where(mask[min(h-1,10)])[0]
        require(len(xs)>0,'The top of the box must intersect the subject.')
        return (int(xs.min())+int(xs.max()))/2

    dx=round(center(dst)-center(src))
    src=cv.warpAffine(src,np.float32([[1,0,dx],[0,1,0]]),(w,h),flags=cv.INTER_NEAREST)
    donor=cv.warpAffine(donor,np.float32([[1,0,dx],[0,1,0]]),(w,h))
    require(not src[:,[0,-1]].any(),'Donor touches box edge. Widen the box.')
    remove=cv.dilate(dst,np.ones((9,9),'uint8'))
    plate=target.copy()
    for y in range(h):
        xs=np.where(remove[y])[0]
        if not len(xs):
            continue
        left,right=xs[0]-1,xs[-1]+1
        require(left>=0 and right<w,'Leave background on both sides of the target.')
        plate[y,left:right+1]=np.linspace(target[y,left],target[y,right],right-left+1)
    alpha=cv.GaussianBlur(src.astype('float32'),(5,5),.85)
    body=mix(plate,donor,alpha)
    result=mix(target,body,np.arange(h)[:,None]/7)
    if reflection:
        require(0<2*reflection<h,'Invalid reflection height.')
        floor=result[-reflection:]
        backdrop=np.linspace(target[-reflection:,0],target[-reflection:,-1],w,axis=1)
        floor[:]=np.where(src[-reflection:,:,None],floor,backdrop)
        mirror=cv.GaussianBlur(src[-2*reflection:-reflection][::-1].astype('float32'),(17,17),4)
        mirror*=(1-src[-reflection:])*np.linspace(.32,.11,reflection)[:,None]
        floor[:]=mix(floor,np.full_like(floor,46),mirror)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('start',type=int)
    parser.add_argument('poses',nargs='+',type=int,help='Signed source frame numbers. Negative mirrors horizontally.')
    parser.add_argument('--box',nargs=4,type=int)
    parser.add_argument('--matte',type=int,help='Luminance threshold. Positive for dark subject, negative for light.')
    parser.add_argument('--reflection',type=int,default=0,help='Height of bottom reflection in box')
    a=parser.parse_args()
    m=load(a.project)
    x,y,w,h=a.box or [0,0,m['width'],m['height']]
    require(0<=x<x+w<=m['width'] and 0<=y<y+h<=m['height'],'Invalid box.')
    box=np.s_[y:y+h,x:x+w]
    end=a.start+len(a.poses)-1
    wanted=set(map(abs,a.poses))
    require(min(wanted)>0 and a.start>=1 and max(end,max(wanted))<=m['count'],'Check frame numbers.')
    donors={n:f for n,f in frames(a.project,m,False,min(wanted),max(wanted)) if n in wanted}
    a.output.mkdir(parents=True,exist_ok=False)
    for n,f in frames(a.project,m,True,a.start,end):
        pose=a.poses[n-a.start]
        donor=donors[abs(pose)]
        if pose<0:
            donor=cv.flip(donor,1)
        f[box]=transfer(f[box], donor[box],a.matte,a.reflection) if a.matte else donor[box]
        write_image(a.output/f'{n}.png',f)


if __name__=='__main__':
    main()
