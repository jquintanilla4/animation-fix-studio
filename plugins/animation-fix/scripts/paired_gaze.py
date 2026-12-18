"""Coordinated iris movement with separate apertures and a shared displacement."""
import re

import cv2 as cv
import numpy as np

import blink
from iris import bounds, require, track


def check_single_request(focus):
    require(not re.search(r'\b(?:move|shift|rotate|turn|redirect|aim|round) (?:the )?both (?:eyes|irises|pupils)\b|'
                          r'\bboth (?:eyes|irises|pupils) (?:together|round(?:er|ed)?)\b',
                          focus,re.I), 'A two-eye request needs a shared gaze plan.')


def validate_goal(plan, focus):
    # Explicit protection takes precedence even if the visual planner selects both.
    eye = r'(?:eye|iris|pupil|screen[ -](?:left|right)|frame[ -](?:left|right))'
    lock = r'(?:fixed|unchanged|untouched|stationary|locked|in place|as is|must stay still)'
    require(not re.search(rf'\b{eye}\b[^.,;]{{0,24}}\b{lock}\b|'
                          rf"\b(?:don['’]t|do not|never) (?:move|change|touch|adjust)\b.{{0,40}}\b{eye}\b|"
                          rf'\b(?:keep|hold)\b.{{0,32}}\b{eye}\b.{{0,18}}\bstill\b|'
                          rf'\bonly (?:move|change|adjust|shift) (?:the )?(?:screen[ -]|frame[ -])?(?:left|right)\b',
                          focus,re.I), 'A fixed eye cannot be part of a two-eye move.')
    require(plan.get('aim') in ('left','right','up','down','shape') and plan.get('goal','').strip(),
            'Need a clear shared gaze target or a shape-only correction.')
    require(plan['aim']!='shape' or plan.get('roundIrises'), 'No paired correction specified.')


def measurements(key, box, plan):
    """Yield the two detailed keys and their measured iris aspect ratios."""
    x,y,w,h = box
    require(len(key)==35 and all(type(v) is int for v in key),'Invalid two-eye key.')
    n,dx,dy = key[:3]
    along = dict(left=-dx,right=dx,up=-dy,down=dy,shape=0)[plan['aim']]
    require((not dx and not dy) or along>0, f'Eye shift conflicts with the intended target at F{n}.')
    eyes = [key[3:19],key[19:]]
    require(eyes[0][1]<eyes[1][0],f'Overlapping eye openings at F{n}.')
    for i,eye in enumerate(eyes):
        a,b,*ys = eye[:12]
        tx,ty,diameter,height = eye[12:]
        rx,ry,other,_ = eyes[1-i][12:]
        require(0<=a<tx<b<w and 0<=ty<h and min(ys)>=0 and max(ys)<h
                and 4<=diameter<=b-a and 4<=height<=b-a and .75<=height/diameter<=1.33,
                f'Unreliable iris axes or lids at F{n}.')
        row = [n,x+a,x+b,*[y+j for j in ys],dx,dy,x+tx,y+ty,round(diameter/2),
               x+rx,y+ry,round(other/2),0]
        yield row, height/diameter


def landmarks(spans, box, plan):
    """Convert one synchronized measurement into two ordinary detailed iris tracks."""
    left, right, scales = [], [], {}
    for span in spans:
        require(span, 'Empty paired eye span.')
        sides = [[],[]]
        ratios = [[],[]]
        for index,key in enumerate(span):
            rows = list(measurements(key, box, plan))
            n = key[0]
            require(index==0 or n==span[index-1][0]+1,
                    'Paired gaze needs consecutive visible keys. Split the track at closure.')
            for i,(row,ratio) in enumerate(rows):
                sides[i].append(row)
                if not blink.partial(np.array(row[1:],float)):
                    ratios[i].append(ratio)
        # One scale per visible stretch avoids shape changes with lid motion.
        # Never infer the diameter of an iris from the height of a blink slit.
        stretch = []
        for values in ratios:
            ratio = float(np.median(values)) if values and plan['roundIrises'] else 1.
            stretch.append(float(np.clip(ratio,.90,1.12)) if abs(ratio-1)>.035 else 1.)
        if plan['aim']=='shape':
            require(stretch!=[1.,1.], 'No reliable open iris supports a shape change.')
        else:
            require(any(k[1] or k[2] for k in span), 'Missing shared gaze displacement.')
        left.append(sides[0])
        right.append(sides[1])
        scales[str(span[0][0])] = stretch
    return dict(spans=left,rightSpans=right,scales=scales,method='Coordinated gaze')


def prepare(seq,start,end,plan,stop):
    left = track(seq,start,end,plan['spans'],stop)
    right = track(seq,start,end,plan['rightSpans'],stop)
    require(left.keys()==right.keys(),'Incomplete paired eye track.')
    scales = {}
    for keys in plan['spans']:
        for n in range(keys[0][0],keys[-1][0]+1):
            a,b = left[n],right[n]
            require(a[1]<b[0] and np.allclose(a[12:14],b[12:14]),
                    f'Inconsistent paired eye track at F{n}.')
            a[17:20],b[17:20] = b[14:17].copy(),a[14:17].copy()
            scales[n] = plan['scales'][str(keys[0][0])]
    donors = [blink.profiles(seq,p,plan[key]) for p,key in
              [(left,'spans'),(right,'rightSpans')]]
    return left,right,scales,donors


def ease(t):
    t = np.clip(t,0,1)
    return t*t*(3-2*t)


def transform(frame,pose,scale,dx,dy,box):
    """Translate the iris, pupil and glints together, tapering into the original lids."""
    x,y,w,h = box
    patch = frame[y:y+h,x:x+w]
    yy,xx = np.mgrid[y:y+h,x:x+w]
    tx,ty,r = pose[14:17]
    upper,lower = blink.lids(pose,xx)
    t,b = yy-upper,lower-yy
    u = np.clip(tx+(xx-tx-dx)/scale,pose[0]+1,pose[1]-1)
    top,bottom = blink.lids(pose,u)
    edge = max(2,.45*r)
    v = yy-dy+(top-upper+dy)*ease(1-t/edge)+(bottom-lower+dy)*ease(1-b/edge)
    # Prevent the translated iris from dragging a lash into exposed sclera.
    v = np.clip(v,top,bottom)
    texture = cv.remap(patch.astype('f'),(u-x).astype('f'),(v-y).astype('f'),
                       cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    dist = np.minimum.reduce([t,b,xx-pose[0],pose[1]-xx])
    band = max(1.5,.24*r)
    mask = ease(dist/1.35)*ease((r+1.6*band-np.minimum(abs(xx-tx),abs(u-tx)))/band)
    return np.rint(patch+(texture-patch)*mask[...,None]).clip(0,255).astype('uint8')


def render(frame, poses, scales, strength, donors):
    """Read both eyes from the same original exposure and commit them as one patch."""
    result = frame.copy()
    metrics = {}
    boxes = []
    for side,pose,scale,donor in zip(('screen-left','screen-right'),poses,scales,donors):
        dx,dy = pose[12:14]*strength
        tx,ty,r = pose[14:17]
        width = pose[1]-pose[0]
        top,bottom = blink.lids(pose,tx+dx)
        require(abs(dx)<=.15*width and abs(dy)<=.10*width and
                pose[0]+.5*r<=tx+dx<=pose[1]-.5*r and top-r<ty+dy<bottom+r,
                'Unsafe paired gaze displacement.')
        box = bounds(frame,pose)
        boxes.append(box)
        x,y,w,h = box
        stats = dict(box=box,center=[round(float(tx+dx),2),round(float(ty+dy),2)],
                     scaleX=round(scale,4),dx=round(float(dx),2),dy=round(float(dy),2))
        metrics[side] = stats
        if not (dx or dy or scale!=1):
            continue
        if blink.partial(pose):
            image,stats['blink'] = blink.composite(frame,pose,box,dx,dy,donor,scale=scale)
            patch = image[y:y+h,x:x+w]
        else:
            patch = transform(frame,pose,scale,dx,dy,box)
        original = frame[y:y+h,x:x+w]
        if dx or dy:
            require(not np.array_equal(original,patch), 'No visible movement in one of the eyes.')
        roi = result[y:y+h,x:x+w]
        changed = np.any(patch!=original,axis=2)
        roi[changed] = patch[changed]
    metrics['box'] = list(cv.boundingRect(np.array([(x+i,y+j) for x,y,w,h in boxes
                                                   for i,j in [(0,0),(w-1,h-1)]],np.int32)))
    return result,metrics
