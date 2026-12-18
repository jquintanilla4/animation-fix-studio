"""Composite a round iris behind partially closed lids on detailed gaze tracks."""
import cv2 as cv
import numpy as np

from reflections import _shine


def lids(pose, x):
    knots = np.linspace(*pose[:2], 5)
    return np.interp(x, knots, pose[2:7]), np.interp(x, knots, pose[7:12])


def partial(pose):
    top, bottom = lids(pose, pose[14])
    return pose[9]-pose[4] < .45*(pose[1]-pose[0]) or bottom-top < 1.45*pose[16]


def profiles(seq, poses, spans):
    """Only borrow the same iris's radial color from a clear key in this visible span.

    A median per ring excludes small reflections. Never copy the neighboring lid,
    sclera, phase of motion or a glint from an earlier exposure.
    """
    donors = {}
    for span in spans:
        anchors = {}
        for key in span:
            n = key[0]
            p = poses[n]
            if partial(p) or p[-1]==2:
                continue
            x, y, r = p[14:17]
            a, b = int(x-r), int(y-r)
            if min(a,b) < 0 or x+r >= seq[n].shape[1] or y+r >= seq[n].shape[0]:
                continue
            yy, xx = np.mgrid[b:int(y+r)+1, a:int(x+r)+1]
            top, bottom = lids(p, xx)
            radius = np.hypot(xx-x, yy-y)/r
            visible = (yy > top+1) & (yy < bottom-1) & (xx > p[0]+1) & (xx < p[1]-1)
            rings = [seq[n][yy,xx][visible & (radius >= lo) & (radius < hi)]
                     for lo,hi in [(0,.38),(.38,.58),(.58,.76),(.76,.9)]]
            if min(map(len,rings)) < 4:
                continue
            colors = np.array([np.median(ring,axis=0) for ring in rings])
            contrast = colors[2].mean()-colors[0].mean()
            if 8 <= contrast <= 95 and colors[3].mean() < colors[0].mean()+100:
                anchors[n] = colors
        for n in range(span[0][0],span[-1][0]+1):
            p = poses[n]
            if not partial(p):
                continue
            for k in sorted(anchors,key=lambda k:abs(k-n)):
                if abs(k-n) <= 6 and .8 <= poses[k][16]/p[16] <= 1.25:
                    donors[n] = (k,anchors[k])
                    break
    return donors


def move_iris(frame, pose, box, dx, dy, *, refine=False, coherent=False):
    """Move a resolved iris behind stationary lids. Return None for a slit or weak contrast."""
    x,y,w,h = box
    patch = frame[y:y+h,x:x+w].astype('f')
    left,right = pose[:2]
    tx,ty,r = pose[14:17]
    if r < 10 or pose[9]-pose[4] < r or not (dx or dy):
        return None
    yy,xx = np.mgrid[y:y+h,x:x+w]
    top,bottom = lids(pose,xx)
    # A straight chord across the first quarter of a curved opening leaves
    # a triangle of the old pupil. Round the two steep corner segments.
    t = np.clip((xx-left)*4/(right-left),0,4)
    for side_index,local in ((0,t),(4,4-t)):
        inner_index = 1 if side_index==0 else 3
        bulge = np.where(local<1,np.sqrt(local)-local,0.)
        top -= bulge*max(0,pose[2+side_index]-pose[2+inner_index])
        bottom += bulge*max(0,pose[7+inner_index]-pose[7+side_index])
    dist = np.minimum.reduce([yy-top,bottom-yy,xx-left,right-xx])
    old = np.hypot(xx-tx,yy-ty)
    core = (old < .65*r) & (dist > 2)
    exposed = (old > 1.12*r) & (dist > 2)
    if min(core.sum(),exposed.sum()) < r:
        return None
    pupil = np.median(patch[core],axis=0)
    white = np.percentile(patch[exposed],90,axis=0)
    contrast = white.mean()-pupil.mean()
    if contrast < 30:
        return None

    # Measure the visible limbus along radial rays. Require a sustained transition
    # to sclera so a small catchlight cannot determine the radius.
    def sample(u,v):
        return cv.remap(patch,(u-x).astype('f'),(v-y).astype('f'),
                        cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    theta = np.linspace(0,2*np.pi,96,endpoint=False)[:,None]
    radial = np.linspace(.72*r,1.24*r,32)
    u,v = tx+np.cos(theta)*radial,ty+np.sin(theta)*radial
    a,b = lids(pose,u)
    clear = (a+2<v) & (v<b-2) & (left+2<u) & (u<right-2)
    level = (sample(u,v).mean(2)-pupil.mean())/contrast
    edge = (level[:,:-4]<.38) & (level[:,4:]>.5) & clear[:,:-4] & clear[:,4:]
    rays,steps = np.where(edge)
    if not coherent and len(np.unique(rays))>=8:
        r = np.clip(np.median(radial[steps+2]),.9*r,1.08*r)

    # Shade the newly exposed white with the same eye's light, occlusion
    # under the lash and a gradual falloff into the corner of the socket.
    def ease(t):
        t = np.clip(t,0,1)
        return t*t*(3-2*t)
    side = np.minimum(xx-left,right-xx)
    shade = (.32+.68*ease((yy-top)/(.8*r))) * (.64+.36*ease((bottom-yy)/(.45*r)))
    shade *= .56+.44*ease(side/(.85*r))
    fill = pupil+(white-pupil)*shade[...,None]
    exposure = coherent.get('exposed') if isinstance(coherent,dict) else None
    if exposure:
        # Reconstruct the vacated side in its own lighting. Avoid multiplying
        # a shaded donor by the corner shadow a second time.
        color = np.minimum(white,np.array(exposure['bgr']))
        occlusion = (.21+.79*ease((yy-top)/(.62*r))) * (.58+.42*ease((bottom-yy)/(.33*r)))
        side_fill = pupil+(color-pupil)*occlusion[...,None]
        mix = ease(((tx-xx)*np.sign(dx)/r-.25)/.42)
        fill += (side_fill-fill)*mix[...,None]
    # Only replace the part vacated by the original disk. Keep the underlying
    # shading and existing iris edge on the advancing side when sampling it.
    softness = max(1.2,r*(.105 if refine else .075))
    vacated = ease((r+2*softness-old)/(2*softness))
    base = patch+(fill-patch)*vacated[...,None]
    u,v = xx-dx,yy-dy
    radius = np.hypot(u-tx,v-ty)
    a,b = lids(pose,u)
    pad = np.minimum(np.maximum(0,(b-a)/2),max(1.5,.09*r))
    pigment = sample(u,np.clip(v,a+pad,b-pad))
    if coherent:
        # Keep the same rigid interior and catchlight kernel across the fixation.
        # Only sample where the cubic footprint lies entirely behind the lids.
        rich = cv.remap(patch,(u-x).astype('f'),(v-y).astype('f'),
                        cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
        safe = ease(np.minimum.reduce([u-left,right-u,v-a,b-v])-2)
        pigment += (rich-pigment)*safe[...,None]
    # Extend only iris pigment into newly visible areas. Preserve actual
    # reflections by sampling the unblurred interior at the rigid offset.
    valid = ease(np.minimum.reduce([u-left,right-u,v-a,b-v])/softness)
    inner = sample(tx+.76*(u-tx),ty+.76*(v-ty))
    inner = np.minimum(inner,pupil+.22*(white-pupil))
    pigment = inner+(pigment-inner)*valid[...,None]
    boundary = ease((radius-.82*r)/(.15*r))
    pigment += (np.minimum(pigment,inner+.14*contrast)-pigment)*boundary[...,None]
    disk = ease((r+softness-radius)/(2*softness))
    moved = base+(pigment-base)*disk[...,None]
    # Feather lightening farther from the lash than darkening. Keep the
    # original skin, liner and lower lid even when the opening is oblique.
    lightening = moved.mean(2)>patch.mean(2)
    weight = ease(dist/np.where(lightening,max(2.,.21*r),1.5))
    weight *= ease(side/max(2.,.23*r))
    if exposure:
        # Feather once against the actual canthus. The donor already includes
        # sclera shade and the rim should not blink as a landmark crosses a pixel.
        reveal = ease((dist-.35)/max(2.,.12*r))
        weight += (reveal-weight)*mix*lightening
    # A five-point chord can land inside the sclera on a steep lid. Follow
    # the local drop in brightness into the liner on the advancing side.
    # A smooth opacity from the original antialiased edge avoids a pale seam.
    light = patch.mean(2)
    depth = max(3.,.22*r)
    liner = np.minimum.reduce([sample(xx,bottom+depth*t).mean(2) for t in (.5,.8,1.)])
    sclera = (light-liner)/contrast
    nearby = ease((bottom+depth-yy)/(.5*depth))*ease((yy-bottom+depth)/(.5*depth))
    advance = (old>r*.92) & (radius<r+softness) & (side>2) & ~lightening
    coverage = ease((sclera-.005)/.26)*ease((light-pupil.mean()-.16*contrast)/(.16*contrast))
    weight = np.where(advance,np.maximum(weight,coverage*nearby),weight)
    output = patch+(moved-patch)*weight[...,None]
    if refine=='lid':
        # Redetect the inner margin just under the dark upper lash. Limit the
        # search to an iris-sized neighborhood so it cannot pick up the brow.
        search = np.abs(yy-top)<.32*r
        below = cv.GaussianBlur(light,(3,3),0)
        lift = np.roll(below,-2,axis=0)-np.roll(below,1,axis=0)
        score = np.where(search & (np.roll(below,1,axis=0)<pupil.mean()+.12*contrast),
                         lift-.04*contrast*np.abs(yy-top)/r,0)
        idx = score.argmax(axis=0)
        rim = np.where(score.max(0)>.10*contrast,idx+y,top[0])
        rim = cv.GaussianBlur(rim[None,:],(11,1),2)[0]
        upper = np.clip(rim,top-.30*r,top+.12*r)
        margin = np.minimum.reduce([yy-upper,bottom-yy,xx-left,right-xx])
        local = ease((yy-upper)/2)*ease((upper+.63*r-yy)/(.3*r))
        local *= ease((r+softness-old)/softness)*ease((side-1)/(.3*r))
        shade2 = (.18+.82*ease((yy-upper)/(.85*r))) * (.56+.44*ease(side/(.85*r)))
        clean = pupil+(white-pupil)*shade2[...,None]
        blended = clean+(pigment-clean)*disk[...,None]
        output += (blended-output)*(local*ease(margin/2))[...,None]
    out = frame.copy()
    out[y:y+h,x:x+w] = np.rint(output).clip(0,255).astype('uint8')
    return out


def composite(frame, pose, box, dx, dy, donor, *, scale=1.):
    """Keep the measured disk rigid and let the lid contour determine visibility."""
    x,y,w,h = box
    patch = frame[y:y+h,x:x+w]
    yy, xx = np.mgrid[y:y+h,x:x+w]
    left, right = pose[:2]
    tx,ty,r,rx,ry,rr,mode = pose[14:]
    top, bottom = lids(pose,xx)
    # The five lid samples may miss the arc between knots by a pixel or
    # two. On the advancing side only, follow a verified darker lash trough
    # above bright exposed sclera. Leave the lash itself untouched.
    if abs(dx) >= .2*r and h>=5:
        line = np.floor(top[0]-y).astype(int).clip(0,h-2)
        cols = np.arange(w)
        light = patch.mean(2)
        rows = np.clip(line-np.arange(4)[:,None],0,h-1)
        trough = light[rows,cols].argmin(0)
        dark = light[rows[trough,cols],cols]
        visible = (light[line,cols]-dark>10) & (light[line+1,cols]-dark>14)
        leading = (xx[0]-tx-dx)*dx>0
        supported = visible & leading & (abs(xx[0]-tx-dx)<r) & (abs(xx[0]-tx)>.58*r)
        top = np.where(supported,np.minimum(top,y+line-trough),top)
    gap = bottom-top
    dist = np.minimum.reduce([yy-top,bottom-yy,xx-left,right-xx])
    band = max(1., .16*r)
    def fade(a):
        return np.clip(a/band,0,1)
    # Preserve the eyelashes and skin, even on a two-pixel slit.
    opening = fade(dist) * (gap >= 2)
    # Narrow the feather for darkening on the first visible row. A light
    # residual here reads as a white outline even when just one pixel high.
    contact = np.clip(dist*1.5,0,1)*(gap>=2)
    u,v = tx+(xx-tx-dx)/scale, yy-dy
    radius = np.hypot(xx-tx-dx,v-ty)
    r *= scale
    moved = dx or dy or scale!=1
    old = np.hypot(xx-tx,yy-ty)
    disk = fade(r+.5*band-radius)
    inside = (dist > 0) & (radius < .85*r)
    if not inside.any():
        raise ValueError('No visible iris behind the lid.')
    result = patch.astype(float)
    stats = dict(opening=round(float(pose[9]-pose[4]),2), rimPixels=0)

    def sample(image, sx, sy):
        return cv.remap(image,(sx-x).astype('f'),(sy-y).astype('f'),
                        cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(float)

    def mix(image, color, mask):
        return image+(color-image)*mask[...,None]

    if moved or mode == 2:
        # Clamp occluded samples only. Mapping the whole opening to the new
        # lid height would squash the pupil or pull lashes into the iris.
        upper, lower = lids(pose,u)
        pad = np.minimum(band,(lower-upper)*.5)
        texture = sample(patch,u,np.clip(v,upper+pad,lower-pad))
        valid = fade(np.minimum.reduce([u-left,right-u,lower-upper-1]))
        texture = mix(result,texture,valid)
        # Fill the vacated side from this exposure's sclera only.
        whites = patch[(dist>=1) & (old>r+band)]
        vacated = fade((r+2*band-old)/2)
        if len(whites)>=4:
            white = np.percentile(whites,90,axis=0)
            # Falloff into the shadow of both lids, including in a sliver.
            shade = .59+.41*fade(dist/2)
            fill = white*shade[...,None]
            texture = mix(fill,texture,disk)
        else:
            texture = mix(result,texture,disk)
        weight = np.maximum(disk,vacated)*opening
        if mode == 2 and not (dx or dy):
            # Round off a squared edge only on the side with exposed white.
            weight *= fade(radius-r+band)*fade(1.5*band-abs(radius-r))
            weight *= fade((texture-result).mean(2)/16)
        weight = np.maximum(weight,contact*disk*fade((result-texture).mean(2)/15))
        result = mix(result,texture,weight)

    # Pale upper arcs and tiny white spots have different causes. Compare
    # against a sample towards the pupil, away from the closing lash.
    cx,cy = tx+dx,ty+dy
    sx = cx+.22*(xx-cx)
    upper,lower = lids(pose,sx)
    sy = upper+.50*(lower-upper)
    # Median filtering prevents the speck itself from becoming its own baseline.
    inner = sample(cv.medianBlur(result.astype('f'),3),sx,sy)
    gray = result.mean(2)
    excess = gray-inner.mean(2)
    upper_band = yy-top <= np.minimum(.55*r, .55*gap)
    edge = (radius>.56*r) & (yy<=cy+.28*r)
    # Limit the search to the measured disk. A glint in the fixed eye
    # protects matching highlights on this eye, even when a lid is low.
    fixed = _shine(frame,(rx,ry,rr))[-1]
    # Streaks gather on the leading edge during a large horizontal move.
    # Avoid the trailing boundary where the real sclera begins.
    leading = (xx-cx)*np.sign(dx if dx else cx-(left+right)/2)>0
    cap = ((radius<.91*r) & (upper_band | edge) |
           ((radius<1.02*r) & leading & (yy-top<.72*gap))) & (dist>0) & (lower-upper>=2)
    if fixed > 0:
        cap &= (radius>.68*r) & (yy-top<=band) & (excess<45)
    # A shallow bright strip touching the lid can be much dimmer than an
    # open-eye glint. Use both local contrast and the underlying iris tone.
    # A naturally lighter band of iris pigment is often more saturated
    # than the pupil. A white artifact raises all three channels.
    lift = (result-inner).min(2)
    peak = (excess>12) & (gray>1.33*inner.mean(2)) & (lift>.35*excess)
    spots = cap & peak
    if spots.any():
        weight = cv.GaussianBlur(cv.dilate(spots.astype('f'),np.ones((3,3),'uint8')),(5,5),.9)
        weight = np.maximum(weight,spots*.96)*contact*fade(r+band-radius)
        weight *= np.clip(lift/8,0,1)
        if fixed > 0:
            weight *= (excess<45)
        result = mix(result,np.minimum(result,inner+4),weight)
        stats['rimPixels'] = int(spots.sum())

    if donor is not None and (mode == 2 or moved):
        # Restore the radial pupil/ring only where an actual sliver survives.
        # Match its shadow and retain the drawing's own edges and motion blur.
        core = inside & (radius<.53*r)
        if core.sum() >= 4 and gap[core].max() >= 4:
            k, colors = donor
            tone = np.median(result[core],axis=0)
            flat = np.percentile(result[inside].mean(1),80)-tone.mean() < 10
            if (flat or mode==2) and abs(tone.mean()-colors[0].mean()) < 45:
                radial = np.stack([np.interp(radius/r,[.2,.48,.67,.83],c)
                                   for c in colors.T],axis=2)
                ring = tone+.72*(radial-colors[0])
                weight = opening*fade(r-radius)*.7*(excess<45)
                result = mix(result,ring,weight)
                stats['textureFrame'] = k
    if moved or mode == 2:
        # Match the softness of a moving lid at the old and new disk edges.
        edge = np.minimum(abs(radius-r),abs(old-r))
        smooth = cv.GaussianBlur(result,(0,0),min(1.45,.1*r))
        result = mix(result,smooth,opening*fade(3*band-edge)*.85*np.maximum(disk,vacated))
    if mode == 2 and 'textureFrame' not in stats:
        raise ValueError('Need a clear iris key in the same visible stretch.')
    out = frame.copy()
    out[y:y+h,x:x+w] = np.rint(result).clip(0,255).astype('uint8')
    return out, stats
