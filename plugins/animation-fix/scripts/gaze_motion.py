"""Solve relative to moving sockets. Audit pixels independently of the proposed path."""
import cv2 as cv
import numpy as np

from iris import bounds, require


def gray(frame):
    return cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


def flow(a, b, pts, window):
    pts = np.float32(pts).reshape(-1, 2)
    opts = dict(winSize=(window, window), maxLevel=2)
    dst, ok, err = cv.calcOpticalFlowPyrLK(a, b, pts, None, **opts)
    back, valid, _ = cv.calcOpticalFlowPyrLK(b, a, dst, None, **opts)
    keep = ((ok.ravel() == 1) & (valid.ravel() == 1) & (err.ravel() < 28) &
            (np.linalg.norm(back - pts, axis=1) < 1.25))
    return pts[keep], dst[keep]


def socket(a, b, pose):
    """Fit the facial plane outside the moving irises, including both canthi."""
    t, u = pose[14:20].reshape(2, 3)
    mask = np.zeros_like(a)
    for x, y, r in (t, u):
        cv.circle(mask, (round(x), round(y)), round(2.35*r), 255, -1)
    for x, y, r in (t, u):
        cv.circle(mask, (round(x), round(y)), round(max(1.2*r,r+8)), 0, -1)
    # Stationary held cels can have very little trackable texture. Verify
    # identity outside the iris footprints before fitting a moving plane.
    visible = mask != 0
    if visible.any() and a[visible].std() > 3 and np.array_equal(a[visible],b[visible]):
        return np.eye(2,3)
    pts = cv.goodFeaturesToTrack(a, 100, .003, max(3, t[2]/5), mask=mask)
    if pts is None:
        return
    x, y = flow(a, b, pts, 17)
    if len(x) < 6:
        return
    affine, good = cv.estimateAffine2D(x, y, ransacReprojThreshold=max(1, t[2]*.065))
    if affine is None or good.sum() < max(6, .5*len(x)):
        return
    scale = np.linalg.svd(affine[:, :2], compute_uv=False)
    if np.linalg.det(affine[:, :2]) > 0 and .8 < min(scale) and max(scale) < 1.25:
        return affine


def travel(a, b, circle):
    x, y, r = circle
    grid = np.mgrid[-.82:.82:13j, -.7:.38:9j].reshape(2, -1).T
    first, last = flow(a, b, [x, y]+grid*r, max(9, int(r*.25)*2+1))
    if len(first) >= 12:
        return np.median(last-first, axis=0)


def movement(a, b, p, transform):
    """Displacement of each iris minus the local motion of its own socket."""
    pair = []
    for iris in p[14:20].reshape(2, 3):
        delta = travel(a, b, iris)
        if delta is None or transform is None:
            return
        pair.append(delta - (transform @ np.r_[iris[:2], 1] - iris[:2]))
    return np.array(pair)


def aperture(p):
    return (p[9]-p[4])/p[16]


def exposed_color(seq, images, poses, keys):
    """Sample the same corner when visible immediately across a glance.

    Only transfer a robust RGB statistic. No donor texture, lid or iris can
    bleed into a different head pose. Reject blinks and vertically moving lids.
    """
    for n,neighbor in ((keys[0],keys[0]-1),(keys[-1],keys[-1]+1)):
        if neighbor not in seq or neighbor in poses:
            continue
        p = poses[n]
        plane = socket(images[n],images[neighbor],p)
        relative = movement(images[n],images[neighbor],p,plane)
        if relative is None:
            continue
        x,y,r = p[14:17]
        dx,dy = relative[0]
        if dx*p[12]<=0 or abs(dx)<.18*r or abs(dy)>.35*abs(dx):
            continue
        bx,by,w,h = bounds(seq[n],p)
        yy,xx = np.mgrid[by:by+h,bx:bx+w]
        knots = np.linspace(*p[:2],5)
        a,b = [np.interp(xx,knots,ys) for ys in (p[2:7],p[7:12])]
        margin = np.minimum.reduce([yy-a,b-yy,xx-p[0],p[1]-xx])
        exposed = ((margin>1) & (np.hypot(xx-x,yy-y)<1.02*r) &
                   (np.hypot(xx-x-dx,yy-y-dy)>1.02*r))
        u,v = plane @ np.array([xx.ravel(),yy.ravel(),np.ones(xx.size)])
        sample = cv.remap(seq[neighbor],u.reshape(xx.shape).astype('f'),
                          v.reshape(xx.shape).astype('f'),cv.INTER_LINEAR)
        pixels = sample[exposed]
        if len(pixels)<r:
            continue
        color = np.percentile(pixels,75,axis=0)
        base = np.median(seq[n][yy[exposed],xx[exposed]],axis=0)
        if color.mean()-base.mean()>=25 and np.max(color)-np.min(color)<.65*color.mean():
            return dict(frame=neighbor,bgr=color.tolist())


def runs(images, poses, spans):
    """Split only on source evidence. Never propagate through closure or a guide."""
    for span in spans:
        group = []
        for n in range(span[0][0], span[-1][0]+1):
            p = poses[n]
            eligible = not p[20] and p[12:14].any() and aperture(p) >= 1
            if group and eligible:
                q = poses[n-1]
                matrix = socket(images[n-1], images[n], q)
                motion = movement(images[n-1], images[n], q, matrix)
                if (motion is not None and np.linalg.norm(motion, axis=1).max() < .18*q[16]
                        and np.linalg.norm(motion[0]-motion[1]) < .115*q[16]
                        and abs(aperture(p)-aperture(q)) < .38 and p[12:14] @ q[12:14] > 0):
                    group.append((n, matrix))
                    continue
            if len(group) >= 3:
                yield group
            group = [(n, None)] if eligible else []
        if len(group) >= 3:
            yield group


def solve(seq, poses, plan):
    """Estimate one local correction per fixation. Source pixels carry the acting."""
    images = {n:gray(im) for n,im in seq.items()}
    holds = []
    openings = plan.get('referenceOpenings', {})
    for group in runs(images, poses, plan['spans']):
        keys = [n for n, _ in group]
        transforms = [np.eye(3)]
        for _, affine in group[1:]:
            transforms.append(np.vstack([affine, [0,0,1]]) @ transforms[-1])
        # Anchor to the middle exposure, avoiding a bias towards the entry pose.
        matrices = np.array(transforms) @ np.linalg.inv(transforms[len(group)//2])
        local = np.linalg.inv(matrices)
        original = np.array([poses[n] for n in keys])
        rotations = np.array([m[:2,:2] @ p[12:14] for m,p in zip(local,original)])
        correction = np.median(rotations, axis=0)
        estimates = []
        for n, p, m in zip(keys, original, local):
            if n not in openings:
                continue
            left, right = openings[n]
            width = p[1]-p[0]
            if not (left < p[17] < right and .5*width < right-left < 2*width):
                continue
            # Each aperture has its own scale. The reviewer supplies the prior
            # for foreshortening and intentional convergence, never a timing curve.
            fraction = (p[17]-left)/(right-left)
            estimates.append(float((p[0]+fraction*width-p[14])*m[0,0]))
        if len(estimates) > len(keys)/2:
            estimate = float(np.median(estimates))
            if estimate*correction[0] > 0 and abs(estimate) <= .3*np.median(original[:,1]-original[:,0]):
                correction[0] = (estimate + correction[0])/2
        # Suppress radius/landmark noise without smoothing actual iris travel.
        scales = np.linalg.norm(matrices[:,:2,0], axis=1)
        radius = np.median(original[:,16]/scales)
        # Anchor the mask to motion of the *original iris*, not noisy absolute
        # center picks. Short overlapping windows bound optical flow drift.
        steps = np.array([[0.,0.]] + [travel(images[n],images[n+1],poses[n][14:17])
                                        for n in keys[:-1]]).cumsum(axis=0)
        origins = original[:,14:16] - steps
        for i,(n,m,scale) in enumerate(zip(keys, matrices, scales)):
            p = poses[n]
            p[12:14] = m[:2,:2] @ correction
            p[16] = radius * scale
            p[14:16] = steps[i]+np.median(origins[max(0,i-4):i+5],axis=0)
            require(p[0] <= p[14]+p[12] <= p[1], f'Uncertain socket at F{n}.')
        transitions = protect_keys(images, poses, keys)
        holds.append(dict(frames=keys, transitions=transitions, before=original[:,12:14].tolist(),
                          exposed=exposed_color(seq,images,poses,keys),
                          alignment=estimates, local=correction.tolist(),
                          transforms=matrices[:,:2].round(6).tolist()))
    return holds


def feature(im, p, center):
    """Compact highlights inside the iris, excluding bright connected sclera."""
    x, y, w, h = bounds(im,p)
    patch = im[y:y+h, x:x+w].astype('f')
    yy, xx = np.mgrid[y:y+h,x:x+w]
    r = p[16]
    d = np.hypot(xx-center[0], yy-center[1])/r
    top, bottom = (np.interp(xx, np.linspace(*p[:2],5), v) for v in (p[2:7],p[7:12]))
    interior = (yy>top+1) & (yy<bottom-1)
    core = (d < .91) & interior
    if core.sum() < 8:
        return
    base = np.median(patch[core])
    spot = patch - cv.morphologyEx(patch,cv.MORPH_OPEN,
                                  cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    signal = np.where(core & (patch > base+15), np.maximum(spot-10,0), 0)
    peak = float(signal.max())
    if peak < 18:
        return
    j, i = np.unravel_index(signal.argmax(),signal.shape)
    _, labels = cv.connectedComponents(np.uint8(signal>0))
    signal[labels!=labels[j,i]] = 0
    if np.count_nonzero(signal) > .15*np.pi*r*r:
        return
    return np.array([(signal*xx).sum(),(signal*yy).sum()])/signal.sum(), peak


def register(before, after, p):
    """Measure the *rendered* translation using texture, with subpixel peak fit."""
    x, y, w, h = bounds(before,p)
    tx, ty, r = p[14:17]
    c = p[14:16]
    f, g = feature(before,p,c), feature(after,p,c+p[12:14])
    if f and g:
        return g[0]-f[0], g[1]/f[1]
    # Low-specularity eyes: register the textured pupil inside the aperture.
    half = max(2, int(.46*r))
    u, v = round(tx)-x, round(ty)-y
    src = before[y:y+h,x:x+w]
    template = src[max(0,v-half):v+half+1,max(0,u-half):u+half+1]
    if template.size < 16 or template.std() < 3:
        return None, None
    score = cv.matchTemplate(after[y:y+h,x:x+w], template, cv.TM_CCOEFF_NORMED)
    _, peak, _, (i,j) = cv.minMaxLoc(score)
    if peak < .72:
        return None, None
    def offset(values, k):
        if k<=0 or k>=len(values)-1:
            return 0
        a,b,c = values[k-1:k+2].astype(float)
        return .5*(a-c)/min(-1e-6,a-2*b+c)
    return np.array([i-max(0,u-half)+offset(score[j],i),j-max(0,v-half)+offset(score[:,i],j)]), None


def boundary(images, n, step, p):
    """Estimate travel into the editable endpoint. Try the reverse flow on large turns."""
    if n-step not in images:
        return
    a,b = images[n-step], images[n]
    vectors = []
    for iris in p[14:20].reshape(2,3):
        v = travel(b,a,iris)
        if v is not None:
            v = -v
        else:
            v = travel(a,b,iris)
            if v is None:
                return
        vectors.append(v)
    return np.array(vectors)


def protect_keys(images, poses, keys, *, directed=False):
    # Displacement against a saccade must leave motion in its original direction.
    # Spread any necessary reduction over *moving* exposures, never over a rest.
    transitions = {}
    for step, ordered in [(1,keys), (-1,keys[::-1])]:
        n = ordered[0]
        if n-step in poses:
            continue
        p = poses[n]
        pair = boundary(images,n,step,p)
        if pair is None:
            continue
        v, ref = pair
        speed = np.linalg.norm(v)
        if speed < .2*p[16] or v @ ref <= 0 or np.linalg.norm(ref) < .15*p[19]:
            continue
        against = -p[12:14] @ v/speed
        if against <= .82*speed:
            continue
        delta = p[12:14]*(1-.82*speed/against)
        if directed and abs(v[0]) > abs(v[1]):
            # A horizontal note must not change the height of the glance.
            delta = np.array([delta @ v / v[0], 0.])
        for i,k in enumerate(ordered):
            if i:
                velocity = travel(images[k-step],images[k],poses[k-step][14:17])
                if velocity is None or np.linalg.norm(velocity)<.1*p[16] or velocity @ delta>=0:
                    break
                # Keep most source travel intact when carrying a user's
                # additional rotation through an already moving entry.
                remaining = np.linalg.norm(delta)-(.18 if directed else .30)*np.linalg.norm(velocity)
                if remaining <= 0:
                    break
                delta *= remaining/np.linalg.norm(delta)
            transitions[k] = pair.tolist()
            poses[k][12:14] -= delta
    return transitions


def redirect(seq, poses, holds, step, resolved=()):
    """Keep the requested screen-space increment on the hold, protecting both keys."""
    images = {n:gray(frame) for n,frame in seq.items()}
    base = {n:pose[12] for n,*pose in resolved}
    for hold in holds:
        keys = hold['frames']
        prior = hold.get('directedDx', 0.)
        if prior * step > 0 and all(n in base for n in keys):
            # A second nudge must follow the verified entry/exit timing. Adding
            # another independent ramp on top can double the entry velocity.
            for n in hold['transitions']:
                if n in keys:
                    previous = poses[n][12] - step
                    fraction = np.clip((previous - base[n]) / prior, 0., 1.)
                    poses[n][12] = previous + step * fraction
        # Preserve the new target during later local refits, including head roll.
        hold['directedDx'] = prior + step
        hold['transitions'].update(protect_keys(images, poses, keys, directed=True))


def silhouette(im, p, center):
    """Measure exposed limbus and dark core independently, ignoring occluded arcs."""
    x,y,w,h = bounds(im,p)
    patch = im[y:y+h,x:x+w].astype('f')
    r = p[16]
    theta = np.linspace(0,2*np.pi,120,endpoint=False)[:,None]
    radii = np.linspace(0,1.38,70)*r
    u,v = center[0]+np.cos(theta)*radii,center[1]+np.sin(theta)*radii
    a,b = (np.interp(u,np.linspace(*p[:2],5),ys) for ys in (p[2:7],p[7:12]))
    inside = (u>p[0]+1)&(u<p[1]-1)&(v>a+1)&(v<b-1)
    light = cv.remap(patch,(u-x).astype('f'),(v-y).astype('f'),cv.INTER_LINEAR)
    core = light[inside & (radii<.56*r)]
    if core.size < 8:
        return {}
    dark = np.median(core)
    # A limbus must have a sustained rise, not a one-pixel glint.
    rise = light[:,6:] - light[:,:-6]
    valid = inside[:,6:] & inside[:,:-6] & (radii[3:-3]>.66*r)
    edge = np.where(valid,rise,0)
    visible = edge.max(1) > 26
    result = dict(core=float(dark), rays=int(visible.sum()))
    if visible.sum() >= 6:
        samples = radii[edge.argmax(1)[visible]+3]/r
        result.update(radius=float(np.median(samples)), spread=float(np.std(samples)))
    return result


def audit(seq, revised, poses, holds, openings=None):
    """An independent veto. Compare the two renders, including unchanged neighbors."""
    before = {n:gray(f) for n,f in seq.items()}
    after = {n:gray(f) for n,f in revised.items()}
    issues, measures, transitions = {}, {}, []
    def flag(n, reason):
        issues.setdefault(n,[]).append(reason)
    for n in seq:
        if n not in poses and not np.array_equal(seq[n],revised[n]):
            flag(n,'Protected pixels or reference eye')
    for n, p in poses.items():
        x,y,w,h = bounds(seq[n],p)
        # Include all channels. A luma-only comparison misses chroma spill.
        changed = np.any(seq[n]!=revised[n],axis=2)
        changed[y:y+h,x:x+w] = False
        rx,ry,rr = p[17:20]
        if changed.any() or x <= rx+rr and x+w >= rx-rr:
            flag(n,'Protected pixels or reference eye')
        if p[20] or not p[12:14].any() or aperture(p)<1:
            measures[n]=dict(occluded=bool(aperture(p)<1),appearance=int(p[20]))
            continue
        d, glint = register(before[n],after[n],p)
        src = silhouette(before[n],p,p[14:16])
        dst = silhouette(after[n],p,p[14:16]+p[12:14])
        row = measures[n] = dict(source=src,rendered=dst,highlightRatio=glint)
        if d is None:
            flag(n,'No reliable iris registration')
            continue
        row['shift'] = d.tolist()
        if np.linalg.norm(d-p[12:14]) > max(.65,.03*p[16]):
            flag(n,'Texture slipped')
        if glint is not None and not .55 <= glint <= 1.45:
            flag(n,'Highlight changed')
        if glint is None and feature(before[n],p,p[14:16]) is not None:
            flag(n,'Highlight changed')
        if ('radius' in dst and (abs(dst['radius']-1) > .15 or dst['spread'] > .155)
                or abs(src.get('core',0)-dst.get('core',0)) > 15):
            flag(n,'Iris shape or shading')
        if openings and n in openings:
            left,right = openings[n]
            f = (p[17]-left)/(right-left)
            offset = (p[14]-p[0])/(p[1]-p[0])-f
            corrected = offset+d[0]/(p[1]-p[0])
            row['fractionError'] = [float(offset),float(corrected)]
            if abs(corrected) > .10 or abs(corrected) > abs(offset)+.02:
                flag(n,'Different gaze directions')
    # A saccade between two groups is not a hold. Compare the two independent
    # iris paths in socket space. Do not penalize high speed or sharp reversals
    # already present in the reference animation.
    within = {n for h in holds for n in h['frames'][1:]}
    for n in poses:
        if n in within or 'shift' not in measures[n] or 'shift' not in measures.get(n-1,{}):
            continue
        q = poses[n-1]
        plane = socket(before[n-1],before[n],q)
        original = movement(before[n-1],before[n],q,plane)
        moved = q.copy()
        moved[14:16] += measures[n-1]['shift']
        current = movement(after[n-1],after[n],moved,plane)
        if original is None or current is None:
            flag(n,'Lost eye motion')
            continue
        measures[n].update(sourceVelocity=original.tolist(),renderedVelocity=current.tolist())
        if (np.linalg.norm(current[1])>.16*q[19] and current[0]@current[1]<=0 or
                np.linalg.norm(current[0]-current[1]) >
                np.linalg.norm(original[0]-original[1])+max(.8,.06*q[16])):
            flag(n,'Glance timing')
    for hold in holds:
        keys = hold['frames']
        samples = []
        for n,m in zip(keys,hold['transforms']):
            row = measures.get(n,{})
            if 'shift' not in row:
                samples = []
                continue
            local = np.linalg.solve(np.array(m)[:,:2],row['shift'])
            row['localShift'] = local.tolist()
            samples.append(local)
            if len(samples)<2:
                continue
            q = poses[n-1]
            plane = socket(before[n-1],before[n],q)
            original = movement(before[n-1],before[n],q,plane)
            new = q.copy()
            new[14:16] += measures[n-1]['shift']
            current = movement(after[n-1],after[n],new,plane)
            if original is None or current is None:
                flag(n,'Lost eye motion')
                continue
            dv = samples[-1]-samples[-2]
            row.update(sourceVelocity=original.tolist(),renderedVelocity=current.tolist(),
                       addedVelocity=dv.tolist())
            key = n if n in hold.get('transitions',{}) else n-1
            # Deliberate entry/exit changes must still follow the source flow.
            if key in hold.get('transitions',{}):
                if np.linalg.norm(dv) > max(.6, .36*np.linalg.norm(travel(before[n-1],before[n],q[14:17]))):
                    flag(key,'Glance timing')
                continue
            relative = np.linalg.norm(current[0]-current[1])-np.linalg.norm(original[0]-original[1])
            if np.linalg.norm(dv) > max(.48,.021*q[16]) or relative > max(.7,.03*q[16]):
                flag(n,'Added relative velocity')
            if len(samples)>=3 and n-2 not in hold.get('transitions',{}):
                accel = dv-(samples[-2]-samples[-3])
                row['addedAcceleration'] = accel.tolist()
                if np.linalg.norm(accel)>max(.65,.027*q[16]):
                    flag(n-1,'Unwanted acceleration or reversal')
        for step,n in [(1,keys[0]),(-1,keys[-1])]:
            if n-step in poses or n-step not in before:
                continue
            p = poses[n]
            pair = boundary(before,n,step,p)
            if pair is None or 'shift' not in measures.get(n,{}):
                flag(n,'Unverified boundary')
                continue
            v,ref = pair
            delta = np.array(measures[n]['shift'])
            moved = p.copy()
            moved[14:16] += delta
            observed = boundary(after,n,step,moved)
            # Large vertical glances can lock LK to the moving lash. Check
            # agreement with source flow + independently registered pixels.
            consistent = (observed is not None and
                          np.linalg.norm(observed[0]-v-delta) < .12*p[16])
            projected = observed[0] if consistent else v+delta
            transitions.append(dict(frame=n,neighbor=n-step,source=v.tolist(),
                                    reference=ref.tolist(),rendered=projected.tolist(),
                                    method='flow' if consistent else 'registered texture'))
            if (np.linalg.norm(v)>.2*p[16] and ref@v>0 and
                    projected@v < .12*(v@v)):
                flag(n,'Reversed or stalled glance')
    return dict(passed=not issues,frames=measures,transitions=transitions,issues=issues)


def refine(poses, holds, evidence):
    """Re-fit only bad samples from the same fixation, keeping all guides locked."""
    issues = evidence['issues']
    revised = {n:p.copy() for n,p in poses.items()}
    offsets, edges = [], []
    for n, reasons in issues.items():
        if n not in revised or any(reason in reasons for reason in ('Protected pixels or reference eye',
                                                'Unverified boundary','Lost eye motion')):
            return
        p = revised[n]
        if any(reason in reasons for reason in ('Texture slipped','Highlight changed',
                                               'Iris shape or shading','No reliable iris registration')):
            edges.append(n)
        for hold in holds:
            if n not in hold['frames'] or n in hold['transitions']:
                continue
            if any(reason in reasons for reason in ('Added relative velocity',
                                                   'Unwanted acceleration or reversal')):
                index = hold['frames'].index(n)
                p[12:14] = np.array(hold['transforms'][index])[:,:2] @ hold['local']
                p[12] += hold.get('directedDx',0.)
        if not np.allclose(p[12:14],poses[n][12:14],atol=.01) or n in edges:
            offsets.append([n,*p[12:14].tolist()])
    if offsets:
        return revised,dict(offsets=offsets,softenFrames=edges,
                            reason='Re-fit flagged texture or motion from the source fixation.')
