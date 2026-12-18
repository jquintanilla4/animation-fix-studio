"""Local, source-rate iris tracking and compositing. No host or network dependencies."""
import cv2 as cv
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _follow(gray, a, b, pose):
    """Track the eye as a unit. Avoid independently distorting the pupil and glints."""
    left, right = pose[:2]
    points = np.array([(x, y) for x, top, bottom in
                       zip(np.linspace(left, right, 5), pose[2:7], pose[7:12])
                       for y in (top, (top+bottom)/2, bottom)], np.float32)
    sign = 1 if b > a else -1
    track = {a: np.zeros(2)}
    for n in range(a, b, sign):
        src, dst = gray[n], gray[n+sign]
        new, ok, err = cv.calcOpticalFlowPyrLK(src, dst, points, None)
        back, valid, _ = cv.calcOpticalFlowPyrLK(dst, src, new, None)
        good = ((ok.ravel() == 1) & (valid.ravel() == 1) & (err.ravel() < 30) &
                (np.linalg.norm(back-points, axis=1) < 1.8))
        require(good.sum() >= 6, f'Lost the eye near F{n}.')
        delta = np.median((new-points)[good], axis=0)
        require(np.linalg.norm(delta) <= right-left, f'Possible cut near F{n}.')
        points += delta
        track[n+sign] = track[n] + delta
    return track


def track(seq, start, end, spans, stop):
    """Each visible span is a list of [frame, x0, x1, 5 upper y, 5 lower y, dx].
    Interpolate shape between keys, using motion in both directions for position.
    Never propagate across a blink or a gap in the requested ranges.
    """
    h, w = seq[start].shape[:2]
    require(spans, 'No visible eye spans.')
    poses = {}
    gray = {}
    previous = start-1
    for keys in spans:
        require(len(keys) >= 2, 'Need two visible eye anchors per span.')
        for key in keys:
            require(len(key) == 14 and all(type(i) is int for i in key), 'Invalid eye landmarks.')
            n, x0, x1, *ys, dx = key
            require(previous < n <= end and 0 <= x0 < x1 < w and
                    12 <= x1-x0 <= w*.3 and 0 <= min(ys) <= max(ys) < h and
                    max(ys)-min(ys) <= x1-x0 and 0 < abs(dx) <= (x1-x0)*.30 and
                    all(t <= b for t, b in zip(ys[:5], ys[5:])) and ys[7]-ys[2] >= 4,
                    f'Unreliable eye geometry at F{n}.')
            previous = n
            poses[n] = np.array(key[1:], float)
        for first, last in zip(keys, keys[1:]):
            require(not stop.is_set(), 'Stopped')
            a, b = first[0], last[0]
            require(b-a <= 8 and first[-1]*last[-1] > 0, f'Inconsistent tracking anchors at F{a}.')
            if b == a+1:
                width = poses[a][1]-poses[a][0]
                require(abs(poses[b][0]-poses[a][0]) <= width and
                        abs(poses[b][4]-poses[a][4]) <= width and
                        abs(poses[b][-1]-poses[a][-1]) <= width*.12,
                        f'Abrupt eye change at F{b}.')
                continue
            for n in range(a, b+1):
                if n not in gray:
                    gray[n] = cv.cvtColor(seq[n], cv.COLOR_BGR2GRAY)
            fwd = _follow(gray, a, b, poses[a])
            rev = _follow(gray, b, a, poses[b])
            width = poses[a][1]-poses[a][0]
            expected = [np.mean(poses[b][:2]-poses[a][:2]), np.mean(poses[b][2:12]-poses[a][2:12])]
            require(max(np.linalg.norm(fwd[b]-expected), np.linalg.norm(rev[a]+expected))
                    < width*.18, f'Conflicting eye tracks around F{a}–{b}.')
            for n in range(a+1, b):
                t = (n-a)/(b-a)
                pose = poses[n] = (1-t)*poses[a]+t*poses[b]
                # Keep the measured excursion from a straight line through the two keys.
                move = (1-t)*(fwd[n]-t*fwd[b])+t*(rev[n]-(1-t)*rev[a])
                pose[:2] += move[0]
                pose[2:12] += move[1]
    return dict(sorted(poses.items()))


def shift(frame, pose, strength=1.0):
    """Move iris texture along the opening, tapering displacement at the canthi."""
    left, right, *ys, dx = pose
    require(0 <= left < right < frame.shape[1] and 0 <= min(ys) <= max(ys) < frame.shape[0],
            'Eye track left the frame.')
    x, y = max(0,int(np.floor(left))-3), max(0,int(np.floor(min(ys)))-3)
    x2, y2 = min(frame.shape[1],int(np.ceil(right))+4), min(frame.shape[0],int(np.ceil(max(ys)))+4)
    patch = frame[y:y2, x:x2]
    gx, gy = np.meshgrid(np.arange(x, x2), np.arange(y, y2))
    knots = np.linspace(left, right, 5)

    def lids(coord):
        return np.interp(coord, knots, ys[:5]), np.interp(coord, knots, ys[5:])

    dx *= strength
    top, bottom = lids(gx)
    # Translate the iris rigidly. When the source location is occluded by
    # a lid, supply the exposed white from the same eye in this exposure.
    slope = ((ys[3]+ys[8])-(ys[1]+ys[6]))/(right-left)
    width = right-left
    narrow = np.clip((.49*(right-left)-(ys[7]-ys[2]))/(.20*(right-left)),0,1)
    side = (gx-left)/width if dx < 0 else (right-gx)/width
    offset = dx*(1-narrow*np.clip((side-.61)/.39,0,1))
    src_x = gx-offset
    src_y = gy-offset*slope
    upper, lower = lids(src_x)
    f = np.clip((gy-top)/np.maximum(1,bottom-top),0,1)
    src_y = (1-narrow)*src_y + narrow*(upper+f*(lower-upper))
    src_dist = np.minimum.reduce([src_y-upper, lower-src_y, src_x-left, right-src_x])
    dist = np.minimum.reduce([gy-top, bottom-gy, gx-left, right-gx])
    alpha = np.clip((dist+1.6)/3.3, 0, 1)[...,None]
    warped = cv.remap(patch, (src_x-x).astype('f'), (src_y-y).astype('f'),
                      cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    # The trailing side supplies the replacement sclera, with a soft
    # falloff into the original eyelid shadow.
    candidates = patch[(dist >= 2) & (side > .68)]
    require(len(candidates) >= 4, 'Too little visible sclera.')
    white = np.percentile(candidates, 88, axis=0)
    shade = .775+.225*np.clip(dist/6,0,1)
    mix = np.clip((src_dist-2)/5,0,1)
    mix = np.maximum(mix,np.clip((.64-side)*10,0,1))
    mix = mix*(1-narrow)+narrow
    warped = warped*mix[...,None]+white*(shade*(1-mix))[...,None]
    warped *= (1 - .44*np.clip((.32-side)*5,0,1)*np.clip((6-dist)/6,0,1))[...,None]
    # Keep the existing line and its natural falloff at the outer corner.
    shadow = np.clip((patch.mean(axis=2)-warped.mean(axis=2))/60,0,1)
    alpha = np.maximum(alpha, (np.clip((dist+3)/3,0,1)*shadow*np.clip((.45-side)*6,0,1))[...,None])
    alpha *= np.clip((.92+.08*narrow-side)*7,0,1)[...,None]
    alpha = cv.GaussianBlur(alpha[:,:,0], (5,5), .85)[...,None]
    alpha[dist < -1.5] = 0
    result = frame.copy()
    result[y:y2, x:x2] = np.rint(patch*(1-alpha)+warped*alpha).clip(0,255).astype('uint8')
    return result, [x, y, x2-x, y2-y]
