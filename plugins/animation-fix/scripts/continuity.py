"""Conservative single-frame outliers and bidirectional continuity checks."""
import cv2 as cv
import numpy as np


def small(im):
    h, w = im.shape[:2]
    scale = min(1, 512 / max(w, h))
    return cv.resize(im, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)


def diff(a, b):
    return cv.absdiff(a, b).max(axis=2).astype(np.float32)


def measure(left, center, right, candidate, mask):
    # Score both transitions independently. Never accept a shift of the jump to the other side.
    errors = [float(diff(other, frame)[mask].mean())
              for frame in (center, candidate) for other in (left, right)]
    a, b, c, d = errors
    return dict(zip(('leftBefore', 'rightBefore', 'leftAfter', 'rightAfter'),
                    map(lambda x: round(x, 2), errors))) | {
        'improved': c < a * .83 and d < b * .83,
        'gain': round(1 - (c + d) / max(1, a + b), 3)
    }


def align(a, b):
    # Inverse halfway warp, estimated on the proxy and applied at source resolution.
    x, y = small(a), small(b)
    flow = cv.calcOpticalFlowFarneback(cv.cvtColor(x, cv.COLOR_BGR2GRAY),
                                       cv.cvtColor(y, cv.COLOR_BGR2GRAY),
                                       None, .5, 4, 19, 3, 5, 1.2, 0)
    h, w = a.shape[:2]
    field = cv.resize(flow, (w, h))
    field *= (-.5 * w / x.shape[1], -.5 * h / x.shape[0])
    field[:, :, 0] += np.arange(w)
    field[:, :, 1] += np.arange(h)[:, None]
    return cv.remap(a, field, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)


def detect(a, b, c):
    left, middle, right = map(small, (a, b, c))
    gap = diff(left, right)
    if gap.mean() > 35:  # shot boundary or rapid movement
        return
    jump = np.minimum(diff(left, middle), diff(right, middle))
    abnormal = (jump > 41) & (jump > gap * 1.8 + 18)
    if abnormal.mean() < .0009:
        return
    joined = cv.morphologyEx(abnormal.astype('uint8'), cv.MORPH_CLOSE, np.ones((7, 7), 'uint8'))
    n, labels, stats, _ = cv.connectedComponentsWithStats(joined)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv.CC_STAT_AREA] >= max(28, abnormal.size * .0006)
    region = keep[labels]
    if (region & abnormal).mean() < .0008:
        return
    h, w = b.shape[:2]
    full = float(region.mean()) > .36
    motion = float(gap[region].mean()) > 3
    if not full and (gap[region].mean() > 14 or gap.mean() > 8 or ((jump > 25).mean() > .04 and gap.mean() > 3)):
        return
    if motion:
        prev, following = align(a, c), align(c, a)
    else:
        prev, following = a, c
    if full:
        region[:] = True
    mask = cv.resize(cv.dilate(region.astype('uint8'), np.ones((5, 5), 'uint8')),
                     (w, h), interpolation=cv.INTER_NEAREST)
    predicted = cv.addWeighted(prev, .5, following, .5, 0)
    result = b.copy()
    cv.copyTo(predicted, mask, result)
    score = measure(a, b, c, result, mask > 0)
    disagreement = float(diff(prev, following)[mask > 0].mean())
    score['disagreement'] = round(disagreement, 2)
    stable = score['improved'] and score['gain'] >= .68 and disagreement < 8
    confident = stable and not full and region.mean() < .14 and gap.mean() < 13
    if not full and score['gain'] < .25:
        return
    return result, {
        'box': list(cv.boundingRect(mask)),
        'kind': 'Flicker' if full else ('Motion' if motion else 'Detail'),
        'issue': 'Single-frame flash' if full else 'Brief change in a moving area' if motion
                 else 'Detail appears for one frame',
        'note': ('Aligned both neighbors and reconstructed the affected area.' if motion else
                 'Rebuilt the affected area from matching adjacent frames.'),
        'method': 'Motion compensation' if motion else 'Neighbor blend',
        'status': 'applied' if confident else 'pending',
        'checks': score
    }
