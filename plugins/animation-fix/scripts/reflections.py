"""Measure compact iris reflections independently of the changing sclera and skin."""
import cv2 as cv
import numpy as np


def _shine(frame, center):
    x, y, radius = center
    r = int(np.ceil(radius))
    h, w = frame.shape[:2]
    left, top = max(0, int(x)-2*r), max(0, int(y)-2*r)
    region = np.s_[top:min(h,int(y)+2*r+1), left:min(w,int(x)+2*r+1)]
    patch = frame[region]
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    size = 2*max(2, round(.30*radius))+1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size,size))
    base = cv.morphologyEx(patch, cv.MORPH_OPEN, kernel)
    contrast = cv.subtract(gray, cv.cvtColor(base, cv.COLOR_BGR2GRAY)).astype(float)
    yy, xx = np.indices(gray.shape)
    distance = np.hypot(xx+left-x, yy+top-y)/radius
    # Only isolated bright peaks on darker iris texture. A white that runs
    # out of the iris is usually the sclera, especially in a half blink.
    count, labels, stats, _ = cv.connectedComponentsWithStats((contrast >= 22).astype('uint8'))
    peaks = np.zeros_like(gray)
    for i in range(1, count):
        component = labels == i
        if stats[i,cv.CC_STAT_AREA] > .45*radius**2:
            continue
        pos = np.unravel_index((contrast*component).argmax(), gray.shape)
        if distance[pos] < .91 and contrast[pos] >= 40 and gray[pos] >= 82:
            peaks[component] = 1
    weight = cv.GaussianBlur(cv.dilate(peaks.astype('f'), np.ones((3,3),'uint8')), (3,3), .65)
    weight *= np.clip((1-distance)/.11,0,1)
    weight *= np.clip((contrast-5)/14,0,1)
    # Combine peak intensity with total bright area. Several weaker
    # reflections together can be more conspicuous than one bright point.
    energy = np.sum((contrast*weight)**1.35)**(1/1.35)/radius**(2/1.35)
    return region, base, weight, float(energy)


def match_highlights(frame, target, reference):
    """Return the adjusted frame and measured contrast. Never amplify a glint."""
    region, base, weight, current = _shine(frame, target)
    fixed = _shine(frame, reference)[-1]
    gain = 1.
    if current > 0 and fixed > 0 and current > 1.05*fixed:
        gain = max(.22, fixed/current)
    result = frame.copy()
    if gain < 1:
        patch = frame[region]
        excess = cv.subtract(patch, base)
        result[region] = np.rint(patch - (1-gain)*weight[...,None]*excess).astype('uint8')
    return result, dict(contrast=round(current,2), reference=round(fixed,2), gain=round(gain,3))
