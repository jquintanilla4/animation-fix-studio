"""Explicit review requests and reversible local timing passes."""
from pathlib import Path

import cv2 as cv
import numpy as np

from studio import frames, load, require, small, store_edit, update
from smooth import interpolator

MODEL=Path('.models/rife.onnx').resolve()


def selection(m,data):
    start,end=data['start'],data['end']
    require(type(start) is int and type(end) is int and 1<=start<=end<=m['count'],'Invalid source range.')
    require(type(data.get('smooth',False)) is bool,'Invalid playback rate.')
    return dict(start=start,end=end,smooth=data.get('smooth',False),revision=m['revision'])


def request_pass(m,data):
    span=selection(m,data)
    note=data.get('note')
    require(isinstance(note,str) and 0<len(note.strip())<=400,'Describe the problem in 1–400 characters.')
    return dict(span,focus=note.strip(),mode='sequence' if span['end']-span['start']>=3 else 'astra')


def timing_map(thumbs):
    # Reduce isolated speed spikes without eliminating easing or changing span endpoints.
    travel=np.array([cv.absdiff(a,b).mean() for a,b in zip(thumbs,thumbs[1:])])
    require(len(travel)>=2 and travel.max()>1,'No visible motion to retime.')
    require(travel.max()<42,'The span may cross a cut. Choose a shorter span.')
    local=np.convolve(np.pad(travel,2,mode='edge'),[.1,.2,.4,.2,.1],mode='valid')
    weights=np.clip((travel+1)/(local+1),.6,1.6)
    time=np.r_[0,np.cumsum(weights)]
    ids=np.arange(len(thumbs))
    offset=np.interp(ids*time[-1]/ids[-1],time,ids)-ids
    return ids+np.clip(offset,-.42,.42)*.85


def retime(p,m,start,end,between=None):
    require(type(start) is int and type(end) is int and 1<=start<=end<=m['count'],'Invalid frame range.')
    require(end-start<96 and (end-start+3)*m['width']*m['height']<160_000_000,
            'Use a shorter range for this resolution.')
    matches=[e for e in m['edits'] if start<=e['end'] and end>=e['start']]
    require(not matches or (len(matches)==1 and matches[0]['start']==start and matches[0]['end']==end),
            'Select one complete repair or a span without existing edits.')
    require(not matches or matches[0]['status']=='applied','Apply the current edit before retiming it.')
    first=max(1,start-1)
    images=[im for _,im in frames(p,m,True,first,min(end+1,m['count']))]
    coords=timing_map([small(im) for im in images])
    require(np.max(abs(coords-np.arange(len(coords))))>.04,
            'Timing is already even. Describe the remaining issue for Codex.')
    if between is None:
        require(MODEL.is_file(),'Local RIFE model missing. Ask Codex to set up interpolation.')
        between=interpolator(MODEL)
    result=[]
    for n in range(start-first,end-first+1):
        t=coords[n]
        i=int(t)
        if abs(t-n)<.035:
            result.append(images[n])
        else:
            result.append(between(images[i],images[i+1],t-i))
    with update(p) as current:
        require(current['revision']==m['revision'],'Project changed. Refresh and try again.')
        previous=matches[0] if matches else None
        if previous:
            current['edits'].remove(previous)
            current['history'].append(previous)
        edit=store_edit(p,current,start,result,box=[0,0,m['width'],m['height']],kind='Motion',
                        method='RIFE timing pass',issue=previous['issue'] if previous else 'Uneven motion',
                        note='Redistributed abrupt movement between nearby frames. Compare the timing before applying.',
                        status='pending',checks={'offsets':(coords-np.arange(len(coords))).round(3).tolist()},
                        prior=previous['id'] if previous else None)
    return edit['id']


def restore(p,revision,eid):
    with update(p) as m:
        require(revision==m['revision'],'Project changed. Refresh and try again.')
        edit=next((e for e in m['edits'] if e['id']==eid),None)
        require(edit and edit.get('prior'),'No earlier pass.')
        ids=edit.get('priorIds',[edit['prior']])
        saved={e['id']:e for e in m['history'] if 'start' in e}
        require(all(k in saved for k in ids),'Missing earlier pass.')
        m['edits'].remove(edit)
        m['edits'].extend(saved[k] for k in ids)
        m['edits'].sort(key=lambda e:e['start'])
        m['history'].append(edit)
    return m
