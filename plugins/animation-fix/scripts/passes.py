"""Explicit review requests and reversible local timing passes."""
import re

import cv2 as cv
import numpy as np

from studio import frames, load, require, small, store_edit, update
from smooth import interpolator, model_path

MODEL=model_path()
DETAIL_FRAMES=24
ROUND_LIMIT=4
PERSISTENT_LIMIT=8


def selection(m,data):
    start,end=data['start'],data['end']
    require(type(start) is int and type(end) is int and 1<=start<=end<=m['count'],'Invalid source range.')
    require(type(data.get('smooth',False)) is bool,'Invalid playback rate.')
    return dict(start=start,end=end,smooth=data.get('smooth',False),revision=m['revision'])


def request_pass(m,data):
    span=selection(m,data)
    note=data.get('note')
    require(isinstance(note,str) and 0<len(note.strip())<=400,'Describe the problem in 1–400 characters.')
    if data.get('source')=='chat' and data.get('persistent') is True:
        span['persistent']=True
    mode='sequence' if span['end']-span['start']>=3 else 'astra'
    eye = r'(?:eyes?|iris(?:es)?|pupils?)'
    appearance = (r'(?:shine|bright\w*|reflect\w*|glints?|highlights?|white (?:stuff|arcs?|rims?|specks?|dots?|'
                  r'spots?|artifacts?|streaks?)|pale (?:rims?|arcs?|edges?)|half[ -](?:closed|open)|'
                  r'partial(?:ly)? (?:closed|blinks?)|blobs?|morphed|distorted|squashed|oval|round(?:er|ed)?)')
    if not span['smooth'] and m['count']>=2 and re.search(
            r'\b(?:cross(?:ed)?[ -]?eye(?:s|d)?|lazy eye|gaze|eye[ -]?line|eye contact|catchlights?|eyes? (?:direction|alignment|movement|speed)|'
            r'(?:look(?:s|ing)?|star(?:e|es|ing)) (?:directly |straight )?(?:at|into|towards?) (?:the )?(?:camera|lens|other character|scene partner|viewer)|'
            r'(?:move|rotate|shift|redirect|turn|aim) (?:both |the |her |his |their )*(?:eyes|irises|pupils)|'
            rf'{eye}\b.{{0,45}}\b(?:crossed|misaligned|too (?:far |close to )(?:screen |frame )?(?:left|right))|'
            r'(?:iris|pupil) (?:position|direction|motion)|'
            rf'{eye}\b.{{0,50}}\b{appearance}|{appearance}\b.{{0,50}}\b{eye})\b',
            note,re.I|re.S):
        mode='gaze'
    elif not span['smooth'] and span['end']-span['start']>=DETAIL_FRAMES:
        # The visual planner can distinguish a drawing request from a motion
        # constraint. Keep the selected range fixed when choosing the engine.
        mode='auto'
    if 'adjustment' in data:
        a=data['adjustment']
        require(not span['smooth'] and m['count']>=2 and isinstance(a,dict) and set(a)=={'job','turn','target','dx'}
                and isinstance(a['job'],str) and re.fullmatch('[a-f0-9]{12}',a['job'])
                and type(a['turn']) is int and 1<=a['turn']<=8
                and a['target'] in ('screen-left','screen-right')
                and type(a['dx']) in (float,int) and 0<abs(a['dx'])<=m['width']*.15,
                'Choose a valid gaze trial, eye and horizontal shift.')
        mode='gaze'
        span['adjustment']=a
    return dict(span,focus=note.strip(),mode=mode)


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


def earlier_edits(m,ids):
    # Restoring and replacing an edit can archive the same ID more than once.
    saved={e['id']:e for e in m['history'] if 'start' in e}
    require(all(k in saved for k in ids),'Missing earlier pass.')
    return [saved[k] for k in ids]


def restore(p,revision,eid):
    with update(p) as m:
        require(revision==m['revision'],'Project changed. Refresh and try again.')
        edit=next((e for e in m['edits'] if e['id']==eid),None)
        require(edit and edit.get('prior'),'No earlier pass.')
        ids=edit.get('priorIds',[edit['prior']])
        previous=earlier_edits(m,ids)
        m['edits'].remove(edit)
        m['edits'].extend(previous)
        m['edits'].sort(key=lambda e:e['start'])
        m['history'].append(edit)
    return m
