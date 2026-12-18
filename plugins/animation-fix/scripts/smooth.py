"""Local, optional 2x frame-rate render. No network, uploads or API keys."""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
from uuid import uuid4

import cv2 as cv
import numpy as np
from studio import frames, index, load, probe, require, source_path, write_image, visual_history

MODEL_SHA256 = '4da60c1f20d42dba4f21503140940aa48a488585ead977532bf22e95a0319327'


def model_path():
    local = Path('.models/rife.onnx')
    cached = os.environ.get('ANIMATION_FIX_RIFE')
    return (Path(cached) if cached and not local.is_file() else local).resolve()


def interpolator(model):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    require(hashlib.sha256(model.read_bytes()).hexdigest()==MODEL_SHA256,'Unexpected interpolation model checksum.')
    options=ort.SessionOptions()
    options.intra_op_num_threads=6
    options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])

    def between(a,b,t=.5):
        pair=np.concatenate((a[:,:,::-1],b[:,:,::-1]),axis=2)
        inputs={'input':pair.transpose(2,0,1)[None].astype(np.float32)/255,
                'timestep':np.array(t,dtype=np.float32)}
        predicted=session.run(None,inputs)[0]
        return np.clip(predicted[0,::-1].transpose(1,2,0)*255+.5,0,255).astype('uint8')
    return between


def smooth_path(p,m):
    key=','.join(e['id'] for e in m['edits'] if e['status']=='applied')
    digest=hashlib.sha256(key.encode()).hexdigest()[:12]
    return p/'exports'/f"{Path(m['name']).stem}-smooth-{digest}.mp4"


def midpoint_key(m):
    applied=index(m)
    prior={e['id']:e for e in m.get('history',[]) if 'start' in e}
    def identity(n,first):
        edit=applied.get(n)
        while edit and ('visualReview' in edit.get('checks',{}) or edit.get('method')=='Persistent mode · RIFE'):
            if any(x['frame']==n or (n==first and x['frame']==n+.5) for x in edit['checks']['changes']):
                break
            if 'priorIds' in edit:
                edit=next((prior[k] for k in edit['priorIds'] if k in prior and
                           prior[k]['start']<=n<=prior[k]['end']),None)
            else:
                edit=prior.get(edit.get('prior'))
        return edit['id'] if edit else 'base'
    return lambda i:f'{i}-{identity(i,i)}-{identity(i+1,i)}.png'


def render(p,m,model,cancel=lambda:False):
    source=source_path(m)
    dest=smooth_path(p,m)
    dest.parent.mkdir(exist_ok=True)
    comparison=dest.with_suffix('.compare.mp4')
    temp=dest.parent/(uuid4().hex+'.mp4')
    rate=str(Fraction(m['rate'])*2)
    holds=[]
    if not dest.exists():
        between=interpolator(model)
        cache=p/'midpoints'
        cache.mkdir(exist_ok=True)
        key=midpoint_key(m)
        aac=sp.check_output(['ffprobe','-v','error','-select_streams','a:0','-show_entries',
                            'stream=codec_name','-of','csv=p=0',str(source)]).strip()==b'aac'
        cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',
             f"{m['width']}x{m['height']}",'-framerate',rate,'-i','pipe:0','-i',str(source),
             '-map','0:v:0','-map','1:a:0?','-map_metadata','1','-c:v','libx264','-preset','fast',
             '-crf','14','-pix_fmt','yuv420p','-c:a','copy' if aac else 'aac','-movflags','+faststart',str(temp)]
        try:
            with sp.Popen(cmd,stdin=sp.PIPE) as ff:
                stream=frames(p,m)
                _,a=next(stream)
                for n,b in stream:
                    require(not cancel(),'Render cancelled.')
                    file=cache/key(n-1)
                    delta=cv.absdiff(cv.resize(a,(96,54)),cv.resize(b,(96,54))).mean()
                    if delta>42 or delta<.1:
                        mid=a
                        holds.append(n-1)
                    elif file.exists():
                        mid=cv.imread(str(file))
                        require(mid is not None and mid.shape==a.shape,'Damaged midpoint cache.')
                    else:
                        mid=between(a,b)
                        write_image(file,mid)
                    ff.stdin.write(a.tobytes())
                    ff.stdin.write(mid.tobytes())
                    a=b
                    if n%20==0:
                        print(f"Rendered {n}/{m['count']}",flush=True)
                ff.stdin.write(a.tobytes()*2)
                ff.stdin.close()
                require(ff.wait()==0,'Could not encode smooth render.')
            require(probe(temp)==(rate,2*m['count']),'Smooth timing mismatch.')
            report={k:m[k] for k in ('name','width','height','edits','revision')}
            report['visualHistory']=visual_history(m)
            report.update(rate=rate,count=m['count']*2,sourceRate=m['rate'],
                          frameNumbers='1-based source frames',method='RIFE 2x',holdsAfter=holds+[m['count']])
            dest.with_suffix('.json').write_text(json.dumps(report,indent=2))
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    if not comparison.exists():
        # Both panels on one decode clock. Original frames are held for two output ticks.
        width=min(960,m['width'])
        filters=(f'[0:v]fps={rate},scale={width}:-2[left];[1:v]scale={width}:-2[right];'
                 '[left][right]hstack=shortest=1:inputs=2[compare]')
        try:
            sp.run(['ffmpeg','-v','error','-nostdin','-i',str(p/'preview.mp4'),'-i',str(dest),
                    '-filter_complex',filters,'-map','[compare]','-map','1:a:0?','-c:a','copy',
                    '-c:v','libx264','-preset','veryfast','-crf','15','-g','24','-movflags','+faststart',
                    str(temp)],check=True)
            require(probe(temp)==(rate,m['count']*2),'Comparison timing mismatch.')
            temp.replace(comparison)
        finally:
            temp.unlink(missing_ok=True)
    return dest


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('project',type=Path)
    parser.add_argument('--model',type=Path,default=model_path())
    args=parser.parse_args()
    print(render(args.project,load(args.project),args.model))
