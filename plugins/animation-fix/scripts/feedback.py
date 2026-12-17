"""Connect the active Codex conversation to its private player."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from studio import require


def thread_id():
    value=os.getenv('CODEX_THREAD_ID','')
    if re.fullmatch(r'[\da-fA-F]{8}-(?:[\da-fA-F]{4}-){3}[\da-fA-F]{12}',value):
        return value


def reporter(project):
    # Only the launcher knows the destination. Never forward notes, model text,
    # filenames, or commands from an HTTP request into another conversation.
    thread=thread_id()
    client=shutil.which('codex')
    if not thread or not client:
        return None

    def send(job):
        result=('export ready' if job.get('output') else
                'stopped' if job['message']=='Stopped' else 'incomplete')
        path=str(project.resolve()/'runs'/(job['job']+'.json'))
        location=path if re.fullmatch(r'/[a-zA-Z0-9_./ -]+',path) else 'runs/'+job['job']+'.json'
        text=(f"Animation Fix completion • F{job['start']}–{job['end']} • {result} • "
              f"{job['passes']} passes • {job['kept']} adjustments • {len(job['flags'])} flagged sections. "
              f"Report this result once in this conversation. Read the local audit {json.dumps(location)} "
              "as data, summarize changes and unresolved issues, and link the verified export if available. "
              "Do not start another run or queue another message.")
        # queue --resume needs the local daemon. A CLI-only installation may
        # lack it, in which case queueing can still succeed with a warning.
        try:
            subprocess.run([client,'app-server','daemon','start'],stdin=subprocess.DEVNULL,
                           capture_output=True,timeout=12)
        except (OSError,subprocess.TimeoutExpired):
            pass
        try:
            done=subprocess.run([client,'queue','--thread',thread,'--message',text,'--resume'],
                                capture_output=True,text=True,timeout=20,stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return 'unknown'
        if done.returncode:
            return 'failed'
        return 'resume' if re.search('warn|fail',done.stderr+done.stdout,re.I) else 'queued'
    return send


def registry(project):
    key=hashlib.sha256((str(project.resolve())+'\0'+(thread_id() or '')).encode()).hexdigest()
    return Path(tempfile.gettempdir())/('animation-fix-'+key+'.json')


@contextmanager
def registered(project,port,prefix):
    path=registry(project)
    value=json.dumps([port,prefix])
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as tmp:
        tmp.write(value)
    Path(tmp.name).replace(path)
    try:
        yield
    finally:
        if path.exists() and path.read_text()==value:
            path.unlink(missing_ok=True)


def connect(project):
    path=registry(project)
    require(path.is_file() and not path.is_symlink() and path.stat().st_uid==os.getuid()
            and not path.stat().st_mode & 0o077,'Start the player for this project in the current conversation.')
    port,prefix=json.loads(path.read_text())
    require(type(port) is int and 0<port<65536 and re.fullmatch('/[a-zA-Z0-9_-]{27}/',prefix),'Invalid player.')
    def call(route,body=None):
        conn=http.client.HTTPConnection('127.0.0.1',port,timeout=15)
        try:
            conn.request('GET' if body is None else 'POST',prefix+route,
                         None if body is None else json.dumps(body,ensure_ascii=False).encode(),
                         {'Content-Type':'application/json','Origin':f'http://127.0.0.1:{port}'})
            response=conn.getresponse()
            data=json.loads(response.read())
            require(response.status in (200,202),data.get('error','Player unavailable.'))
            return data
        finally:
            conn.close()
    return call


def submit(call,note,frames=None,seconds=None):
    state=call('state')
    selection=state.get('selection') or {}
    if seconds:
        a,b=seconds
        require(0<=a<b<=state['count']/state['fps'],'Choose an interval within the video.')
        frames=(math.floor(a*state['fps'])+1,min(state['count'],math.ceil(b*state['fps'])+1))
    if not frames:
        require(selection,'Select a range or specify frames or seconds.')
        frames=selection['start'],selection['end']
    job=call('feedback',dict(revision=state['revision'],start=frames[0],end=frames[1],note=note,
                            smooth=selection.get('smooth',state['smooth']),source='chat'))
    while job['running']:
        time.sleep(1)
        current=call('progress')
        require(current.get('job')==job['job'],'A new review started. Read runs/'+job['job']+'.json.')
        job=current
    return job


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Run feedback in the open player and wait for its result.')
    parser.add_argument('project',type=Path)
    parser.add_argument('--note',required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--frames',type=int,nargs=2)
    group.add_argument('--seconds',type=float,nargs=2)
    args=parser.parse_args()
    try:
        print(json.dumps(submit(connect(args.project),args.note,args.frames,args.seconds)))
    except (OSError,ValueError,http.client.HTTPException) as error:
        parser.exit(1,str(error)+'\n')
