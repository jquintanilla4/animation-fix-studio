"""Check the ChatGPT package through its public command line, without network access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess as sp
import sys
import unittest
import cv2 as cv
import numpy as np

HELPER=Path(__file__).resolve().parents[1]/'plugins/animation-fix-chat/skills/repair-animation/scripts/repair.py'


class Studio(unittest.TestCase):
    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.p=Path(root.name)/'projects'/'clip'
        src=Path(root.name)/'input.mp4'
        frame=np.full((100,220,3),80,np.uint8)
        for x in (60,140):
            cv.ellipse(frame,(x,50),(20,10),0,0,360,(230,230,230),-1)
            cv.circle(frame,(x+2,50),8,(30,30,30),-1)
        sp.run(['ffmpeg','-v','error','-f','rawvideo','-s','220x100','-pix_fmt','bgr24',
                '-framerate','24','-i','pipe:0','-c:v','libx264','-pix_fmt','yuv420p',str(src)],
               input=frame.tobytes()*12,check=True)
        self.call('start',src)
        self.revision=self.state()['revision']

    def call(self,*args,error=None):
        result=sp.run([sys.executable,'-B',HELPER,self.p,*map(str,args)],capture_output=True,text=True)
        if error:
            self.assertNotEqual(result.returncode,0)
            self.assertIn(error,result.stderr)
        else:
            self.assertEqual(result.returncode,0,result.stderr)
        return result.stdout

    def state(self):
        return json.loads(self.call('state'))

    def test_chat_and_ui_share_range_guards(self):
        self.call('request',self.revision,'[[7,14]]','test',error='Invalid source range')
        self.call('request',self.revision,'[[9,11],[2,4],[3,5]]','Use my selection')
        active=self.state()
        self.assertEqual(active['ranges'],[[2,5],[9,11]])
        self.assertEqual(active['status'],'reviewing')
        self.call('request',self.revision,'[]','again',error='out of date')
        self.call('request',active['revision'],'[]','again',error='in progress')
        self.call('gaze',4,9,'screen-left','[]',error='Outside the current')
        self.call('finish')
        self.assertEqual(self.state()['changed_frames'],0)
        self.assertEqual(self.state()['status'],'exported')

    def test_chat_gaze_and_ui_undo(self):
        self.call('request',self.revision,'[]','Align the gaze on screen left.')
        self.assertEqual(self.state()['ranges'],[[1,12]])
        spans=[[[n,40,80,50,42,40,42,50,51,59,60,59,51,-6] for n in pair] for pair in [(2,4),(8,10)]]
        self.call('gaze',2,10,'screen-left',json.dumps(spans))
        log=json.loads((self.p/'changes.json').read_text())
        self.assertEqual([e['frame'] for e in log['edits']],[2,3,4,8,9,10])
        group=log['edits'][0]['group']
        self.call('finish',error='Finish candidate review')
        self.call('accept',group,'Matched on both sides of blink')
        self.call('finish')
        state=self.state()
        self.assertEqual(state['changed_frames'],6)
        self.assertEqual(state['last_edit'],group)
        self.call('undo',group,'--revision',self.revision,error='out of date')
        self.call('undo',group,'--revision',state['revision'])
        self.call('finish')
        self.assertEqual(self.state()['applied_frames'],0)
        self.assertEqual(self.state()['changed_frames'],0)
        self.assertIsNone(self.state()['last_edit'])
