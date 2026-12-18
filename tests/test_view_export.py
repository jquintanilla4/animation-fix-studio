"""The export button snapshots the right pane without applying its edits."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np
from test_studio import clip, audio_hash, studio
import review


class ViewExport(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=p=Path(tmp.name)/'project'
        self.source=Path(tmp.name)/'scene.mp4'
        clip(self.source)
        studio.scan(p,self.source)
        with studio.update(p) as m:
            m['edits']=[]
            studio.store_edit(p,m,3,[np.full((180,320,3),63,np.uint8)],status='applied',
                              issue='test',kind='Eyes',box=[0,0,320,180])
        self.m=studio.load(p)
        self.job='abcdef012345'
        self.rows=[]
        for turn,color in [(1,210),(2,30)]:
            folder=p/'runs'/self.job/'section-1'/f'pass-{turn}'/'comparison'/'trial'
            folder.mkdir(parents=True)
            studio.write_image(folder/'3.png',np.full((32,32,3),color,np.uint8))
            self.rows.append(dict(section=1,turn=turn,start=3,end=3,
                                  metrics={'track':{'3':{'box':[64,64,32,32]}}}))
        self.status=dict(job=self.job,initial=m['revision'],revision=m['revision'],mode='gaze',
                         adjustment={'dx':1},running=False,attempts=self.rows)
        self.audit=p/'runs'/(self.job+'.json')
        self.audit.write_text(json.dumps(self.status))

    def export(self,view,center,edge):
        path=review.export_view(self.p,self.m,self.status,view)
        self.assertEqual(studio.probe(path),studio.probe(self.source))
        self.assertEqual(audio_hash(path),audio_hash(self.source))
        img=list(studio.raw_frames(path))[2]
        self.assertAlmostEqual(float(img[80,80].mean()),center,delta=6)
        self.assertAlmostEqual(float(img[10,10].mean()),edge,delta=6)
        return path

    def test_selected_pass_is_separate_from_saved_and_original(self):
        before=(self.p/'project.json').read_bytes()
        original=review.export_view(self.p,self.m,self.status,'original')
        self.assertEqual(original.read_bytes(),self.source.read_bytes())
        saved=self.export('saved',63,63)
        content=saved.read_bytes()
        for turn,color in [(1,210),(2,30)]:
            path=self.export(f'gaze-preview/{self.job}/1/{turn}',color,63)
            self.assertIn('unapproved',path.name)
            self.assertEqual('requested' in path.name,turn==1)
            meta=json.loads(path.with_suffix('.json').read_text())
            self.assertFalse(meta['approved'])
            self.assertEqual(meta['turn'],turn)
        self.assertEqual(saved.read_bytes(),content)
        self.assertEqual((self.p/'project.json').read_bytes(),before)

    def test_published_live_pass_only(self):
        view=f'gaze-preview/{self.job}/1/1'
        self.status.update(running=True,section=1,start=3,end=3,
                           gazeRenders=[dict(self.rows[0],url=view)])
        self.audit.write_text(json.dumps(self.status))
        self.export(view,210,63)
        for bad in [view[:-1]+'2',view.replace(self.job,'abcdef000000'),'../project.json',None]:
            with self.assertRaises(ValueError):
                review.export_view(self.p,self.m,self.status,bad)
        self.status['revision']='stale'
        with self.assertRaises(ValueError):
            review.export_view(self.p,self.m,self.status,view)

    def test_pending_and_applied_only(self):
        self.m['edits'][0]['status']='pending'
        self.assertIn('unapproved',self.export('proposed',63,63).name)
        self.export('saved',125,125)
        self.assertEqual(self.m['edits'][0]['status'],'pending')
        with self.assertRaises(ValueError):
            review.export_view(self.p,self.m,self.status,'smooth')
