"""Regression tests for native-rate compositing repairs."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import halo, sequence, persistent


def scene(n,spill=False):
    im=np.full((240,384,3),165,np.uint8)
    x=140+n*3
    if spill:
        cv.rectangle(im,(x-10,23),(x+72,205),(185,185,185),-1)
        im=cv.GaussianBlur(im,(17,17),4)
    cv.rectangle(im,(x,33),(x+62,195),(32,32,32),-1)
    return im


class HaloTests(unittest.TestCase):
    def setUp(self):
        self.src={i:scene(i) for i in range(1,10)}
        self.cut={i:scene(i,i in (3,4,5)) for i in self.src}

    def test_preserves_subject_floor_and_selection(self):
        selected=[(k,f) for k,f in self.src.items() if k>=4]
        out,rows=halo.clean(selected,self.cut,Event())
        self.assertEqual([r['frame'] for r in rows],[4,5])
        for row in rows:
            self.assertLess(row['after'],.35*row['before'])
            n=row['frame']
            self.assertTrue(np.array_equal(out[n][165:],self.cut[n][165:]))
            core=self.cut[n][:,:,0]==32
            self.assertTrue(np.array_equal(out[n][core],self.cut[n][core]))
        self.assertIs(out[3],self.cut[3])
        self.assertFalse(halo.clean(selected,out,Event())[1])

    def test_ambiguous_or_unchanged_background_and_cancel(self):
        for im in [scene(1),scene(2),cv.add(scene(1),15),np.full_like(scene(1),200)]:
            self.assertIsNone(halo.evidence(scene(1),im))
        stop=Event()
        stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):
            halo.clean(self.src.items(),self.cut,stop)

    def test_existing_cut_checked_despite_clean_motion_and_reject_on_uncertainty(self):
        plan=dict(action='clean',confidence='high',issue='Good motion',rebuild=[],box=[0,0,384,240])
        score=dict(score=1.,peak=1.,peakFrame=4)
        reports=[]
        with TemporaryDirectory() as folder, patch.object(sequence,'load',return_value=dict(revision='a')), \
                patch.object(sequence.astra,'timeline',return_value=self.cut), \
                patch.object(sequence,'frames',return_value=self.src.items()), \
                patch.object(sequence.recovery,'source_profile',return_value=None), \
                patch.object(sequence.recovery,'preservation',return_value=dict(safe=True)), \
                patch.object(sequence,'measures',return_value=score), \
                patch.object(sequence,'inspect',side_effect=[plan,dict(decision='uncertain',smooth=True,
                    confidence='low',reason='Check detail')]),patch.object(sequence,'commit') as commit:
            reason=sequence.run(Path(folder),dict(revision='a',edits=[dict(status='applied')]),1,9,
                                False,None,Event(),lambda **r:reports.append(r),'test',2,'')
            commit.assert_not_called()
        self.assertIn('Check detail',reason)
        row=persistent.observation(reports[-1]['record'])
        self.assertEqual(row['outcome'],'Rejected')
        self.assertEqual([item['frame'] for item in row['halo']],[3,4,5])

    def test_chat_accept_and_undo_restores_preferred_frames(self):
        script=Path('plugins/animation-fix-chat/skills/repair-animation/scripts/repair.py')
        with TemporaryDirectory() as folder:
            p=Path(folder)
            def call(*args):
                return subprocess.check_output([sys.executable,'-B',str(script),str(p),*args],text=True)
            writer=cv.VideoWriter(str(p/'source.mp4'),cv.VideoWriter_fourcc(*'mp4v'),24,(384,240))
            for f in self.src.values():writer.write(f)
            writer.release()
            cap=cv.VideoCapture(str(p/'source.mp4'))
            edits=[]
            for n in self.src:
                ok,f=cap.read()
                self.assertTrue(ok)
                if n!=4:continue
                f=cv.add(f,cv.subtract(self.cut[n],self.src[n]))
                self.assertTrue(cv.imwrite(str(p/'preferred.png'),f))
                edits.append(dict(id='preferred',status='accepted',frame=n))
            cap.release()
            log=p/'changes.json'
            log.write_text(json.dumps(dict(width=384,height=240,rate='24',count=9,edits=edits)))
            call('halo','1','9')
            m=json.loads(log.read_text())
            group=next(iter(m['haloChecks']))
            self.assertEqual(m['edits'][-1]['status'],'pending')
            call('accept',group,'Details retained')
            self.assertEqual(json.loads(log.read_text())['edits'][0]['status'],'replaced')
            call('undo',group)
            self.assertEqual(json.loads(log.read_text())['edits'][0]['status'],'accepted')

    def test_new_motion_candidate_is_cleaned_before_visual_comparison(self):
        plan=dict(action='smooth',confidence='high',issue='Jitter',rebuild=[],box=[0,0,384,240])
        verdict=dict(decision='better',confidence='high',smooth=True,reason='Smooth')
        reports=[]
        with TemporaryDirectory() as folder, patch.object(sequence,'load',return_value=dict(revision='a')), \
                patch.object(sequence.astra,'timeline',return_value=self.src), \
                patch.object(sequence.tempo,'detect',return_value=None), \
                patch.object(sequence,'candidate',return_value=self.cut), \
                patch.object(sequence,'measures',side_effect=[dict(score=1.,peak=1.,peakFrame=4),
                                                             dict(score=.9,peak=1.,peakFrame=4)]), \
                patch.object(sequence,'inspect',side_effect=[plan,verdict,dict(plan,action='clean')]) as inspect, \
                patch.object(sequence,'commit',return_value=(dict(revision='b'),'test',3)) as save:
            sequence.run(Path(folder),dict(revision='a'),1,9,False,None,Event(),
                         lambda **r:reports.append(r),'test',1,'')
            save.assert_called_once()
            comparison=inspect.call_args_list[1].args
            self.assertEqual(comparison[-1]['halo'],[3,4,5])
            self.assertIs(save.call_args.args[5],comparison[-2])
            self.assertFalse(np.array_equal(comparison[-2][4],self.cut[4]))
            row=persistent.observation(reports[-1]['record'])
            self.assertEqual(row['outcome'],'Applied')
            self.assertEqual([e['frame'] for e in row['halo']],[3,4,5])
