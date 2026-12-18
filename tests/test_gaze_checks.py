"""Concurrency, failure isolation, cancellation and project-scoped media evidence."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import astra
import gaze
from test_gaze import eyes, key, scene_reviews


class CheckTests(unittest.TestCase):
    def test_badges_rank_completed_motion_before_stills_without_approving(self):
        def render(turn,confidence,clean):
            scene=dict(decision='pass',confidence=confidence,flagged=[])
            verdict=dict(closeVideo=dict(decision='better',smooth=True,confidence=confidence,
                                         retry='stop',flagged=[]),fullVideo=scene,
                         frames=dict(decision='pass' if clean else 'fail',flagged=[] if clean else [52]),
                         fullFrames=dict(scene,confidence='high'))
            row=dict(verdict=verdict,numericChecksPassed=clean)
            return dict(turn=turn,evidence=gaze.review_evidence(row))
        motion=render(7,'high',False)
        stills=render(8,'medium',True)
        rows=gaze.picker_badges([motion,stills])
        self.assertEqual([(r['newest'],r['recommended']) for r in rows],[(False,True),(True,False)])
        self.assertFalse(rows[0]['evidence']['numeric'])
        self.assertNotIn('approval',rows[0])
        # Actual publication order wins even when pass numbers restart.
        rows=gaze.picker_badges([motion,stills,render(1,'high',True)])
        self.assertEqual([(r['newest'],r['recommended']) for r in rows],[(False,False),(False,False),(True,True)])
        self.assertNotIn('newest',motion)

    def test_no_recommendation_for_missing_failed_or_pending_evidence(self):
        self.assertIsNone(gaze.review_evidence(dict(error='missing video')))
        self.assertIsNone(gaze.review_evidence(dict(verdict={'frames':dict(decision='pass')})))
        rows=gaze.picker_badges([dict(turn=1,evidence=None),dict(turn=2)])
        self.assertFalse(any(r['recommended'] for r in rows))
        self.assertTrue(rows[-1]['newest'])
        self.assertEqual(gaze.picker_badges([]),[])

    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d=Path(folder.name)
        self.stop=Event()
        self.history=[]

    def test_real_comparison_overlaps_and_inherits_scoped_references(self):
        barrier=Barrier(4,timeout=4)
        seq={n:eyes(40) for n in range(1,6)}
        poses={3:np.array(key(3)[1:]+[0,62,50,8,135,50,8,0],float)}
        preview=self.d/'assets/references/1/preview.png'
        preview.parent.mkdir(parents=True)
        preview.write_bytes(b'fixture')
        calls={}
        def invoke(folder,images,prompt,fields,stop,movie=None):
            calls[folder.name]=tuple(astra._references.get())
            barrier.wait()
            if folder.name=='frames':
                return dict(checked=list(seq),decision='pass',flagged=[],reason='Clean')
            if folder.name=='comparison':
                return dict(decision='better',smooth=True,retry='stop',confidence='high',
                            flagged=[],reason='Clear',video=dict(samples=5,fps=24,first=1,last=5))
            return scene_reviews(seq)[int(folder.name=='full-video')]
        with astra.reference_material(self.d,dict(request=dict(references=['one']))), \
                patch.object(astra,'invoke',side_effect=invoke):
            verdict=gaze.compare(self.d/'comparison',seq,seq,poses,dict(target='screen-left'),
                                 '24','',self.stop,progress=self.history.append)
        self.assertEqual(astra._references.get(),())
        self.assertEqual(len(calls),4)
        self.assertTrue(all(v==(preview,) for v in calls.values()))
        self.assertEqual(verdict['decision'],'better')
        self.assertEqual(len(self.history),5)
        self.assertEqual([list(s.values()).count('passed') for s in self.history],list(range(5)))
        log=json.loads((self.d/'comparison/checks.json').read_text())
        self.assertEqual(set(log['checks']),set(gaze.CHECKS))
        self.assertTrue(all(c['result']['reason'] for c in log['checks'].values()))
        self.assertTrue(seq[1].flags.writeable)

    def test_broken_or_missing_check_joins_every_worker(self):
        barrier=Barrier(4,timeout=3)
        finished=[]
        def task(k):
            barrier.wait()
            if k=='frames':
                raise ValueError('Incomplete numbered frames')
            if k=='closeVideo':
                return None
            time.sleep(.05)
            finished.append(k)
            return dict(reason='Seen',decision='pass',flagged=[],confidence='high')
        jobs={k:lambda k=k:task(k) for k in gaze.CHECKS}
        with self.assertRaisesRegex(ValueError,'Incomplete numbered frames.*closeVideo'):
            gaze.run_checks(self.d,jobs,self.stop,self.history.append)
        self.assertEqual(set(finished),{'fullVideo','fullFrames'})
        self.assertEqual(list(self.history[-1].values()).count('failed'),2)
        self.assertEqual(len(json.loads((self.d/'checks.json').read_text())['checks']),4)
        with self.assertRaisesRegex(ValueError,'Missing gaze check'):
            gaze.run_checks(self.d,dict(frames=task),self.stop,None)

    def test_cancellation_during_all_four_workers(self):
        barrier=Barrier(4,timeout=3)
        cleanup=[]
        lock=Lock()
        def wait_for_stop(k):
            barrier.wait()
            if k=='frames':
                self.stop.set()
            self.stop.wait(1)
            with lock:cleanup.append(k)
            raise ValueError('Stopped')
        jobs={k:lambda k=k:wait_for_stop(k) for k in gaze.CHECKS}
        with self.assertRaisesRegex(ValueError,'Stopped'):
            gaze.run_checks(self.d,jobs,self.stop,self.history.append)
        self.assertEqual(set(cleanup),set(gaze.CHECKS))
        self.assertEqual(set(self.history[-1].values()),{'cancelled'})

    def test_frozen_views_preserve_original_array_ownership(self):
        seq={1:eyes(40)}
        locked=gaze.readonly(seq)
        with self.assertRaises(ValueError):locked[1][:]=0
        with self.assertRaises(TypeError):locked[2]=eyes(40)
        self.assertTrue(np.shares_memory(seq[1],locked[1]))
        self.assertTrue(seq[1].flags.writeable)
