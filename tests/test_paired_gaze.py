"""Exercise real paired iris sampling and approval with offline model responses."""
import json
from concurrent.futures import ThreadPoolExecutor
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import astra
import gaze
import paired_gaze as pair
import passes
import studio


def exposure(n=3,dx=3,height=24,offset=0):
    im=np.full((100,240,3),95,np.uint8)
    row=[n,dx,0]
    for x in (70+offset,160+offset):
        top,bottom=50-height//2,50+height//2
        im[top+1:bottom,x-21:x+22]=215
        eye=im.copy()
        cv.ellipse(eye,(x,50),(9,10),0,0,360,(30,42,64),-1)
        cv.circle(eye,(x,50),5,(14,14,14),-1)
        cv.circle(eye,(x+3,47),1,(170,170,170),-1)
        im[top+1:bottom]=eye[top+1:bottom]
        im[[top,bottom],x-22:x+23]=22
        row.extend([x-22,x+22,*([top]*5),*([bottom]*5),x,50,18,20])
    return im,row


def plan(**kw):
    return dict(dict(action='gaze',issue='Looking at camera',confidence='high',target='both',
                     aim='right',goal='Other character on the right',roundIrises=True,box=[0,0,240,100]),**kw)


def setup(seq,spans,**kw):
    p=plan(**kw)
    p.update(pair.landmarks(spans,p['box'],p))
    return pair.prepare(seq,min(seq),max(seq),json.loads(json.dumps(p)),Event())


class PairedGazeTests(unittest.TestCase):
    def setUp(self):
        # These legacy CLI fixtures are ordered transcripts. The separate
        # barrier tests exercise real four-way concurrency and error handling.
        self.enterContext(patch.object(gaze,'ThreadPoolExecutor',
                                       side_effect=lambda **kw:ThreadPoolExecutor(max_workers=1)))

    def test_remeasure_invalid_pair_together_without_crossing_a_gap(self):
        seq = {n:exposure(n)[0] for n in range(1,6)}
        spans = [[exposure(n)[1] for n in (1,2)],[exposure(4)[1]]]
        spans[0][1][26:31] = [0]*5
        replies = [plan(),dict(spans=spans),dict(key=exposure(2)[1],reliable=True)]
        with TemporaryDirectory() as tmp, patch.object(astra,'invoke',side_effect=replies):
            result = gaze.locate(Path(tmp),seq,1,4,'24','Fix both eyes',Event())
            self.assertEqual(result['landmarkRecovery']['frame'],2)
            left,right,_,_ = pair.prepare(seq,1,4,result,Event())
            self.assertEqual(list(left),[1,2,4])
            self.assertEqual(list(right),[1,2,4])
            self.assertEqual(left[2][12],right[2][12])

    def test_automatic_feedback_routing(self):
        m=dict(count=8,revision='x')
        for note in ('Looking at the camera instead of the other character','She looks into the lens',
                     'Move both eyes together','Rotate both irises to frame right','Keep the irises round',
                     'Both pupils look oval', 'Shift her eyes three pixels'):
            self.assertEqual(passes.request_pass(m,dict(note=note,start=1,end=6))['mode'],'gaze',note)
        for note in ('Move the camera','Round the sleeve','Rotate both shoulders'):
            self.assertEqual(passes.request_pass(m,dict(note=note,start=1,end=6))['mode'],'sequence')

    def test_bidirectional_round_and_shift_and_shape_only(self):
        for dx in (-3,0,3):
            im,row=exposure(dx=dx)
            a,b,scales,_=setup({3:im},[[row]],aim={-3:'left',0:'shape',3:'right'}[dx])
            z,metrics=pair.render(im,(a[3],b[3]),scales[3],1.,[None,None])
            outside=np.ones(im.shape[:2],bool)
            for center,side in [(70,'screen-left'),(160,'screen-right')]:
                outside[39:62,center-21:center+22]=False
                self.assertEqual(metrics[side]['center'],[center+dx,50])
                self.assertAlmostEqual(metrics[side]['scaleX'],10/9,places=3)
                # Verify the pixels, not just the recorded transform.
                yy,xx=np.where(z[39:62,center-20:center+21,0]<90)
                self.assertAlmostEqual(xx.mean(),20+dx,delta=.3)
                self.assertLessEqual(abs(np.ptp(xx)-np.ptp(yy)),1)
                self.assertGreater(z[47,center+dx+3,0],128)
            self.assertTrue(np.array_equal(z[outside],im[outside]))

    def test_independent_axes_and_partial_blink(self):
        im,row=exposure(3)
        slit,k=exposure(4,height=6)
        row[-1]=18
        k[-1]=k[18]=15
        a,b,scales,donors=setup({3:im,4:slit},[[row,k]])
        self.assertEqual(scales[4],scales[3])
        self.assertEqual(scales[4],[10/9,1])
        z,log=pair.render(slit,(a[4],b[4]),scales[4],1.,[d.get(4) for d in donors])
        for name in ('screen-left','screen-right'):
            self.assertIn('blink',log[name])
        self.assertTrue(np.array_equal(z[:48],slit[:48]))
        self.assertTrue(np.array_equal(z[53:],slit[53:]))

    def test_no_unintended_pair_or_invalid_geometry(self):
        with self.assertRaisesRegex(ValueError,'two-eye request'):
            pair.check_single_request('Move both eyes toward the other character')
        for note in ('Keep the screen-right eye fixed','Only move the left eye',
                     'Do not touch her right iris','Keep the other eye still'):
            with self.assertRaisesRegex(ValueError,'fixed eye'):pair.validate_goal(plan(),note)
        for info in (plan(aim='unknown'),plan(goal='')):
            with self.assertRaises(ValueError):pair.validate_goal(info,'Match eye contact')
        im,row=exposure()
        with self.assertRaisesRegex(ValueError,'consecutive'):
            setup({3:im,4:im,5:im},[[row,exposure(5)[1]]])
        bad=row.copy()
        bad[19]=70
        for k in (bad,row[:-1],[3,-3,*row[2:]],exposure(height=0)[1]):
            with self.assertRaises(ValueError):setup({3:im},[[k]])
        a,b,scales,_=setup({3:im},[[row]],roundIrises=False)
        self.assertEqual(scales[3],[1.,1.])
        with self.assertRaises(ValueError):pair.render(im,(a[3],b[3]),scales[3],3,[None,None])

    def test_paired_shift_tracks_head_and_preserves_a_glance_away(self):
        keys=[]
        seq={}
        for n in (1,2,3,4):
            seq[n],row=exposure(n,dx=2 if n<4 else 0,offset=n)
            keys.append(row)
        a,b,scales,_=setup(seq,[keys],roundIrises=False)
        for n in seq:
            z,metrics=pair.render(seq[n],(a[n],b[n]),scales[n],1.,[None,None])
            self.assertEqual(metrics['screen-right']['center'][0]-metrics['screen-left']['center'][0],90)
            self.assertEqual(np.array_equal(seq[n],z),n==4)

    def test_pair_review_commit_and_veto(self):
        for fail in ('shape','frames','motion',None):
            with self.subTest(fail=fail), TemporaryDirectory() as folder:
                p=Path(folder)
                seq={n:exposure(n)[0] for n in range(1,8)}
                keys=[[exposure(n)[1] for n in part] for part in ((2,3),(5,6))]
                m=dict(width=240,height=100,count=7,fps=24,rate='24',edits=[],history=[])
                studio.save(p,m)
                ok=dict(decision='pass',reason='Aligned',flagged=[],confidence='high',direction='unclear')
                video=dict(first=1,last=7,fps=24,samples=7)
                replies=[plan(),dict(spans=keys),
                         dict(checked=list(seq),decision='pass',reason='Edges good',flagged=[],roundIrises=fail!='shape'),
                         dict(decision='better',reason='Together',smooth=True,retry='stop',confidence='high',video=video),
                         dict(ok,checked=list(seq),onTarget=fail!='frames'),
                         dict(ok,video=video,onTarget=fail!='motion')]
                with patch.object(astra,'invoke',side_effect=replies) as invoke, \
                     patch.object(astra,'timeline',return_value=seq), \
                     patch('sequence.frames',return_value=[(n,seq[n]) for n in range(2,7)]):
                    gaze.run(p,m,2,6,False,None,Event(),lambda **kw:None,'test',1,'Move both eyes')
                calls=invoke.call_args_list
                self.assertIn('both',calls[0].args[3]['target'])
                self.assertIn('BOTH',calls[1].args[2])
                self.assertIn('Other character on the right',calls[5].args[2])
                edits=studio.load(p)['edits']
                if fail:
                    self.assertEqual(edits,[])
                    continue
                self.assertEqual(len(edits),1)
                edit=edits[0]
                self.assertEqual(edit['checks']['changes'],[dict(frame=n) for n in [2,3,5,6]])
                self.assertTrue(np.array_equal(cv.imread(str(studio.path_for(p,edit,4))),seq[4]))
                for name in ('screen-left','screen-right'):
                    self.assertEqual(edit['checks']['metrics']['track']['2'][name]['dx'],3)
