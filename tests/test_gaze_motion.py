"""The reviewer cannot approve motion which the rendered evidence contradicts."""
from pathlib import Path
import os
import sys
import unittest
import tempfile
import json

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import gaze
import gaze_motion as motion
import review


def performance(count=9, movement=False):
    seq, poses = {}, {}
    canvas=np.random.default_rng(4).integers(54,140,(164,340,3),dtype=np.uint8)
    canvas=cv.GaussianBlur(canvas,(3,3),.5)
    for n in range(1,count+1):
        frame=canvas.copy()
        for x in (88,236):
            cv.ellipse(frame,(x,80),(40,26),0,0,360,(205,205,205),-1)
            cv.circle(frame,(x-5,80),18,(40,32,28),-1)
            cv.circle(frame,(x-5,80),11,(12,12,12),-1)
            cv.circle(frame,(x,76),2,(201,201,201),-1)
        p=np.array([196,276,80,58,54,58,80,80,102,106,102,80,
                    6,0,231,80,18,83,80,18,0],float)
        if movement:
            matrix=cv.getRotationMatrix2D((162,80),n*.75,1+n*.004)
            matrix[:,2]+=[n*2,n]
            frame=cv.warpAffine(frame,matrix,(340,164))
            for j in (14,17):
                p[j:j+2]=matrix @ np.r_[p[j:j+2],1]
                p[j+2]*=1+n*.004
            p[:2]+=p[14]-231
            p[2:12]+=p[15]-80
        seq[n]=frame
        poses[n]=p
    return seq,poses,dict(spans=[[[n,*p] for n,p in poses.items()]])


def render(seq,poses):
    return {n:gaze.render(seq[n],p,coherent=True)[0] for n,p in poses.items()}


class MotionTests(unittest.TestCase):
    def test_second_nudge_uses_previous_entry_progress_and_stays_flat_on_hold(self):
        seq,poses,plan=performance()
        holds=motion.solve(seq,poses,plan)
        resolved=[[n,*pose] for n,pose in poses.items()]
        holds[0].update(directedDx=4.,transitions={1:[],2:[],3:[],4:[]})
        for n,p in poses.items():
            p[12]+=min(4,n-1)+3
        motion.redirect(seq,poses,holds,3,resolved)
        self.assertEqual(holds[0]['directedDx'],7.)
        for n,p in poses.items():
            self.assertAlmostEqual(p[12],6+7*min(1,(n-1)/4))
            self.assertEqual(p[13],0)

    def test_directed_hold_survives_refit_and_preserves_glance_height(self):
        seq,poses,plan=performance()
        holds=motion.solve(seq,poses,plan)
        for p in poses.values():
            p[12]+=4
        motion.redirect(seq,poses,holds,4)
        self.assertTrue(all(p[12]==10 for p in poses.values()))
        poses[5][12]=8
        fixed,_=motion.refine(poses,holds,dict(issues={5:['Added relative velocity']}))
        self.assertAlmostEqual(fixed[5][12],10)
        self.assertTrue(all(p[13]==0 for p in fixed.values()))

    def test_tracking_noise_and_isolated_bad_center_on_hold(self):
        seq,poses,plan=performance()
        for n,p in poses.items():
            p[12]+=(-1)**n
        poses[5][14]+=7
        holds=motion.solve(seq,poses,plan)
        self.assertEqual(len(holds),1)
        self.assertAlmostEqual(poses[5][14],231,delta=.4)
        self.assertLess(np.ptp([p[12] for p in poses.values()]),.1)
        self.assertTrue(motion.audit(seq,render(seq,poses),poses,holds)['passed'])

    def test_rolling_scaling_head_preserves_one_local_rotation(self):
        seq,poses,plan=performance(movement=True)
        holds=motion.solve(seq,poses,plan)
        self.assertEqual(holds[0]['frames'],list(poses))
        self.assertGreater(poses[1][13]-poses[9][13],.45)
        self.assertGreater(poses[9][12],poses[1][12])
        for n,matrix in zip(poses,holds[0]['transforms']):
            local=np.linalg.solve(np.array(matrix)[:,:2],poses[n][12:14])
            np.testing.assert_allclose(local,holds[0]['local'],atol=.001)

    def test_guides_closure_and_partial_blinks_split_fixations(self):
        for kind in ('partial','guide','closed'):
            seq,poses,plan=performance()
            for n in range(6,10):
                poses[n][12]=3
            if kind=='partial':
                poses[5][9]=poses[5][4]+6
            elif kind=='guide':
                poses[5][12]=0
            else:
                del poses[5]
                plan['spans']=[plan['spans'][0][:4],plan['spans'][0][5:]]
            holds=motion.solve(seq,poses,plan)
            self.assertEqual([h['frames'] for h in holds],[[1,2,3,4],[6,7,8,9]])
            self.assertAlmostEqual(poses[4][12],6)
            self.assertAlmostEqual(poses[6][12],3)

    def test_rapid_glance_keeps_its_key(self):
        seq,poses,plan=performance()
        for n in range(5,10):
            for x in (88,236):
                cv.circle(seq[n],(x-5,80),20,(205,205,205),-1)
                cv.circle(seq[n],(x+6,80),18,(40,32,28),-1)
                cv.circle(seq[n],(x+6,80),11,(12,12,12),-1)
                cv.circle(seq[n],(x+11,76),2,(201,201,201),-1)
            poses[n][[14,17]]+=11
            poses[n][12]=3
        holds=motion.solve(seq,poses,plan)
        self.assertEqual([h['frames'] for h in holds],[[1,2,3,4],[5,6,7,8,9]])
        self.assertAlmostEqual(poses[5][14]-poses[4][14],11)

    def test_rendered_jitter_shape_highlight_and_spill_veto(self):
        seq,poses,plan=performance()
        holds=motion.solve(seq,poses,plan)
        for fault in ('reversal','glint','shape','protected'):
            revised=render(seq,poses)
            if fault=='reversal':
                wrong=poses[4].copy()
                wrong[12]+=1
                revised[4]=gaze.render(seq[4],wrong)[0]
            elif fault=='glint':
                cv.circle(revised[4],(242,76),2,(50,50,50),-1)
            elif fault=='shape':
                cv.circle(revised[4],(237,80),14,(120,120,120),-1)
            else:
                revised[4][80,85]=0
            result=motion.audit(seq,revised,poses,holds)
            self.assertIn(4,result['issues'],fault)
            if fault=='reversal':
                self.assertIn('Unwanted acceleration or reversal',result['issues'][4])

    def test_rejected_trial_survives_incomplete_movie_review(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            job='123456789abc'
            d=p/'runs'/job/'section-1/pass-1/comparison/trial'
            d.mkdir(parents=True)
            m=dict(revision='a'*32,width=100,height=100)
            status=dict(job=job,running=False,revision=m['revision'])
            record=dict(section=1,turn=1,start=4,end=4,metrics=dict(track={'4':dict(box=[10,20,30,40])}))
            (p/'runs'/(job+'.json')).write_text(json.dumps(dict(status,initial=m['revision'],attempts=[record])))
            cv.imwrite(str(d/'4.png'),np.full((40,30,3),120,np.uint8))
            row,path=next(iter(review.gaze_trials(p,m,status).values()))
            self.assertEqual(review.trial_crops(m,row,path)[4][:2],[10,20])

    def test_two_key_wobble_rejected_even_if_glints_survive(self):
        seq,poses,plan=performance(2)
        poses[2][12]+=2
        result=motion.audit(seq,render(seq,poses),poses,motion.solve(seq,poses,plan))
        self.assertIn('Glance timing',result['issues'][2])

    def test_local_refit_keeps_every_other_render(self):
        seq,poses,plan=performance()
        holds=motion.solve(seq,poses,plan)
        poses[5][12]+=1
        revised=render(seq,poses)
        evidence=motion.audit(seq,revised,poses,holds)
        self.assertFalse(evidence['passed'])
        fixed,change=motion.refine(poses,holds,evidence)
        self.assertEqual([row[0] for row in change['offsets']],[5])
        final=render(seq,fixed)
        self.assertTrue(motion.audit(seq,final,fixed,holds)['passed'])
        self.assertEqual([n for n in final if not np.array_equal(revised[n],final[n])],[5])

    def test_resumed_hold_changes_only_flagged_frames(self):
        seq,poses,plan=performance()
        for n,p in poses.items():
            p[12]=5 if n%2 else 7
        before=render(seq,poses)
        changes=gaze.steady_holds(seq,poses,plan['spans'],editable=[5])
        self.assertEqual(changes[0]['frames'],[5])
        after=render(seq,poses)
        self.assertEqual([n for n in seq if not np.array_equal(before[n],after[n])],[5])

    def test_partial_occlusion_does_not_excuse_unrelated_changes(self):
        seq,poses,plan=performance(4)
        poses[3][9]=poses[3][4]+8
        revised=render(seq,poses)
        revised[3][80,88]=0
        result=motion.audit(seq,revised,poses,[])
        self.assertIn('Protected pixels or reference eye',result['issues'][3])
        self.assertIs(json.loads(json.dumps(result))['frames']['3']['occluded'], True)

    def test_shift_cannot_erase_entry_or_reverse_exit(self):
        seq,poses,plan=performance(7)
        for n in (1,7):
            for x in (88,236):
                cv.circle(seq[n],(x-5,80),20,(205,205,205),-1)
                cv.circle(seq[n],(x+3,80),18,(40,32,28),-1)
                cv.circle(seq[n],(x+3,80),11,(12,12,12),-1)
                cv.circle(seq[n],(x+8,76),2,(201,201,201),-1)
            del poses[n]
        plan['spans'][0]=plan['spans'][0][1:-1]
        for p in poses.values():
            p[12]=9
        holds=motion.solve(seq,poses,plan)
        self.assertEqual(set(holds[0]['transitions']),{2,6})
        self.assertLess(poses[2][12],8)
        self.assertLess(poses[6][12],8)
        self.assertAlmostEqual(poses[4][12],9)
        self.assertIn(holds[0]['exposed']['frame'],(1,7))
        for p in poses.values():
            p[12]+=4
            p[13]=1
        motion.redirect(seq,poses,holds,4)
        self.assertTrue(all(p[13]==1 for p in poses.values()))
        self.assertLess(poses[2][12],8)
        self.assertLess(poses[6][12],8)
        self.assertAlmostEqual(poses[4][12],13)
