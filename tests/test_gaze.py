"""Exercise the tracked gaze workflow offline with synthetic eyes and scripted verdicts."""
from pathlib import Path
import os
import json
from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Event, Lock
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import astra
import gaze
import passes
import persistent
import trial_feedback
import studio


def key(n, x=40, dx=-6):
    return [n,x,x+40,50,42,40,42,50,51,59,60,59,51,dx]


def eyes(x):
    im = np.full((100,220,3),80,np.uint8)
    for center in (x+20, x+100):
        cv.ellipse(im,(center,50),(20,10),0,0,360,(235,235,235),-1)
        cv.circle(im,(center+(2 if center==x+20 else -5),50),8,(30,30,30),-1)
        cv.circle(im,(center,48),2,(165,165,165),-1)
    return im


def scene_reviews(seq):
    ok=dict(decision='pass',confidence='high',flagged=[],reason='Same target',direction='unclear')
    return [dict(ok,checked=list(seq)),
            dict(ok,video=dict(samples=len(seq),fps=24,first=min(seq),last=max(seq)))]


class GazeTests(unittest.TestCase):
    def setUp(self):
        # These legacy CLI fixtures are ordered transcripts. The separate
        # barrier tests exercise real four-way concurrency and error handling.
        self.enterContext(patch.object(gaze,'ThreadPoolExecutor',
                                       side_effect=lambda **kw:ThreadPoolExecutor(max_workers=1)))

    def test_trial_relative_request_validates_scope_before_routing(self):
        m=dict(width=1280,count=77,revision='a'*32)
        a=dict(job='abcdef987654',turn=1,target='screen-right',dx=4.5)
        data=dict(note='Still too far toward frame left',start=10,end=20,adjustment=a)
        self.assertEqual(passes.request_pass(m,data)['mode'],'gaze')
        for bad in (dict(target='both'),dict(job='../other'),dict(dx=0),dict(turn=0),dict(dx=float('nan'))):
            with self.assertRaises(ValueError):
                passes.request_pass(m,dict(data,adjustment=dict(a,**bad)))
        with self.assertRaises(ValueError):
            passes.request_pass(m,dict(data,smooth=True))

    def test_scene_detail_needs_unflagged_alignment_and_high_motion_confidence(self):
        still,movie=scene_reviews({1:0,2:1})
        still['confidence']='medium'
        verdict=dict(frames=dict(decision='pass',flagged=[]),fullFrames=still,fullVideo=movie,
                     closeVideo=dict(decision='better',confidence='high',smooth=True,retry='stop'))
        self.assertTrue(gaze.needs_scene_detail(verdict))
        for key,change in [('fullVideo',dict(flagged=[2])),('fullFrames',dict(decision='fail')),
                           ('closeVideo',dict(confidence='medium')),('frames',dict(decision='uncertain'))]:
            self.assertFalse(gaze.needs_scene_detail({**verdict,key:{**verdict[key],**change}}))

    def test_persistent_refinement_locks_clean_frames_even_across_three_trials(self):
        for outcome in ('pass','repeat','unlocalized','stop'):
            with self.subTest(outcome=outcome), TemporaryDirectory() as tmp:
                p=Path(tmp)
                seq={n:eyes(40) for n in range(1,7)}
                m=dict(width=220,height=100,count=6,fps=24,rate='24',edits=[],history=[])
                studio.save(p,m)
                plan=dict(action='gaze',box=[0,0,200,95],confidence='high',target='screen-left',
                          issue='Crossed',spans=[[key(n)+[0,62,50,8,135,50,8,0] for n in range(2,6)]])
                def checks(motion=(),scene=()):
                    full=scene_reviews(seq)
                    if scene:
                        full[0].update(decision='fail',flagged=list(scene),direction='left')
                    return [dict(checked=list(seq),decision='pass',flagged=[],reason='Edges clean'),
                            dict(video=dict(samples=6,fps=24),decision='worse' if motion else 'better',
                                 smooth=not motion,confidence='high',reason='Timing',flagged=list(motion),
                                 retry='smaller' if motion else 'stop'),*full]
                replies=checks(motion=[1,2])
                if outcome=='unlocalized':
                    replies[1]['flagged']=[]
                replies += [dict(offsets=[[2,-4,0]],softenFrames=[2],reason='Earlier onset'),
                            *checks(scene=[2] if outcome=='repeat' else [5,6]),
                            dict(offsets=[[2,-6,0]] if outcome=='repeat' else [[5,-8,0]],
                                 softenFrames=[],reason='Landing'),*checks()]
                records=[]
                rendered=[]
                progress=[]
                published=[]
                stop=Event()
                def report(record=None,**kw):
                    if 'gazeRenders' in kw:
                        published.append(kw['gazeRenders'])
                    if 'gazeChecks' in kw:
                        progress.append(kw['gazeChecks'])
                    if record:
                        records.append(record)
                        if outcome=='stop':stop.set()
                compare=gaze.compare
                def capture(directory,source,revised,*args,**kw):
                    # Every crop is independently playable before a reviewer
                    # starts, with no early decision or mutation of prior lists.
                    self.assertEqual([len(items) for items in published],list(range(1,len(rendered)+2)))
                    self.assertEqual(len(records),len(rendered))
                    for n,entry in published[-1][-1]['metrics']['track'].items():
                        x,y,w,h=entry['box']
                        self.assertTrue(np.array_equal(cv.imread(str(directory/'trial'/f'{n}.png')),
                                                       revised[int(n)][y:y+h,x:x+w]))
                    rendered.append({n:f.copy() for n,f in revised.items()})
                    return compare(directory,source,revised,*args,**kw)
                with patch.object(gaze,'locate',return_value=plan),patch.object(astra,'timeline',return_value=seq), \
                        patch.object(astra,'invoke',side_effect=replies) as calls, \
                        patch.object(gaze,'compare',side_effect=capture), \
                        patch('sequence.frames',return_value=[(n,seq[n]) for n in range(2,6)]):
                    def run():
                        return gaze.run(p,m,2,5,False,None,stop,report,'test',8,'Align')
                    if outcome=='stop':
                        with self.assertRaisesRegex(ValueError,'Stopped'):run()
                        self.assertEqual(calls.call_count,4)
                        continue
                    result=run()
                if outcome!='pass':
                    self.assertIn('Needs visual input',result)
                    self.assertEqual(len(rendered),2 if outcome=='repeat' else 1)
                    if outcome=='repeat':
                        self.assertEqual(progress[-1],dict(frames='passed',closeVideo='passed',
                                                           fullFrames='flagged',fullVideo='passed'))
                    self.assertFalse(studio.load(p)['edits'])
                    continue
                self.assertEqual(len(rendered),3)
                self.assertEqual(len(studio.load(p)['edits']),1)
                for i,frame in [(1,2),(2,5)]:
                    self.assertEqual(records[i]['plan']['parentPass'],i)
                    self.assertEqual(records[i]['plan']['refinement']['frames'],[frame])
                    self.assertEqual([n for n in seq if not np.array_equal(rendered[i-1][n],rendered[i][n])],[frame])
                self.assertEqual(records[2]['plan']['refinement']['softened'],[2])
                self.assertEqual(records[1]['metrics']['track']['5']['dx'],-6)

    def test_live_preview_requires_publication_and_current_job_and_revision(self):
        import review
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            job='abcdef012345'
            revision='b'*32
            m=dict(width=220,height=100,revision=revision)
            folder=p/'runs'/job/'section-1/pass-1/comparison/trial'
            folder.mkdir(parents=True)
            status=dict(running=True,mode='gaze',job=job,revision=revision,section=1,start=2,end=4)
            (p/'runs'/(job+'.json')).write_text(json.dumps(dict(status,initial=revision,attempts=[])))
            url=f'gaze-preview/{job}/1/1'
            row=dict(section=1,turn=1,url=url,start=2,end=4,
                     metrics=dict(track={str(n):dict(box=[40,30,40,30]) for n in (2,3,4)}))
            for n in (2,3,4):
                cv.imwrite(str(folder/f'{n}.png'),eyes(40)[30:60,40:80])
            self.assertFalse(review.gaze_trials(p,m,status))
            status['gazeRenders']=[row]
            with patch.object(cv,'imencode',side_effect=AssertionError('Re-encoded saved PNG')):
                self.assertEqual(len(review.trial_crops(m,*review.gaze_trials(p,m,status)[url])),3)
            for change in (dict(section=2),dict(kept=1),dict(revision='c'*32),dict(job='000000000000'),
                           dict(gazeRenders=[dict(row,url=url+'0')]),dict(running=False)):
                self.assertFalse(review.gaze_trials(p,m,dict(status,**change)))
            (folder/'3.png').unlink()
            with self.assertRaisesRegex(ValueError,'Missing or invalid'):
                review.trial_crops(m,*review.gaze_trials(p,m,status)[url])

    def test_trial_player_scopes_rejected_gaze_to_current_revision(self):
        import review, motion
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            m=dict(width=220,height=100,revision='a'*32)
            job='abcdef012345'
            d=p/'runs'/job/'section-1/pass-3/comparison/full-video'
            motion.clip(d,{n:eyes(40) for n in (9,10,11)},'24')
            row=dict(section=1,turn=3,start=10,end=10,metrics=dict(track={'10':dict(box=[40,30,40,30])}),
                     verdict=dict(fullVideo=dict(video=dict(first=9,last=11,samples=3))))
            status=dict(job=job,revision=m['revision'],running=False)
            (p/'runs'/(job+'.json')).write_text(json.dumps(dict(status,initial=m['revision'],attempts=[row])))
            trials=review.gaze_trials(p,m,status)
            self.assertEqual(list(trials),[f'gaze-preview/{job}/1/3'])
            crops=review.trial_crops(m,*next(iter(trials.values())))
            self.assertEqual(list(crops),[10])
            self.assertEqual(crops[10][:2],[40,30])
            for change in (dict(running=True),dict(revision='b'*32),dict(kept=1),dict(job='../bad')):
                self.assertFalse(review.gaze_trials(p,m,dict(status,**change)))

    def test_residual_correction_requires_outward_request_and_open_moving_iris(self):
        for side,aim,direction in [('screen-left','left',-1),('screen-right','right',1)]:
            pose=np.array(key(1,dx=direction*3)[1:]+[0,60-direction*9,50,12,60-direction*80,50,12,0],float)
            poses={n:pose.copy() for n in range(1,5)}
            poses[2][12]=0
            poses[3][7:12]=poses[3][2:7]+2
            poses[4][20]=1
            self.assertFalse(gaze.residual_crossing(poses,dict(target=side,aim='unknown')))
            moves=gaze.residual_crossing(poses,dict(target=side,aim=aim))
            self.assertEqual(list(moves),['1'])
            self.assertGreater(poses[1][12]*direction,3)
            self.assertLessEqual(poses[1][12]*direction,6.2)
            self.assertEqual(poses[2][12],0)

    def test_oblique_lower_lid_contact_has_no_bright_seam(self):
        frame=np.full((140,420,3),32,np.uint8)
        frame[40:80,50:150]=160
        cv.circle(frame,(90,68),20,(16,16,16),-1)
        frame[80:,:]=32
        # The last two light rows extend below the straight landmark chord.
        frame[78:80,111:128]=105
        pose=np.array([50,150,*([39]*5),*([77]*5),16,0,90,68,20,240,68,20,0],float)
        result,_=gaze.render(frame,pose)
        self.assertLess(result[78,115,0],45)
        self.assertTrue(np.array_equal(result[80:],frame[80:]))

    def test_large_iris_preserves_glint_lids_and_fixed_eye_in_both_directions(self):
        for direction in (-1,1):
            frame = np.full((130,360,3),65,np.uint8)
            tx = 90-15*direction
            frame[37:78,51:130] = [148,150,157]
            cv.circle(frame,(tx,60),16,(18,21,24),-1)
            cv.circle(frame,(tx+5,55),2,(211,217,223),-1)
            cv.circle(frame,(220,60),16,(24,22,24),-1)
            pose = np.array([50,130,*([36]*5),*([78]*5),15*direction,0,
                             tx,60,16,220,60,16,0],float)
            for refine in (False,True,'lid'):
                moved,stats = gaze.render(frame,pose,refine=refine)
                self.assertIn('composite',stats)
                self.assertTrue(np.array_equal(moved[55,95],frame[55,tx+5]))
                self.assertTrue(np.array_equal(moved[:,131:],frame[:,131:]))
                self.assertTrue(np.array_equal(moved[:37],frame[:37]))
                self.assertTrue(np.array_equal(moved[78:],frame[78:]))
                self.assertGreater(moved[60,90-24*direction,0],90)
                self.assertLess(moved[60,90+12*direction,0],50)

    def test_edge_recovery_requires_same_cut_note_track_and_reviewed_movie(self):
        import motion
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            name='abcdef987654'
            seq={n:np.full((130,360,3),55,np.uint8) for n in range(1,6)}
            for im in seq.values():
                im[37:78,51:130]=155
                cv.circle(im,(75,54),16,(18,21,24),-1)
                cv.circle(im,(220,54),16,(24,22,24),-1)
            keys=[[n,50,130,*([36]*5),*([78]*5),-4,0,75,54,16,220,54,16,0] for n in (2,3,4)]
            plan=dict(action='gaze',target='screen-left',spans=[keys],confidence='high',
                      motionSolve=True,confirmScene=True,refinement=dict(offsets=[[3,-5,0]]))
            poses=gaze.track(seq,2,4,[keys],Event())
            poses[3][12]=-5
            result=seq.copy()
            entries={}
            for n,pose in poses.items():
                result[n],entries[str(n)]=gaze.render(seq[n],pose,refine=n==3)
            self.assertEqual(entries['3']['composite'],'soft edge')
            d=p/'runs'/name/'section-1/pass-2/comparison/full-video'
            motion.clip(d,result,'24')
            m=dict(rate='24',revision='d'*32)
            full,video=scene_reviews(seq)
            verdict=dict(frames=dict(decision='fail',flagged=[3]),
                         closeVideo=dict(decision='better',smooth=True),fullFrames=full,fullVideo=video)
            row=dict(turn=2,plan=plan,metrics=dict(track=entries),verdict=verdict,start=2,end=4)
            audit=dict(running=False,kept=0,job=name,focus='Eye',initial=m['revision'],revision=m['revision'],
                       sections=1,smooth=False,flags=[dict(start=2,end=4)],attempts=[row])
            f=p/'runs'/(name+'.json')
            f.write_text(json.dumps(audit))
            def recover(note='Eye',meta=m):
                return trial_feedback.recover_trial(p,meta,seq,2,4,note,'other',Event())
            resumed=recover()
            self.assertEqual(resumed.plan['resumedFrom'],dict(job=name,turn=2))
            self.assertEqual(resumed.contours,{3})
            video['video']['renderDigest']=trial_feedback.render_digest(result,d/'motion.mp4')
            f.write_text(json.dumps(audit))
            with patch.object(motion,'clip',side_effect=AssertionError('Unexpected re-encode')):
                self.assertIsNotNone(recover())
                seq[1][0,0]=1
                self.assertIsNone(recover())
                seq[1][0,0]=55
            video['video'].pop('renderDigest')
            f.write_text(json.dumps(audit))
            self.assertIsNone(recover('New note'))
            adjust=dict(job=name,turn=2,target='screen-left',dx=-4.5)
            def nudge(**changes):
                return trial_feedback.recover_trial(p,m,seq,2,4,'Move farther left','other',Event(),dict(adjust,**changes))
            shifted=nudge()
            self.assertEqual(shifted.poses[3][12],-9.5)
            self.assertTrue(np.array_equal(shifted.poses[3][13:],resumed.poses[3][13:]))
            # Serialized fixation keys must not overwrite the numeric crop height
            # when replaying a tracked trial for a relative adjustment.
            plan['fixations']=[dict(frames=[2,3,4],transitions={})]
            for n,pose in poses.items():
                result[n],entries[str(n)]=gaze.render(seq[n],pose,refine=n==3,
                                                     coherent=gaze.fixation(plan,n))
            motion.clip(d,result,'24')
            f.write_text(json.dumps(audit))
            plan['renderBase']=[]
            m['history']=[]
            f.write_text(json.dumps(audit))
            source=seq.copy()
            with patch.object(astra,'timeline',return_value=source),patch.object(
                    gaze.gaze_motion,'redirect',wraps=gaze.gaze_motion.redirect) as redirect:
                directed=nudge()
                self.assertIs(redirect.call_args.args[0],source)
            del plan['renderBase']
            f.write_text(json.dumps(audit))
            self.assertEqual(directed.plan['box'],shifted.plan['box'])
            self.assertEqual(directed.plan['fixations'][0]['directedDx'],-4.5)
            self.assertEqual(directed.poses[3][12],-9.5)
            self.assertIsNone(nudge(target='screen-right'))
            self.assertIsNone(nudge(turn=1))
            self.assertIsNone(nudge(dx=-100))
            self.assertIsNone(recover(meta=dict(m,revision='b'*32)))
            full.update(decision='fail',flagged=[4])
            f.write_text(json.dumps(audit))
            self.assertIsNone(recover())
            full.update(decision='pass',flagged=[])
            f.write_text(json.dumps(audit))
            motion.clip(d,seq,'24')
            self.assertIsNone(recover())
            # A stopped render can seed another directed preview only when
            # every source-relative crop matches, even without a verdict.
            row.pop('verdict')
            f.write_text(json.dumps(dict(audit,message='Stopped',flags=[])))
            self.assertIsNone(nudge())
            folder=d.parent/'trial'
            folder.mkdir()
            for n,entry in entries.items():
                x,y,w,h=entry['box']
                cv.imwrite(str(folder/f'{n}.png'),result[int(n)][y:y+h,x:x+w])
            self.assertIsNotNone(nudge())
            self.assertIsNone(recover())
            cv.imwrite(str(folder/'3.png'),np.zeros((10,10,3),np.uint8))
            self.assertIsNone(nudge())

    def test_refinement_after_close_failure_and_medium_scene_approval(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            seq={n:eyes(40) for n in range(1,6)}
            m=dict(width=220,height=100,count=5,fps=24,rate='24',edits=[],history=[])
            studio.save(p,m)
            plan=dict(action='gaze',box=[0,0,200,95],confidence='high',target='screen-left',
                      issue='Crossed',spans=[[key(n)+[0,62,50,8,135,50,8,0] for n in (2,3,4)]])
            scene=scene_reviews(seq)
            for check in scene:check['confidence']='medium'
            replies=[dict(checked=list(seq),decision='fail',flagged=[3],reason='Pale rim'),
                     dict(video=dict(samples=5,fps=24),decision='worse',smooth=False,
                          confidence='high',reason='Lag',retry='stop'),*scene,
                     dict(offsets=[[3,-8,0]],softenFrames=[3],reason='Adjust landing'),
                     dict(checked=list(seq),decision='pass',flagged=[],reason='Clean'),
                     dict(video=dict(samples=5,fps=24),decision='better',smooth=True,
                          confidence='high',reason='Aligned',retry='stop'),*scene_reviews(seq)]
            records=[]
            def report(record=None,**kwargs):
                if record:records.append(record)
            with patch.object(gaze,'locate',return_value=plan),patch.object(astra,'timeline',return_value=seq), \
                    patch.object(astra,'invoke',side_effect=replies) as calls, \
                    patch('sequence.frames',return_value=[(n,seq[n]) for n in (2,3,4)]):
                gaze.run(p,m,2,4,False,None,Event(),report,'test',2,'Crossed eye')
            self.assertEqual(calls.call_count,9)
            self.assertNotIn('edit',records[0])
            self.assertIn('Pale rim',records[0]['verdict']['reason'])
            self.assertEqual(records[0]['metrics']['track']['3']['dx'],-6)
            self.assertEqual(records[1]['metrics']['track']['3']['dx'],-8)
            for n in ('2','4'):
                self.assertEqual(records[0]['metrics']['track'][n],records[1]['metrics']['track'][n])
            self.assertEqual(records[1]['plan']['refinement']['softened'],[3])
            self.assertEqual(records[1]['plan']['parentPass'],1)
            self.assertEqual(len(studio.load(p)['edits']),1)

    def test_refinement_cannot_override_a_guide_or_reverse_or_exceed_limits(self):
        seq={n:eyes(40) for n in (1,2)}
        poses={n:np.array(key(n,dx=0 if n==1 else -6)[1:]+[0,62,50,8,135,50,8,0],float)
               for n in seq}
        verdict={k:dict(reason='Drift',flagged=[1,2]) for k in gaze.CHECKS}
        for offsets in ([],[[1,1,0],[2,-6,0]],[[2,1,0]],[[2,-15,0]],[[2,-5,0],[2,-6,0]]):
            with TemporaryDirectory() as tmp, patch.object(astra,'invoke',return_value=dict(
                    offsets=offsets,softenFrames=[],reason='Adjust')), self.assertRaises(ValueError):
                gaze.refine_track(Path(tmp),seq,seq,poses,dict(box=[0,0,200,90],target='screen-left'),
                                  verdict,'Fix eye',Event())

    def test_mixed_blink_crops_keep_their_aspect_and_origin_across_rows(self):
        crops = {1:np.full((57,200,3),80,np.uint8), 2:np.full((61,200,3),90,np.uint8),
                 3:np.full((100,100,3),100,np.uint8)}
        with TemporaryDirectory() as tmp:
            path, = astra.sheets(Path(tmp),crops,prefix='blink',cols=2,width=600,height=240)
            sheet = cv.imread(str(path))
            self.assertEqual(sheet.shape,(526,1200,3))
            self.assertTrue(np.all(sheet[23:194,:600]==80))
            self.assertTrue(np.all(sheet[23:206,600:]==90))
            self.assertTrue(np.all(sheet[286:,:240]==100))
            self.assertTrue(np.all(sheet[194:263,:600]==[25,21,20]))
            self.assertTrue(np.all(sheet[286:,240:600]==[25,21,20]))

    def test_remeasure_one_bad_lower_lid_in_crop_coordinates(self):
        seq = {n:eyes(40) for n in range(49,56)}
        plan = dict(action='gaze',box=[10,20,180,60],target='screen-left',
                    confidence='high',issue='Crossed')
        keys = [[n,30,70,30,22,20,22,30,31,39,40,39,31,-6,0,52,30,8,125,30,8,0]
                for n in (51,52,53)]
        valid = keys[1].copy()
        keys[1][8:13] = [7,0,0,0,0]
        replies = [plan,dict(spans=[keys]),dict(key=valid,reliable=True)]
        with TemporaryDirectory() as tmp, patch.object(astra,'invoke',side_effect=replies) as model:
            result = gaze.locate(Path(tmp),seq,51,53,'24','Fix the left eye',Event())
            self.assertEqual(model.call_count,3)
            folder,images,prompt,*_ = model.call_args.args
            self.assertEqual(folder.name,'remeasure-52')
            self.assertTrue(images[0].is_file())
            self.assertIn('ONLY F52',prompt)
            self.assertEqual(result['landmarkRecovery']['frame'],52)
            poses = gaze.track(seq,51,53,result['spans'],Event())
            for n in (51,52,53):
                self.assertEqual(poses[n].tolist(),key(n)[1:]+[0,62,50,8,135,50,8,0])
                after,_ = gaze.render(seq[n],poses[n])
                self.assertTrue(np.array_equal(after[:,90:],seq[n][:,90:]))

    def test_remeasurement_rejects_wrong_frame_invalid_or_uncertain_result(self):
        seq = {n:eyes(40) for n in range(1,4)}
        valid = key(2)+[0,62,50,8,135,50,8,0]
        bad = valid.copy()
        bad[15] = 135
        for replacement,reliable in (([],False),(valid,False),([1,*valid[1:]],True),
                                     (bad,True),(valid[:-1],True)):
            spans = [[bad]]
            with TemporaryDirectory() as tmp, patch.object(astra,'invoke',
                    return_value=dict(key=replacement,reliable=reliable)) as model:
                with self.assertRaisesRegex(ValueError,'F2'):
                    gaze.remeasure_one(Path(tmp),seq,'',spans,dict(target='screen-left'),
                                       (0,0,220,100),(100,220),1,3,Event())
                self.assertEqual(model.call_count,1)
                self.assertEqual(spans,[[bad]])

    def test_no_retry_for_multiple_bad_frames_bad_order_or_cancellation(self):
        bad = key(2)+[0,62,50,0,135,50,8,0]
        stopped = Event()
        stopped.set()
        for spans,event in (([[bad],[ [3,*bad[1:]] ]],Event()),([[bad,bad]],Event()),
                            ([[bad]],stopped),([[[]]],Event())):
            with patch.object(astra,'invoke') as model, self.assertRaises(ValueError):
                gaze.remeasure_one(None,{},'',spans,dict(target='screen-left'),
                                   (0,0,220,100),(100,220),1,3,event)
            model.assert_not_called()

    def test_tracking_follows_excursion_and_preserves_reference(self):
        frames={n:eyes(x) for n,x in enumerate([40,43,45,43,40],1)}
        poses=gaze.track(frames,1,5,[[key(1),key(5)]],Event())
        self.assertAlmostEqual(poses[3][0],45,delta=.6)
        for n,pose in poses.items():
            shifted,_=gaze.shift(frames[n],pose)
            self.assertTrue(np.array_equal(shifted[:,90:],frames[n][:,90:]))
            x=int(round(pose[0]))
            self.assertLess(shifted[50,x+11,0],80)
            self.assertGreater(shifted[50,x+28,0],150)

    def test_unreliable_track_or_ambiguous_eye_fails_closed(self):
        seq={i:eyes(40) for i in range(1,12)}
        for keys in ([key(1)], [key(3),key(1)], [key(1),key(4,dx=12)],
                     [key(1),key(2,dx=-18)], [key(1),key(10)], [key(1),key(3,110)]):
            with self.assertRaises(ValueError):
                gaze.track(seq,1,11,[keys],Event())
        stop=Event()
        stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):
            gaze.track(seq,1,11,[[key(1),key(2)]],stop)

    def test_routing(self):
        m=dict(count=120,width=1280,height=720,revision='test',fps=24,
               request=dict(focus='Fix cross eyes at frames 50–80',references=[]))
        with TemporaryDirectory() as folder:
            p=Path(folder)
            (p/'sheets').mkdir()
            for i in range(1,120,25):
                (p/'sheets'/f'{i:05}.jpg').touch()
            with patch.object(astra,'invoke',return_value=dict(repairs=[
                    dict(kind='gaze',start=50,end=80,passes=8)])) as planner:
                self.assertEqual(astra.plan_repairs(p,m,p/'plan',Event()),
                                 [dict(mode='gaze',start=50,end=80,limit=4)])
                self.assertIn('up to 4 passes for gaze',planner.call_args.args[2])
        for note in ['Fix the crossed eye', 'Match gaze', 'cross eyes', 'fix cross-eyed gaze',
                     'lazy eye', 'white shine on the frame left eye', 'iris highlights', 'eye movement',
                     'The eyes still look crossed in the full shot', 'cross-eyed', 'eye contact',
                     'The eyeline looks off', 'The iris is too far left']:
            self.assertEqual(passes.request_pass(m,dict(note=note,start=50,end=80))['mode'],'gaze')
        self.assertEqual(persistent.visual_ranges(m,50,80,'gaze',False),[(50,80)])
        self.assertEqual(persistent.visual_ranges(m,1,49,'gaze',False),[(1,24),(25,49)])

    def test_persistent_retry_commit_and_blink_gap(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)
            seq={n:eyes(40) for n in range(1,8)}
            # The scripted -4, -6 refinement must correct actual source motion.
            # Identical originals here would now (correctly) fail the motion gate.
            cv.ellipse(seq[2],(60,50),(20,10),0,0,360,(235,235,235),-1)
            cv.circle(seq[2],(60,50),8,(30,30,30),-1)
            cv.circle(seq[2],(58,48),2,(165,165,165),-1)
            m=dict(width=220,height=100,count=7,fps=24,rate='24',edits=[],history=[])
            studio.save(p,m)
            replies=[dict(action='gaze',box=[10,20,180,60],target='screen-left',confidence='high',issue='Crossed'),
                     dict(spans=[[[n,30,70,30,22,20,22,30,31,39,40,39,31,-6,0,50 if n==2 else 52,30,8,125,30,8,0] for n in span]
                                 for span in [(2,3),(5,6)]]),
                     dict(checked=list(seq),decision='fail',flagged=[2],reason='Too far'),
                     dict(video={'samples':7,'fps':24},decision='worse',smooth=False,confidence='high',reason='Too far',retry='smaller'),
                     *scene_reviews(seq),
                     dict(offsets=[[2,-4,0]],softenFrames=[],reason='Shorten the first glance'),
                     dict(checked=list(seq),decision='pass',flagged=[],reason='Clean'),
                     dict(video={'samples':7,'fps':24},decision='better',smooth=True,confidence='high',reason='Consistent',retry='stop'),
                     *scene_reviews(seq)]
            with patch.object(astra,'invoke',side_effect=replies) as model, \
                    patch.object(astra,'timeline',return_value=seq), \
                    patch('sequence.frames',return_value=[(n,seq[n]) for n in range(2,7)]), \
                    patch.object(persistent,'MODEL',p/'missing'), \
                    patch.object(persistent,'export',return_value=p/'file.mp4'):
                session=persistent.Session(p,Lock())
                session.start(m,dict(start=2,end=6,mode='gaze',focus='Align gaze'))
                deadline=time.monotonic()+10
                while session.status()['running'] and time.monotonic()<deadline:
                    time.sleep(.02)
                status=session.status()
                self.assertEqual(status['message'],'Export ready')
                self.assertEqual((status['passes'],status['kept'],model.call_count),(2,4,11))
                self.assertEqual(status['samples'],28)
                self.assertEqual(status['observations'][-1]['gazeScene']['fullVideo']['decision'],'pass')
            edit=studio.load(p)['edits'][0]
            self.assertEqual(edit['checks']['plan']['refinement']['frames'],[2])
            self.assertEqual([v['dx'] for v in edit['checks']['metrics']['track'].values()],[-4,-6,-6,-6])
            self.assertEqual(edit['checks']['changes'],[dict(frame=n) for n in [2,3,5,6]])
            self.assertTrue(np.array_equal(cv.imread(str(studio.path_for(p,edit,4))),seq[4]))
            self.assertTrue(np.array_equal(cv.imread(str(studio.path_for(p,edit,2)))[:,90:],seq[2][:,90:]))

    def test_single_frame_selection_uses_neighbors(self):
        m=dict(count=8,width=220,height=100,revision='test')
        self.assertEqual(passes.request_pass(m,dict(note='Lazy eye',start=4,end=4))['mode'],'gaze')
        self.assertEqual(persistent.visual_ranges(m,4,4,'gaze',False),[(4,4)])

    def test_match_reflection_only(self):
        im=eyes(40)
        cv.circle(im,(60,48),2,(255,255,255),-1)
        cv.circle(im,(135,48),2,(122,122,122),-1)
        pose=np.array(key(2,dx=0)[1:]+[0,62,50,8,135,50,8,1],float)
        result,metrics=gaze.render(im,pose)
        self.assertLess(metrics['shine']['gain'],1)
        self.assertLess(result[48,60,0],im[48,60,0])
        self.assertGreater(result[48,60,0],30)
        self.assertTrue(np.array_equal(im[:,85:],result[:,85:]))
        self.assertTrue(np.array_equal(im[54:],result[54:]))
        pose[-1]=0
        self.assertTrue(np.array_equal(im,gaze.render(im,pose)[0]))

    def test_shallow_aperture_and_vertical_move(self):
        im=eyes(40)
        for opening in [2,4,20]:
            row=key(1,dx=-4)+[-1,62,50,8,135,50,8,0]
            if opening<20:
                row[3:13]=[50-opening//2]*5+[50+opening//2]*5
            pose=gaze.track({1:im},1,1,[[row]],Event())[1]
            result,metrics=gaze.render(im,pose)
            self.assertFalse(np.array_equal(result,im))
            self.assertTrue(np.array_equal(result[:,85:],im[:,85:]))
            if opening==20:self.assertEqual(result[47,56,0],165)
            else:self.assertTrue(np.array_equal(result[:47],im[:47]))
        row[18]=64
        with self.assertRaisesRegex(ValueError,'iris pair'):
            gaze.track({1:im},1,1,[[row]],Event())

    def test_match_glance_phase_without_moving_endpoints(self):
        # The reference has completed 75 percent of its travel on the middle key.
        keys=[key(n,dx=-2)+[0,x,50,8,rx,50,8,0]
              for n,x,rx in [(1,67,141),(2,64,135),(3,59,133)]]
        poses=gaze.track({1:eyes(40)},1,3,[keys],Event())
        gaze.synchronize(poses,[keys])
        self.assertEqual([v[12] for v in poses.values()],[-2,-5,-2])
        poses[2][12]=0
        gaze.synchronize(poses,[keys])
        self.assertEqual(poses[2][12],0)

    def test_video_cannot_override_bad_or_missing_frame_review(self):
        seq={n:eyes(40) for n in range(1,6)}
        poses={3:np.array(key(3)[1:]+[0,62,50,8,135,50,8,0],float)}
        movie=dict(video=dict(samples=5,fps=24),decision='better',smooth=True,confidence='high',
                   reason='Smooth',retry='stop')
        details=dict(checked=list(seq),flagged=[2],decision='fail',reason='Glint')
        with TemporaryDirectory() as folder:
            def compare():
                return gaze.compare(Path(folder),seq,seq,poses,dict(target='screen-left'),'24','',Event())
            with patch.object(astra,'invoke',side_effect=[details,movie,*scene_reviews(seq)]) as model:
                verdict=compare()
                self.assertFalse(verdict['smooth'])
                self.assertEqual(verdict['frames']['flagged'],[2])
                self.assertTrue(model.call_args_list[0].args[1])
                self.assertEqual(model.call_args_list[1].kwargs['movie']['count'],5)
            with patch.object(astra,'invoke',return_value=dict(details,checked=[3])):
                with self.assertRaisesRegex(ValueError,'Incomplete'):compare()
            with patch.object(astra,'invoke',side_effect=[dict(details,flagged=[],decision='pass'),{}]):
                with self.assertRaisesRegex(ValueError,'Missing timed'):compare()

    def test_full_shot_blocks_good_closeups_and_uses_actual_revised_frames(self):
        import sequence
        seq={n:eyes(40) for n in range(41,46)}
        poses={43:np.array(key(43)[1:]+[0,62,50,8,135,50,8,0],float)}
        revised=seq.copy()
        revised[43],_=gaze.render(seq[43],poses[43])
        for n,im in revised.items():
            im[:12,:12]=[40,200,120]
        with TemporaryDirectory() as tmp:
            def compare(frames,video):
                details=dict(checked=list(seq),flagged=[],decision='pass',reason='Clean edges')
                closeup=dict(video=dict(samples=5,fps=24),decision='better',smooth=True,
                             confidence='high',reason='Moves together',retry='stop')
                with patch.object(astra,'invoke',side_effect=[details,closeup,frames,video]) as model:
                    result=gaze.compare(Path(tmp),seq,revised,poses,dict(target='screen-left'),
                                        '24','Fix eye contact',Event())
                return result,model.call_args_list
            for which in (0,1):
                checks=scene_reviews(seq)
                checks[which].update(decision='fail',flagged=[43],direction='right',reason='Still crossed at F43')
                verdict,calls=compare(*checks)
                self.assertIsNone(sequence.approval(verdict))
                self.assertEqual(verdict['retry'],'smaller')
                self.assertIn('F43',verdict['reason'])
            sheets=calls[2].args[1]
            self.assertEqual(len(sheets),2)
            page=cv.imread(str(sheets[0]))
            self.assertTrue(np.array_equal(page[23,0],revised[41][0,0]))
            # Third full frame on the first page is the actual revised exposure.
            self.assertTrue(np.array_equal(page[page.shape[0]//2+23,0],revised[43][0,0]))
            movie=calls[3].kwargs['movie']
            self.assertNotEqual(movie['path'],calls[1].kwargs['movie']['path'])
            decoded=list(studio.raw_frames(movie['path']))
            self.assertEqual(len(decoded),len(seq))
            self.assertEqual(decoded[2].shape,revised[43].shape)
            self.assertLess(decoded[2][50,56,0],80)
            self.assertGreater(decoded[2][50,68,0],150)
            self.assertEqual(movie['first'],41)
            self.assertIn('full shot',calls[3].args[2])
            frames,video=scene_reviews(seq)
            frames['checked'].remove(42)
            with self.assertRaisesRegex(ValueError,'Incomplete full-shot gaze frame'):
                compare(frames,video)
            frames,video=scene_reviews(seq)
            video['video']['samples']-=1
            with self.assertRaisesRegex(ValueError,'Incomplete full-shot gaze video'):
                compare(frames,video)

    def test_full_shot_uncertainty_and_conflicting_directions_stop_retry(self):
        poses={3:np.array(key(3)[1:]+[0,62,50,8,135,50,8,0],float)}
        for change in (dict(decision='uncertain'),dict(confidence='medium'),dict(flagged=[3]),
                       dict(decision='fail',flagged=[3],direction='right')):
            frames,video=scene_reviews([2,3,4])
            frames.update(decision='fail',direction='left',flagged=[3])
            video.update(change)
            verdict=dict(fullFrames=frames,fullVideo=video,decision='better',smooth=True,retry='stop')
            gaze.check_scene_verdict(verdict,poses)
            self.assertFalse(verdict['smooth'])
            self.assertEqual(verdict['retry'],'stop')

    def test_clean_source_video_and_crop_still_require_full_frame_review(self):
        seq={n:eyes(40) for n in range(1,6)}
        with TemporaryDirectory() as tmp:
            clean=dict(action='clean',box=[0,0,200,95],target='screen-left',confidence='high',issue='')
            frames=scene_reviews(seq)[0]
            frames.update(decision='fail',flagged=[3],direction='right',reason='Looking past partner at F3')
            with patch.object(astra,'invoke',side_effect=[clean,dict(checked=list(seq),clean=True,
                    reason='Fine'),frames,dict(spans=[])]) as calls:
                plan=gaze.locate(Path(tmp),seq,3,3,'24','Eyes look crossed',Event())
                self.assertEqual(plan['action'],'gaze')
                self.assertIn('Looking past partner',calls.call_args_list[-1].args[2])

    def test_blink_feedback_routing(self):
        for note in ['White stuff above the iris','White artifacts on a half closed eye',
                     'The pupil turns into a black blob','The iris has a pale rim',
                     'The frame left eye is half-open','Tiny white speck on the iris']:
            self.assertEqual(passes.request_pass(dict(count=8,revision='r'),
                             dict(note=note,start=1,end=7))['mode'],'gaze',note)
        for note in ['White streak on the sleeve','Half open door','Eyes look fine']:
            self.assertEqual(passes.request_pass(dict(count=8,revision='r'),
                             dict(note=note,start=1,end=7))['mode'],'sequence',note)

    @staticmethod
    def blink_eye(opening=10,dx=0,mode=1):
        im=np.full((100,220,3),85,np.uint8)
        a,b=50-opening//2,50+opening//2
        for x in (60,140):
            im[a+1:b,x-19:x+20]=185
            im[a+1:b,x-8:x+9]=25
            im[[a,b],x-19:x+20]=12
        return im, np.array([40,80,*[a]*5,*[b]*5,dx,0,60,50,8,140,50,8,mode],float)

    def test_half_blink_removes_unpaired_dot_and_pale_arc(self):
        im,pose=self.blink_eye()
        im[48,62]=220
        im[46,55:59]=58
        repaired,stats=gaze.render(im,pose)
        self.assertGreaterEqual(stats['blink']['rimPixels'],5)
        self.assertLess(repaired[48,62,0],60)
        self.assertLess(repaired[46,56,0],42)
        rows,cols=np.where(np.any(repaired!=im,axis=2))
        self.assertTrue(np.all((rows>45)&(rows<55)&(cols>=52)&(cols<=68)))
        # No special appearance flag needed when shifting a partial eye.
        pose[12],pose[-1]=-5,0
        moved,stats=gaze.render(im,pose)
        self.assertGreater(stats['blink']['rimPixels'],0)
        self.assertLess(moved[48,57,0],65)
        self.assertTrue(np.array_equal(moved[:,85:],im[:,85:]))

    def test_half_blink_protects_clean_and_paired_highlights(self):
        im,pose=self.blink_eye()
        self.assertTrue(np.array_equal(gaze.render(im,pose)[0],im))
        im[48,62]=im[48,142]=205
        self.assertTrue(np.array_equal(gaze.render(im,pose)[0],im))
        im[48,142]=25
        pose[-1]=0
        self.assertTrue(np.array_equal(gaze.render(im,pose)[0],im))

    def test_last_sliver_moves_both_directions_without_moving_lashes(self):
        for dx in (-7,7):
            im,pose=self.blink_eye(opening=2,dx=dx,mode=0)
            result,stats=gaze.render(im,pose)
            self.assertEqual(stats['center'],[60+dx,50])
            self.assertLess(result[50,60+2*dx,0],80)
            self.assertGreater(result[50,60-dx,0],75)
            self.assertTrue(np.array_equal(result[:50],im[:50]))
            self.assertTrue(np.array_equal(result[51:],im[51:]))
            self.assertTrue(np.array_equal(result[:,85:],im[:,85:]))
        closed,pose=self.blink_eye(opening=0,dx=-7,mode=0)
        with self.assertRaisesRegex(ValueError,'geometry'):
            gaze.track({1:closed},1,1,[[[1,*pose.astype(int).tolist()]]],Event())

    def test_same_span_iris_color_restores_flat_slit_without_copying_glint(self):
        anchor,p1=self.blink_eye(opening=20,mode=0)
        cv.circle(anchor,(60,50),8,(32,54,92),-1)
        cv.circle(anchor,(60,50),4,(20,20,20),-1)
        anchor[48,61]=255
        slit,p2=self.blink_eye(opening=8,mode=2)
        seq={1:anchor,2:slit}
        keys=[[i,*p.astype(int).tolist()] for i,p in [(1,p1),(2,p2)]]
        poses=gaze.track(seq,1,2,[keys],Event())
        donors=gaze.blink.profiles(seq,poses,[keys])
        repaired,stats=gaze.render(slit,p2,donor=donors[2])
        self.assertEqual(stats['blink']['textureFrame'],1)
        self.assertGreater(int(repaired[50,65,2]),int(repaired[50,60,2])+15)
        self.assertLess(repaired[48,61].max(),40)
        self.assertTrue(np.array_equal(repaired[:,85:],slit[:,85:]))
        self.assertFalse(gaze.blink.profiles(seq,poses,[[keys[0]],[keys[1]]]))
        with self.assertRaisesRegex(ValueError,'clear iris'):
            gaze.render(slit,p2)

    def test_blink_closeup_finding_after_clean_video_gets_full_review(self):
        im,pose=self.blink_eye()
        im[48,62]=200
        seq={n:im for n in (1,2,3)}
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            responses=[
                dict(action='clean',box=[0,0,200,95],target='screen-left',confidence='high',issue=''),
                dict(checked=list(seq),clean=False,reason='White spot at F2'),
                scene_reviews(seq)[0],
                dict(spans=[[[2,*pose.astype(int).tolist()]]]),
                dict(checked=list(seq),decision='pass',flagged=[],reason='Spot removed'),
                dict(video=dict(samples=3,fps=24),decision='better',smooth=True,
                     confidence='high',reason='Consistent',retry='stop'),*scene_reviews(seq)]
            with patch.object(astra,'invoke',side_effect=responses) as calls:
                plan=gaze.locate(d/'locate',seq,2,2,'24','White spot on left iris',Event())
                poses=gaze.track(seq,2,2,plan['spans'],Event())
                after=seq.copy()
                after[2],_=gaze.render(im,poses[2])
                self.assertLess(after[2][48,62,0],60)
                gaze.compare(d/'compare',seq,after,poses,plan,'24','White spot on left iris',Event())
                self.assertTrue(any(p.name.startswith('blink-') for p in calls.call_args_list[4].args[1]))
                self.assertEqual(calls.call_args_list[5].kwargs['movie']['count'],3)

    def test_no_more_individual_redraws_after_flicker(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)
            m=dict(width=220,height=100,count=7,fps=24,rate='24',edits=[],history=[])
            studio.save(p,m)
            seq={n:eyes(40) for n in range(1,8)}
            plan=dict(action='redraw',box=[40,40,40,20],confidence='high',frame=4,issue='Gaze')
            for failure,expected in [('isolated-flicker',1),('appearance',2)]:
                reject=dict(decision='reject',confidence='high',reason='Bad trial',failure=failure)
                with patch.object(astra,'timeline',return_value=seq), patch.object(astra,'review',return_value=plan), \
                        patch.object(astra,'redraw',return_value=seq[4]) as draw, \
                        patch.object(astra,'composite',return_value=seq[4]), patch.object(astra,'verify',return_value=reject), \
                        patch('recovery.source_profile'),patch('recovery.preservation',return_value={'safe':True}):
                    astra.run(p,m,2,6,False,None,Event(),lambda **kw:None,'job',4,'eyes')
                    self.assertEqual(draw.call_count,expected)
                    self.assertEqual(studio.load(p)['edits'],[])
