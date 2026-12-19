"""Offline checks for the signed-in video workflow."""
import json
import os
from pathlib import Path
import sys
import subprocess as sp
from tempfile import TemporaryDirectory
from threading import Event, Lock
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import astra
import motion
import persistent
import studio
from test_studio import clip, audio_hash


def event(name,arguments,content):
    return dict(type='item.completed',item=dict(type='mcp_tool_call',server='codex_apps',
                status='completed',tool='video_understanding.'+name,arguments=arguments,
                result=dict(content=content)))


class VideoReview(unittest.TestCase):
    def test_chat_file_workflow_and_undo(self):
        helper=Path(__file__).resolve().parents[1]/'plugins/animation-fix-chat/skills/repair-animation/scripts/repair.py'
        with TemporaryDirectory() as root:
            p=Path(root)/'chat'
            source=Path(root)/'animation.mp4'
            clip(source)
            def run(*args):
                sp.run([sys.executable,'-B',helper,p,*args],check=True,capture_output=True)
                return json.loads((p/'changes.json').read_text())
            run('start',source)
            run('window','1','12')
            run('refs','4')
            result=run('try','4',p/'F3.png','35','15','46','42','Flash')
            eid=result['edits'][0]['id']
            self.assertEqual(studio.probe(p/'check.mp4'),studio.probe(source))
            with self.assertRaises(sp.CalledProcessError):
                run('finish')
            run('accept',eid,'Neighbors match')
            run('finish')
            self.assertEqual(studio.probe(p/'comparison.mp4'),studio.probe(source))
            fixed=list(studio.raw_frames(p/'repaired.mp4'))[3]
            self.assertLess(fixed[30,50].mean(),150)
            run('undo',eid)
            run('finish')
            restored=list(studio.raw_frames(p/'repaired.mp4'))[3]
            self.assertGreater(restored[30,50].mean(),220)

    def test_proof_requires_correct_file_and_each_sample(self):
        m=dict(path='/tmp/movie.mp4',fps=48,count=3,first=76,step=.5)
        metadata=event('get_metadata',dict(path=m['path']),[
            dict(type='text',text=json.dumps(dict(source_ref='abc',source_fps=48)))])
        def page(*timestamps,ref='abc'):
            blocks=[]
            for t in timestamps:
                blocks.extend([dict(type='text',text=f'Frame at {t/48:.9f} seconds.'),
                               dict(type='image',data='sample')])
            return event('video_view',dict(source_ref=ref),blocks)
        for events in ([],[metadata],[metadata,page(0,1,1)],[metadata,page(0,1,2,ref='other')],
                       [metadata,page(0,.5,2)],[page(0,1,2),metadata]):
            with self.assertRaisesRegex(ValueError,'No verdict'):
                motion.coverage(events,m)
        result=motion.coverage([metadata,page(0,1),page(2)],m)
        self.assertEqual((result['last'],result['samples'],result['pages']),(77,3,2))

    def test_silent_comparison_with_fractional_timing(self):
        with TemporaryDirectory() as root:
            seq={n/2:np.full((96,160,3),n*10,np.uint8) for n in range(6,15)}
            movie=motion.clip(Path(root),seq,'24000/1001',seq)
            self.assertEqual(studio.probe(movie['path']),('48000/1001',9))
            self.assertEqual(next(studio.raw_frames(movie['path'])).shape,(96,320,3))
            del seq[4]
            with self.assertRaisesRegex(ValueError,'Missing'):
                motion.clip(Path(root),seq,'24')

    def test_partial_pose_requires_new_approval(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'auto'
            source=Path(root)/'input.mp4'
            clip(source)
            studio.scan(p,source,automatic=True)
            m=studio.load(p)
            plan=dict(frame=6,action='redraw',confidence='medium',issue='pop',box=[32,30,80,60])
            reject=dict(decision='reject',reason='overshoot',confidence='high',keepRegion='none')
            with patch.object(astra,'review',return_value=plan),patch.object(astra,'redraw',
                    return_value=np.full((180,320,3),200,np.uint8)),patch.object(
                    astra,'verify',return_value=reject) as verify:
                astra.run(p,m,3,8,False,lambda a,b,t:(a//2+b//2),Event(),lambda **kw:None,'check',1,'')
            self.assertEqual(verify.call_count,2)
            self.assertTrue(plan['partial'])
            self.assertEqual(studio.load(p),m)

    def test_second_look_and_auto_export_without_weights(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'auto'
            video=Path(root)/'input.mp4'
            clip(video)
            studio.scan(p,video,automatic=True)
            m=studio.load(p)
            self.assertFalse(m['edits'])
            session=persistent.Session(p,Lock())
            plan=dict(action='clean',confidence='medium',issue='occlusion',box=[60,50,90,100])
            with patch.object(persistent,'MODEL',Path(root)/'missing'),patch.object(
                    astra,'review',side_effect=[plan,dict(plan,action='uncertain')]) as review:
                session.start(m,dict(mode='astra',start=1,end=12,limit=1))
                deadline=time.monotonic()+10
                while session.status()['running'] and time.monotonic()<deadline:
                    time.sleep(.02)
                state=session.status()
                self.assertEqual(review.call_args.args[-1],plan['box'])
            self.assertEqual(len(state['flags']),1)
            self.assertEqual(state['passes'],1)
            self.assertEqual(review.call_count,2)
            self.assertEqual(persistent.Session(p,Lock()).status()['output'],state['output'])
            self.assertEqual(audio_hash(video),audio_hash(p/'exports'/state['output']))

    def test_whole_clip_progresses_past_flags(self):
        with TemporaryDirectory() as root:
            p=Path(root)
            m=dict(count=121,edits=[],width=1280,height=720)
            studio.save(p,m)
            session=persistent.Session(p,Lock())
            with patch.object(persistent,'MODEL',p/'absent'),patch.object(astra,'run',
                 side_effect=['Needs visual input']+['Astra found no further defect']*5) as run,patch.object(
                 persistent,'export',return_value=p/'finished.mp4'):
                session.start(m,dict(mode='astra',start=1,end=121,limit=2))
                deadline=time.monotonic()+5
                while session.status()['running'] and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertEqual([c.args[2:4] for c in run.call_args_list],
                                 [(1,20),(21,40),(41,60),(61,80),(81,100),(101,121)])
                self.assertEqual(session.status()['output'],'finished.mp4')
                self.assertEqual(len(session.status()['flags']),1)


import sequence
import smooth
import passes


class WholeMovement(unittest.TestCase):
    def test_consensus_requires_two_smooth_positive_reviews(self):
        first=dict(decision='better',confidence='medium',smooth=True,reason='Better step')
        second=dict(first,reason='Steady pace')
        self.assertEqual(sequence.approval(second,first),'agreement')
        self.assertEqual(sequence.approval(dict(second,confidence='high')),'high')
        self.assertIsNone(sequence.approval(second))
        for change in [dict(decision='uncertain'),dict(decision='worse'),dict(confidence='low'),
                       dict(smooth=False),dict(playback=dict(holds=[5]))]:
            self.assertIsNone(sequence.approval(second,dict(first,**change)))
            self.assertIsNone(sequence.approval(dict(second,**change),first))

    def test_consensus_persists_through_worse_attempt_and_undo(self):
        plan=dict(action='smooth',box=[0,0,320,180],confidence='high',rebuild=[],issue='Hitch')
        first=dict(decision='better',confidence='medium',reason='Clear step',smooth=True)
        second=dict(first,reason='Better rhythm')
        worse=dict(first,decision='worse',confidence='high',smooth=False)
        score=dict(score=1,peak=.2,peakFrame=4)
        records=[]
        with TemporaryDirectory() as root:
            p=Path(root)/'project'
            video=Path(root)/'v.mp4'
            clip(video)
            studio.scan(p,video,automatic=True)
            m=studio.load(p)
            original=dict(studio.frames(p,m))
            def adjust(seq,*args):
                return {n:np.minimum(v,248)+3 if 3<n<7 else v for n,v in seq.items()}
            def window(p,m,a,b,double):
                return dict(studio.frames(p,m,True,a,b))
            with patch.object(astra,'timeline',side_effect=window),patch.object(sequence.tempo,'detect',return_value=None), \
                    patch.object(sequence,'inspect',side_effect=[plan,first,second,plan,worse]) as inspect, \
                    patch.object(sequence,'measures',side_effect=[score,dict(score,score=.8),score,dict(score,score=.7)]), \
                    patch.object(sequence,'candidate',side_effect=adjust):
                sequence.run(p,m,3,7,False,None,Event(),lambda **r:records.append(r),'job',2,'')
            saved=studio.load(p)
            edit,=saved['edits']
            checks=edit['checks']
            self.assertEqual(checks['approval'],'agreement')
            self.assertEqual(checks['firstComparison'],first)
            self.assertEqual(checks['visualReview'],second)
            self.assertIs(inspect.call_args_list[1].args[7],inspect.call_args_list[2].args[7])
            expected=adjust(original)
            np.testing.assert_array_equal(inspect.call_args_list[-1].args[1][4],expected[4])
            for k,f in studio.frames(p,saved):np.testing.assert_array_equal(f,expected[k])
            rows=[persistent.observation(r['record']) for r in records if 'record' in r]
            self.assertEqual([r['outcome'] for r in rows],['Applied','Rejected'])
            self.assertEqual(rows[0]['approval'],'agreement')
            restored=studio.decide(p,edit['id'],'original',saved['revision'])
            self.assertFalse(studio.index(restored))

    def test_coverage_and_anchors(self):
        for size in range(4,25):
            for end in range(4,100):
                ranges=sequence.review_ranges(1,end,size)
                self.assertTrue(all(4<=b-a+1<=size for a,b in ranges))
                self.assertEqual({n for a,b in ranges for n in range(a+1,b)},set(range(2,end)))
        config=sequence.choices(dict(exchange=[92,93,95,96],rebuild=[]),76,97,True)
        self.assertEqual(config['exchange'],[90,93,95,97])
        self.assertFalse(sequence.choices(config,76,97,False)['exchange'])

    def test_group_preserves_prior_edits_and_midpoints(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'project'
            video=Path(root)/'v.mp4'
            clip(video)
            studio.scan(p,video,automatic=True)
            im=np.full((180,320,3),90,np.uint8)
            with studio.update(p) as m:
                for n in (2,7):
                    studio.store_edit(p,m,n,[im,im],status='applied')
            seq=astra.timeline(p,m,3,7,False)
            seq[4.5]=im
            diff={n:im+55 if 3<n<7 else f for n,f in seq.items()}
            plan=dict(box=[0,0,320,180],frame=4,issue='stride')
            verdict=dict(decision='better',confidence='high',reason='continuity',smooth=True)
            new,eid,count=sequence.commit(p,m,3,7,seq,diff,plan,verdict,'job',1,Event(),{})
            self.assertEqual(count,4)
            self.assertEqual(len(new['edits']),1)
            self.assertTrue((p/'midpoints'/smooth.midpoint_key(new)(4)).exists())
            self.assertEqual(smooth.midpoint_key(new)(2),smooth.midpoint_key(m)(2))
            result=dict(studio.frames(p,new))
            for n in range(1,13):
                self.assertTrue(np.array_equal(result[n],diff[n]))
            restored=passes.restore(p,new['revision'],eid)
            self.assertEqual(restored['edits'],m['edits'])
            self.assertEqual(smooth.midpoint_key(restored)(4),smooth.midpoint_key(m)(4))

    def test_requires_fresh_whole_sequence_verdict(self):
        orig={n:np.full((54,96,3),100+n*2,np.uint8) for n in range(1,9)}
        plan=dict(action='smooth',box=[0,0,96,54],confidence='high',rebuild=[],issue='hitch')
        approve=dict(decision='better',confidence='high',reason='smoother',smooth=True)
        score=dict(score=1,peak=.2,peakFrame=4)
        def adjust(seq,*args):
            return {n:v+1 if 1<n<8 else v for n,v in seq.items()}
        for ok in (True,False):
            review=[plan,approve,plan,approve,dict(plan,action='clean')] if ok else [
                plan,dict(approve,confidence='medium'),dict(approve,decision='uncertain'),dict(approve,confidence='medium',smooth=False)]
            records=[]
            with TemporaryDirectory() as root, patch.object(sequence,'load',return_value={'revision':'x'}), \
                    patch.object(astra,'timeline',return_value=orig),patch.object(sequence,'inspect',side_effect=review), \
                    patch.object(sequence,'measures',side_effect=[score,dict(score,score=.8),score,dict(score,score=.7)]), \
                    patch.object(sequence,'candidate',side_effect=adjust),patch.object(sequence,'commit',
                    return_value=({'revision':'x'},'id',6)) as commit:
                reason=sequence.run(Path(root),{'revision':'x'},1,8,False,None,Event(),
                        lambda **kw:records.append(kw),'job',8,'right foot')
                self.assertEqual(commit.call_count,2 if ok else 0)
                self.assertEqual('no further defect' in reason,ok)
                self.assertEqual(sum('record' in r for r in records),2)


    def test_trajectory_preserves_exterior_and_avoids_flash(self):
        seq={}
        for k in range(2,23):
            f=np.zeros((96,128,3),np.uint8)
            x=int(12+3*k+8*(k==11))
            f[20:72,x:x+18]=180
            seq[k/2]=f
        plan=dict(box=[8,4,110,86],exchange=[3,5,7,9],landings=[2,5,8,11],
                  compression=True,bridge=True,release=True,rebuild=[],refresh=True)
        def blend(a,b,t):
            return np.uint8(a*(1-t)+b*t)
        out=sequence.candidate(seq,2,10,plan,blend,Event())
        changed=[n for n in seq if not np.array_equal(seq[n],out[n])]
        self.assertTrue(all(2<n<10 for n in changed))
        self.assertGreater(len(changed),6)
        self.assertTrue(any(n%1 for n in changed))
        self.assertTrue(any(not n%1 for n in changed))
        stop=Event()
        stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):
            sequence.candidate(seq,2,10,plan,blend,stop)


class Cadence(unittest.TestCase):
    def test_short_sprint_eases_into_surrounding_pace(self):
        import cadence
        source=[88,100,113,126,138,150,160,170,180,190,200,212,224,236]
        old,new=cadence.contact_clock(source,100,224)
        self.assertEqual((new[0],new[-1]),(100,224))
        self.assertLess(np.ptp(np.diff(new)),1)
        self.assertGreater(min(np.diff(new)),10.9)
        samples=np.arange(88,237)
        coords=cadence.sample_times(samples,(old,new))
        self.assertTrue(np.all(np.diff(coords)>0))
        np.testing.assert_allclose(cadence.sample_times(new,(old,new)),old)
        self.assertEqual(list(coords[:13]),list(samples[:13]))
        self.assertEqual(list(coords[-13:]),list(samples[-13:]))
        out=cadence.respace(dict(zip(samples,samples)),(old,new),lambda a,b,x:a+(b-a)*x,Event())
        np.testing.assert_allclose(list(out.values()),coords,atol=.025)
        stop=Event()
        stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):
            cadence.respace(dict(zip(samples,samples)),(old,new),None,stop)

    def test_no_retime_on_steady_missing_or_ambiguous_contacts(self):
        import cadence
        for times in ([5,10,15,20,25],[5,10,20,25],[5,10,15],[5,6,10,14,18],[]):
            self.assertIsNone(cadence.contact_clock(times,5,25))


    def test_pace_review_covers_whole_turn_in_one_window(self):
        with TemporaryDirectory() as root:
            p=Path(root)
            m=dict(count=121,edits=[],width=1280,height=720)
            studio.save(p,m)
            session=persistent.Session(p,Lock())
            with patch.object(persistent,'MODEL',p/'missing'),patch.object(sequence,'run',
                 return_value='Astra found no further defect') as run,patch.object(
                 persistent,'export',return_value=p/'finished.mp4'):
                session.start(m,dict(mode='sequence',start=51,end=113,limit=2))
                deadline=time.monotonic()+5
                while session.status()['running'] and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertEqual([c.args[2:4] for c in run.call_args_list],[(51,113)])
                self.assertEqual(session.status()['output'],'finished.mp4')
