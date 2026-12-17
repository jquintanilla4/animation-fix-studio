"""Offline regressions for full-sequence review and the player evidence log."""
import os,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event,Lock
from unittest.mock import patch
import json
import cv2 as cv
import numpy as np
sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import recovery,sequence,persistent,studio


def frames():
    images={}
    for n in range(1,62):
        frame=np.zeros((100,152,3),np.uint8)
        for y in (14,64):
            x=int(68+32*np.sin(n*np.pi/6))
            cv.rectangle(frame,(x,y),(x+23,y+22),(145,169,240),-1)
        images[n]=frame
    return images


def mix(a,b,t):
    return cv.addWeighted(a,1-t,b,t,0)


class RecoveryTests(unittest.TestCase):
    def test_motion_is_anchored_to_original_and_separates_halves(self):
        base=frames()
        edited={k:f.copy() for k,f in base.items()}
        for i in range(23,44):edited[i][:50]=base[23][:50]
        self.assertTrue(recovery.preservation(recovery.profile(edited),edited,1)['safe'])
        with patch.object(studio,'frames',return_value=iter(base.items())) as stream:
            source=recovery.source_profile(None,{'edits':[dict(status='applied')]},edited)
        stream.assert_called_once_with(None,{'edits':[dict(status='applied')]},False,1,61)
        result=recovery.preservation(source,edited,1)
        self.assertFalse(result['safe'])
        self.assertEqual(result['minimum']['region'],'upper')
        self.assertIn('original',recovery.reason(result))

    def test_contact_pair_validation_interior_boundaries_and_cancel(self):
        seq=frames()
        plan=dict(landings=list(range(1,62,6)),repeat=[25,31])
        fit=recovery.match(plan,seq,3,59)
        for pair in ([25,37],[1,7],[31,25],[27,33],['25',31],[]):
            self.assertIsNone(recovery.match(dict(plan,repeat=pair),seq,3,59))
        self.assertIsNone(recovery.match(plan,seq,19,45))
        self.assertIsNone(recovery.edge_cycle(seq,3,59,fit,61))
        with self.assertRaisesRegex(ValueError,'No matching'):
            recovery.stride(seq,3,59,fit,mix,Event(),None)
        donor=recovery.edge_cycle(seq,1,59,fit,61)
        revised,stats=recovery.stride(seq,1,59,fit,mix,Event(),donor)
        self.assertEqual(list(revised),list(seq))
        self.assertEqual(stats['donorFrames'],[7,12])
        for k in range(1,7):self.assertIs(revised[k],seq[k+6])
        for k in range(13,29):self.assertIs(revised[k],seq[k-6])
        for k in range(34,62):self.assertIs(revised[k],seq[k])
        stop=Event()
        stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):recovery.stride(seq,1,59,fit,mix,stop,donor)

    def test_ending_cycle_keeps_native_speed_and_respects_subrange(self):
        seq=frames()
        pair=dict(left=25,right=31,period=6)
        donor=recovery.edge_cycle(seq,3,61,pair,61)
        revised,stats=recovery.stride(seq,3,61,pair,mix,Event(),donor)
        self.assertEqual(stats['edge'],'ending')
        for k in range(1,23):self.assertIs(revised[k],seq[k])
        for k in range(28,50):self.assertIs(revised[k],seq[k+6])
        for k in range(56,62):self.assertIs(revised[k],seq[k-6])
        constant={n:seq[1] for n in seq}
        self.assertIsNone(recovery.edge_cycle(constant,1,61,pair,61))

    def test_pace_rejects_lost_step_global_stretch_and_local_slowdown(self):
        ref=np.arange(0,100,6,dtype=float)
        for actual,ok in [(ref,True),(ref[:-1],False),(ref*1.05,False),
                          (ref+np.r_[np.zeros(6),[.5,1,1.5,1,.5],np.zeros(6)],False),(None,False)]:
            with patch.object(recovery,'rhythm',return_value=actual):
                stats=recovery.pace_check(ref,{},24)
                self.assertEqual(stats['safe'],ok)
                self.assertEqual(stats['sourceMs'],250.)
        self.assertIsNone(recovery.pace_check(None,{},24))

    def test_cadence_keeps_native_units_on_double_rate(self):
        seq={}
        for i in range(181):
            f=np.full((150,200,3),215,np.uint8)
            f[30:int(117-15*np.cos(i*np.pi/6)),72:122]=20
            seq[1+i/2]=f
        ref=recovery.rhythm({k:v for k,v in seq.items() if k%1==0})
        self.assertIsNotNone(ref)
        self.assertTrue(recovery.pace_check(ref,seq,24)['safe'])
        self.assertAlmostEqual(np.diff(ref).mean(),6,places=3)

    def test_rebuild_preserves_exterior_and_uses_generated_anchor(self):
        seq=frames()
        new=np.full_like(seq[30],125)
        trial=recovery.bridge(seq,1,61,30,mix,Event(),new)
        for i in seq:
            if abs(i-30)>=2:self.assertIs(seq[i],trial[i])
        self.assertIs(trial[30],new)
        np.testing.assert_array_equal(trial[31],mix(new,seq[32],.5))

    def simulate(self,fail=False,limit=8):
        seq=frames()
        plan=dict(landings=list(range(1,62,6)),repeat=[25,31],issue='Repeated landing',target=29,
                  confidence='high',action='rebuild',box=[0,0,152,100],repairBox=[24,55,68,40],
                  correction='Change the weight transfer',rebuild=[],exchange=[])
        no=dict(decision='uncertain',confidence='medium',smooth=False,reason='Still jumps')
        ok=dict(decision='better',confidence='high',smooth=True,reason='Continuous')
        score=dict(score=.4,peak=.5,peakFrame=13)
        reports=[]
        with TemporaryDirectory() as root,patch.object(sequence,'load',return_value=dict(revision='a')), \
             patch.object(sequence.astra,'timeline',return_value=seq),patch.object(sequence,'measures',return_value=score), \
             patch.object(sequence,'inspect',side_effect=[plan,no,no,ok,dict(plan,action='clean')]), \
             patch.object(sequence.astra,'redraw',return_value=seq[24],side_effect=ValueError('unavailable') if fail else None) as draw, \
             patch.object(sequence,'commit',return_value=(dict(revision='a'),'test',3)) as commit:
            reason=sequence.run(Path(root),dict(revision='a'),1,61,False,mix,Event(),lambda **r:reports.append(r),'job',limit,'')
            attempts=[r['record'] for r in reports if r.get('record')]
            self.assertEqual([r['plan']['strategy'] for r in attempts],['stride','bridge','redraw'][:limit])
            self.assertEqual(draw.call_count,int(limit>=3))
            if draw.called:self.assertIs(draw.call_args.args[1],seq)
            if fail or limit<3:commit.assert_not_called()
            else:
                commit.assert_called_once()
                self.assertEqual(reason,'Astra found no further defect')
                self.assertIn('recheck',attempts[-1])
            return reason,[persistent.observation(r) for r in attempts]

    def test_automatic_escalation_compare_and_recheck(self):
        _,obs=self.simulate()
        self.assertEqual([v['outcome'] for v in obs],['Rejected','Rejected','Applied'])
        self.assertEqual(obs[-1]['frame'],29)
        self.assertTrue(obs[-1]['protection']['safe'])

    def test_missing_image_or_budget_exhausted_does_not_commit(self):
        reason,obs=self.simulate(fail=True)
        self.assertIn('unavailable',reason)
        self.assertEqual(obs[-1]['outcome'],'Rejected')
        self.simulate(limit=2)

    def test_reopen_prior_run_shows_evidence_for_same_revision_only(self):
        with TemporaryDirectory() as root:
            p=Path(root)
            (p/'runs').mkdir()
            doc={}
            studio.save(p,doc)
            trial=dict(plan=dict(issue='hiccup',frame=4),verdict=dict(reason='unresolved'))
            data=dict(revision=doc['revision'],output='old.mp4',running=False,attempts=[trial])
            (p/'runs'/'a.json').write_text(json.dumps(data))
            row=persistent.Session(p,Lock()).status()['observations'][0]
            self.assertEqual(row['reason'],'unresolved')
            self.assertEqual(row['outcome'],'Rejected')
            studio.save(p,doc)
            self.assertNotIn('observations',persistent.Session(p,Lock()).status())


    def test_debris_requires_both_source_and_temporal_evidence(self):
        f=np.full((360,640,3),218,np.uint8)
        f[100:312,240:312]=32
        original={n:f.copy() for n in range(1,7)}
        trial={n:f.copy() for n in original}
        for n in [1,3,5,6]:trial[n][270:280,324:331]=24
        cleaned,fixes=recovery.clear_fragments(original,trial,1,6,Event())
        self.assertEqual([row['frame'] for row in fixes],[3])
        self.assertGreater(cleaned[3][275,325,0],210)
        np.testing.assert_array_equal(cleaned[3][:,:312],trial[3][:,:312])
        for i in [1,2,4,5,6]:self.assertIs(cleaned[i],trial[i])
        original[3]=trial[3].copy()
        self.assertEqual(recovery.clear_fragments(original,trial,1,6,Event())[1],[])

class TurnTests(unittest.TestCase):
    def test_lag_in_moving_camera_rejected_even_at_equal_cadence(self):
        import turn
        s=frames()
        for n,f in s.items():
            f[:14,2*n:2*n+24]=225
        ref=turn.signature(s)
        for delta in (-6,0,6):
            other={n:s[min(61,max(1,n-delta))] for n in s}
            stats=turn.playback(ref,other,1,24)
            self.assertEqual(stats['safe'],delta==0)
            self.assertEqual(stats['lagFrames'],delta)
        self.assertIsNone(turn.playback(ref[:6],{n:s[n] for n in range(1,7)},1,24))

    def test_no_shift_when_only_leg_action_changes(self):
        import turn
        s=frames()
        revised={n:im.copy() for n,im in s.items()}
        for n,im in revised.items():im[50:]=s[max(1,n-6)][50:]
        for im in s.values():im[50:,:23]=0
        self.assertTrue(turn.playback(turn.signature(s),revised,1,24)['safe'])

    def test_exit_preserves_all_frames_through_approach(self):
        import turn
        s=frames()
        pair=dict(left=24,right=30,period=6.)
        fit=dict(edge='ending',step=6,join=28,compression=.19,turnLocked=True)
        with patch.object(turn,'register',side_effect=lambda src,pose,amt:pose), patch.object(
                turn,'neckline',return_value=(23,75)):
            out,_=recovery.stride(s,1,61,pair,mix,Event(),fit)
        for n in range(1,26):self.assertIs(out[n],s[n])
        for n in range(30,37):self.assertIs(out[n],s[n+6])
        for n in range(56,62):np.testing.assert_equal(out[n][:15],s[n-6][:15])
        self.assertIsNone(turn.fit_exit(s,1,60,pair,61))
        self.assertIsNone(turn.fit_exit(s,1,61,pair,61))
        with self.assertRaises(ValueError):turn.register(s[1],s[2],0.)

    def test_head_and_periphery_keep_source_pixels(self):
        import turn
        src=np.full((360,540,3),208,np.uint8)
        cv.rectangle(src,(244,83),(298,275),(30,30,30),-1)
        cv.circle(src,(270,70),22,(90,143,224),-1)
        pose=src.copy()
        pose[:70]=180
        pose[158:271,290:340]=24
        revised=turn.register(src,pose,.05)
        np.testing.assert_equal(revised[:61],src[:61])
        np.testing.assert_equal(revised[:,:15],src[:,:15])
        self.assertLess(revised[181,304,1],70)


class ProjectionTests(unittest.TestCase):
    @staticmethod
    def run_cycle(turn=True):
        # Same six-frame step throughout, with less lateral excursion at the turn.
        seq={}
        for n in range(1,86):
            im=np.full((180,300,3),215,np.uint8)
            width=9+42*min(1,abs(n-43)/18) if turn else 51
            x=round(width*np.cos(n*np.pi/6))
            bottom=round(153+10*np.cos(n*np.pi/3))
            cv.rectangle(im,(138,38),(162,100),(30,30,30),-1)
            for side in [-1,1]:
                cv.line(im,(150+side*6,90),(150+side*x,bottom-4),(30,30,30),9)
            seq[n]=im
        return seq

    def test_center_follows_motion_not_frame_number(self):
        import projection
        seq=self.run_cycle()
        event=projection.detect(seq,1,85)
        self.assertIsNotNone(event)
        self.assertLess(abs(event['frame']-43),5)
        self.assertIsNone(projection.detect(self.run_cycle(False),1,85))
        self.assertIsNone(projection.detect(seq,36,50))
        shifted={n+51:f for n,f in seq.items()}
        self.assertEqual(projection.detect(shifted,52,136)['frame'],event['frame']+51)

    def test_edges_background_floor_and_cancel(self):
        import projection
        seq=self.run_cycle()
        event=projection.detect(seq,1,85)
        after=projection.apply(seq,event,1,Event())
        for n,f in after.items():
            if not event['start']<n<event['end']:self.assertIs(f,seq[n])
            np.testing.assert_array_equal(f[:,:45],seq[n][:,:45])
            np.testing.assert_array_equal(f[171:],seq[n][171:])
        self.assertFalse(projection.evaluate(seq,seq,event)['safe'])
        stop=Event()
        stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):projection.apply(seq,event,1,stop)

    def test_no_stacking_across_replacement_or_chat_group_and_allow_undo(self):
        import projection
        dip=dict(start=32,end=68)
        prior=dict(id='first',start=1,end=85,checks=dict(metrics=dict(projection=dip)),status='applied')
        current=dict(id='next',priorIds=['first'],status='applied')
        m=dict(history=[prior,dict(id='first',previous='pending',decision='applied')],edits=[current])
        self.assertTrue(projection.already_applied(m,dip))
        current.update(status='original')
        self.assertFalse(projection.already_applied(m,dip))
        chat=dict(edits=[dict(id='id',group='g',status='accepted')],projectionChecks={'g':dip})
        self.assertTrue(projection.already_applied(chat,dip))

    def test_clean_run_triggers_trial_but_intentional_ambiguous_or_repeated_step_does_not(self):
        seq=self.run_cycle()
        plan=dict(action='clean',issue='Even steps',confidence='high',frontalRun=True,landings=list(range(6,85,6)))
        self.assertEqual(sequence.drive_plan(plan,seq,{},1,85)['action'],'projection')
        for changes in [dict(frontalRun=False),dict(action='intentional'),dict(confidence='medium'),
                        dict(repeat=[36,42]),dict(rebuild=[42]),dict(landings=[])]:
            original=dict(plan,**changes)
            self.assertIs(sequence.drive_plan(original,seq,{},1,85),original)

    def test_visual_gate_and_automatic_retry_from_same_cut(self):
        seq=self.run_cycle()
        clean=dict(action='clean',issue='Regular steps',confidence='high',frontalRun=True,
                   landings=list(range(6,85,6)),box=[0,0,300,180],rebuild=[],exchange=[])
        weak=dict(decision='uncertain',confidence='medium',smooth=True,reason='Too much swing')
        strong=dict(decision='better',confidence='high',smooth=True,reason='Clearer push-off')
        report=[]
        with TemporaryDirectory() as folder, patch.object(sequence,'load',return_value=dict(revision='a')), \
                patch.object(sequence.astra,'timeline',return_value=seq), \
                patch.object(sequence,'inspect',side_effect=[clean,weak,strong,clean]), \
                patch.object(sequence,'measures',return_value=dict(score=.4,peak=.5,peakFrame=19)), \
                patch.object(sequence.projection,'evaluate',return_value=dict(safe=True)), \
                patch.object(sequence.projection,'apply',wraps=sequence.projection.apply) as trial, \
                patch.object(recovery,'preservation',return_value=dict(safe=True)), \
                patch.object(recovery,'pace_check',return_value=dict(safe=True)), \
                patch.object(sequence,'commit',return_value=(dict(revision='a'),'accepted',33)) as commit:
            reason=sequence.run(Path(folder),dict(revision='a'),1,85,False,mix,Event(),
                                lambda **row:report.append(row),'job',3,'')
        self.assertEqual(reason,'Astra found no further defect')
        self.assertEqual([r['record']['plan']['strategy'] for r in report if r.get('record')],['drive','subtle'])
        self.assertTrue(all(call.args[0] is seq for call in trial.call_args_list))
        self.assertGreater(trial.call_args_list[0].args[2],trial.call_args_list[1].args[2])
        commit.assert_called_once()
        self.assertEqual(commit.call_args.args[7],strong)

    def test_dip_controls_strength_without_unbounded_magnification(self):
        import projection
        self.assertLess(projection.strength(dict(motionRatio=.70)),projection.strength(dict(motionRatio=.4)))
        self.assertLessEqual(projection.strength(dict(motionRatio=.01)),1.)
