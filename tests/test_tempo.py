"""Pace detection and bounded transitions, without network or model calls."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from threading import Event
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import cadence
import tempo
import sequence


def travel(speeds):
    patch=np.random.default_rng(42).integers(0,255,(46,60,3),np.uint8)
    result={}
    for i,x in enumerate(np.r_[0,np.cumsum(speeds)]):
        frame=np.full((96,240,3),185,np.uint8)
        frame[25:71,10+x:70+x]=patch
        result[i]=frame
    return result


class Timing(unittest.TestCase):
    def test_double_sided_easing(self):
        for direction in (1,-1):
            clock=cadence.eased_clock(10,52,[12,22,30,36,46],np.array([0,0,.24,.19,0])*direction)
            x=np.arange(0,64,.0625)
            y=cadence.sample_times(x,clock)
            np.testing.assert_equal(x[(x<=10)|(x>=52)],y[(x<=10)|(x>=52)])
            self.assertGreater(np.min(np.diff(y)),0)
            velocity=np.diff(y)*16
            self.assertLess(max(abs(velocity-1)),.0801)
            for i in (10*16,52*16):
                self.assertLess(max(abs(velocity[i-2:i+2]-1)),.00001)
            self.assertGreater(direction*(velocity[32*16]-1),.025)

    def test_cycle_sign_and_steady_rejection(self):
        for length in (8,12,10):
            flights=np.cumsum([0,10,10,10,length,length,length,length,10,10,10])
            mid=(flights[1:]+flights[:-1])/2
            found=tempo.cycle_event(flights,mid,0,100)
            if length==10:self.assertIsNone(found)
            else:
                self.assertEqual(np.sign(found['change']),np.sign(10-length))
                clock=tempo.clock_for(found,0,100)
                self.assertLess(np.sign(found['change'])*(cadence.map_rates(clock,[48,49])[0]-1),0)

    def test_signal_from_video(self):
        times=np.cumsum([0,10,10,10,10,8,8,8,8,10,10,10,10])
        seq={}
        for i in range(times[-1]+1):
            f=np.full((180,240,3),218,np.uint8)
            phase=np.interp(i,times,np.arange(len(times)))
            bottom=int(136-15*np.cos(2*np.pi*phase))
            cv.rectangle(f,(85,56),(121,bottom),(20,20,20),-1)
            seq[i]=f
        event=tempo.detect(seq,{},10,100)
        self.assertEqual(event['kind'],'cycle')
        self.assertGreater(event['change'],.1)
        self.assertIsNone(tempo.detect({k:seq[0] for k in seq},{},10,100))

    def test_flow_detects_speed_changes_but_not_continuous_ramps(self):
        for speed in (3,4,5):
            seq=travel([4]*10+[speed]*10+[4]*10)
            event=tempo.detect(seq,{},2,28)
            if speed==4:
                self.assertIsNone(event)
                continue
            self.assertEqual(event['kind'],'travel')
            clock=tempo.clock_for(event,2,28)
            result=cadence.respace(seq,clock,tempo.interpolate,Event())
            self.assertTrue(tempo.evaluate(seq,result,2,28,clock,event)['safe'])
            for k in (0,1,2,28,29,30):self.assertIs(result[k],seq[k])
            result[2]=result[9]
            self.assertFalse(tempo.evaluate(seq,result,2,28,clock,event)['safe'])
        self.assertIsNone(tempo.detect(travel([3]*10+[4]*10+[5]*10),{},2,28))

    def test_prior_map_only_for_applied_cut(self):
        curve=[[0,12,23,31,39,50,60],[0,10,20,30,40,50,60]]
        edit=dict(start=0,end=60,status='applied',checks={'plan':dict(action='cadence',contactMap=curve)})
        m=dict(edits=[edit])
        self.assertLess(tempo.prior_event(m,0,60)['change'],-.1)
        edit['status']='original'
        self.assertIsNone(tempo.prior_event(m,0,60))
        edit['status']='applied'
        curve[1][3]=11
        self.assertIsNone(tempo.prior_event(m,0,60))

    def test_unprompted_persistent_comparison_and_recheck(self):
        seq=travel([4]*10+[3]*10+[4]*10)
        plan=dict(action='clean',confidence='high',box=[0,0,240,96],rebuild=[],issue='No jump')
        review=dict(decision='better',smooth=True,confidence='high',reason='steady')
        score=dict(score=.2,peak=.25,peakFrame=12)
        records=[]
        with TemporaryDirectory() as path,patch.object(sequence,'load',return_value=dict(revision='x')), \
             patch.object(sequence.astra,'timeline',return_value=seq),patch.object(sequence,'measures',return_value=score), \
             patch.object(sequence,'inspect',side_effect=[plan,review,plan]) as inspect, \
             patch.object(sequence,'commit',return_value=(dict(revision='x'),'id',20)) as commit:
            reason=sequence.run(Path(path),dict(revision='x'),2,28,False,None,Event(),lambda **kw:records.append(kw),'job',2,'')
            self.assertIn('no further defect',reason)
            self.assertEqual(inspect.call_count,3)
            self.assertEqual(commit.call_count,1)
            self.assertTrue(records[-1]['record']['metrics']['pace']['safe'])
            self.assertEqual(records[-1]['record']['plan']['paceEvent']['kind'],'travel')


    def test_intentional_ramp_stays_original(self):
        seq=travel([4]*10+[3]*10+[4]*10)
        plan=dict(action='intentional',confidence='high',box=[0,0,240,96],rebuild=[],issue='Intentional slowdown')
        with TemporaryDirectory() as path,patch.object(sequence.astra,'timeline',return_value=seq),patch.object(
            sequence,'inspect',return_value=plan),patch.object(sequence,'commit') as commit:
            reason=sequence.run(Path(path),dict(revision='x'),2,28,False,None,Event(),lambda **kw:None,'job',2,'')
            self.assertIn('no further defect',reason)
            commit.assert_not_called()

    def test_incomplete_detail_check_leaves_candidate_unapplied(self):
        seq=travel([4]*10+[3]*10+[4]*10)
        plan=dict(action='clean',confidence='high',box=[0,0,240,96],rebuild=[],issue='clean')
        tie=dict(decision='uncertain',smooth=True,confidence='medium',reason='Close comparison needed')
        score=dict(score=.2,peak=.25,peakFrame=12)
        records=[]
        with TemporaryDirectory() as path,patch.object(sequence,'load',return_value=dict(revision='x')), \
             patch.object(sequence.astra,'timeline',return_value=seq),patch.object(sequence,'measures',return_value=score), \
             patch.object(sequence,'inspect',side_effect=[plan,tie]),patch.object(sequence,'pace_review',
                 side_effect=ValueError('Missing video samples')),patch.object(sequence,'commit') as commit:
            reason=sequence.run(Path(path),dict(revision='x'),2,28,False,None,Event(),lambda **kw:records.append(kw),'job',2,'')
            self.assertIn('incomplete',reason)
            self.assertEqual(records[-1]['record']['detailError'],'Missing video samples')
            commit.assert_not_called()
