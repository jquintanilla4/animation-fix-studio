"""Check consecutive fabric recovery and isolation from the motion tracks."""
import os,sys,unittest
from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import cv2 as cv
sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import coat,sequence,persistent


def drawing(n,faded):
    frame=np.full((360,640,3),165,np.uint8)
    cv.rectangle(frame,(308,65),(328,270),(32,32,32),-1)
    cv.rectangle(frame,(328+3*n,220),(356+3*n,300),(22,22,22),-1)
    x,y=154+n,119+n%3
    frame[y:y+20,x:x+86]=242
    frame[y-2:y,x:x+86]=122
    if faded:
        frame[y:y+20,x:x+32]=np.linspace(188,235,32).astype(np.uint8)[None,:,None]
        frame[y-2:y,x:x+32]=150
    return frame


class CoatRepairs(unittest.TestCase):
    def scene(self,damage=(3,4,5)):
        return {k:drawing(k,k in damage) for k in range(1,11)}

    def test_consecutive_edges_in_both_directions(self):
        for side in (-1,1):
            seq={k:f[:,::side].copy() for k,f in self.scene().items()}
            original={k:f.copy() for k,f in seq.items()}
            out,spans=coat.repair(seq,1,10,Event())
            self.assertEqual(len(spans),1)
            self.assertEqual(spans[0]['anchors'],[2,6])
            self.assertEqual(coat.uncovered([1,3,4,5,9],spans),[1,9])
            for k,f in out.items():
                np.testing.assert_array_equal(seq[k],original[k])
                np.testing.assert_array_equal(f[194:],original[k][194:])
                np.testing.assert_array_equal(f[:,242:398],original[k][:,242:398])
                if 3<=k<=5:
                    self.assertGreater(f[125,::side][165,0],230)
                else:self.assertIs(f,seq[k])
            self.assertTrue(all(r['after']>r['before'] for r in spans[0]['patches']))
            self.assertEqual(coat.repair(out,1,10,Event())[1],[])

    def test_needs_a_stable_track_and_two_intact_anchors(self):
        for damage in [(),(4,),range(1,4),range(3,10)]:
            self.assertEqual(coat.repair(self.scene(damage),1,10,Event())[1],[])
        self.assertFalse(coat.repair(self.scene(),3,8,Event())[1])
        seq=self.scene()
        seq[4][:]=0
        self.assertFalse(coat.repair(seq,1,10,Event())[1])
        seq=self.scene()
        seq[4]=np.roll(seq[4],70,axis=1)
        self.assertFalse(coat.repair(seq,1,10,Event())[1])

    def test_atomic_failure_and_stop(self):
        seq=self.scene()
        recover=coat.recover
        def fail_middle(f,band,color):
            return None if f is seq[4] else recover(f,band,color)
        with patch.object(coat,'recover',side_effect=fail_middle):
            out,changes=coat.repair(seq,1,10,Event())
        self.assertFalse(changes)
        self.assertTrue(all(out[k] is f for k,f in seq.items()))
        stop=Event()
        stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):coat.repair(seq,1,10,stop)

    def test_persistent_review_keeps_coat_only_work_separate_from_timing(self):
        seq=self.scene()
        clean=dict(action='clean',issue='No obvious jump',confidence='high',rebuild=[])
        yes=dict(decision='better',confidence='high',smooth=True,reason='Continuous seam')
        rows=[]
        with TemporaryDirectory() as root,patch.object(sequence,'load',return_value=dict(revision='r')), \
             patch.object(sequence.astra,'timeline',return_value=seq), \
             patch.object(sequence,'inspect',side_effect=[clean,yes,clean]) as inspect, \
             patch.object(sequence,'measures',return_value=dict(score=1.,peak=1.,peakFrame=5)), \
             patch.object(sequence.recovery,'preservation',return_value=dict(safe=True)), \
             patch.object(sequence.tempo,'detect') as pace,patch.object(sequence,'drive_plan') as drive, \
             patch.object(sequence,'commit',return_value=(dict(revision='z'),'id',3)) as commit:
            sequence.run(Path(root),dict(revision='r'),1,10,False,None,Event(),
                         lambda **r:rows.append(r),'job',2,'')
        pace.assert_not_called()
        drive.assert_not_called()
        commit.assert_called_once()
        row=persistent.observation(rows[-1]['record'])
        self.assertEqual(row['outcome'],'Applied')
        self.assertEqual(row['coatSpans'],inspect.call_args_list[1].args[-1]['coatSpans'])
        self.assertEqual(row['coatSpans'][0]['anchors'],[2,6])

    def test_local_trail_requires_neighbors_and_protects_the_runner(self):
        import halo,refinement
        f=np.full((360,640,3),165,np.uint8)
        cv.rectangle(f,(307,65),(330,298),(30,30,30),-1)
        cv.rectangle(f,(175,121),(309,173),(242,242,242),-1)
        cv.rectangle(f,(175,121),(309,173),(98,98,98),2)
        g=f.copy()
        g[:,:98]+=10
        g[108:116,183:216]=150
        g[110:154,158:169]=152
        self.assertFalse(halo.clean([(2,f)],{2:g},Event())[1])
        seq={k:g for k in (2,3)}
        out,rows=halo.clean([(k,f) for k in seq],seq,Event())
        self.assertEqual([r['frame'] for r in rows if r['trailingShadow']],[2,3])
        self.assertEqual(refinement.edge_targets(dict(haloFrames=[]),rows,[],{}),[])
        for k in seq:
            faded=(g[:,:,0]<f[:,:,0])
            self.assertLess(cv.absdiff(out[k],f)[faded].mean(),.4*cv.absdiff(g,f)[faded].mean())
            np.testing.assert_array_equal(out[k][195:],g[195:])
            np.testing.assert_array_equal(out[k][:,280:],g[:,280:])
            np.testing.assert_array_equal(out[k][124:170,180:250],g[124:170,180:250])
        uniform=cv.subtract(f,np.full_like(f,10))
        self.assertIsNone(halo.trailing_shadow(f,uniform))

    def test_first_stride_checks_pace_and_residuals_before_approval(self):
        import refinement
        seq=self.scene()
        driven=seq.copy()
        restored=[dict(frame=3,after=.94),dict(frame=6,after=.8),
                  dict(frame=8,after=.9,trailingShadow=True)]
        plan=dict(frontalRun=True,coatSpans=[dict(patches=[dict(frame=3)])])
        def repair(parent,targets,a,b,between,stop,details):
            self.assertIs(parent,driven)
            self.assertEqual(targets,[6])
            details.append(dict(frame=6))
            return parent,[6]
        with patch.object(refinement,'check_drive',return_value=(driven,dict(projection=dict(safe=True)))), \
                patch.object(refinement,'mend_edges',side_effect=repair):
            out,notes=refinement.prepare_stride(seq,1,10,plan,{},restored,None,Event())
        self.assertIs(out,driven)
        self.assertEqual(notes,dict(projection=dict(safe=True),edgeFrames=[6],fabric=[dict(frame=6)]))

    def test_followup_does_not_stack_first_stride_correction(self):
        import refinement
        seq=self.scene()
        plan=dict(frontalRun=True,driveMetrics=dict(safe=True))
        with patch.object(sequence.projection,'detect') as detect:
            out,notes=refinement.check_drive(seq,1,10,plan,{},Event())
        detect.assert_not_called()
        self.assertIs(out,seq)
        self.assertFalse(notes)
