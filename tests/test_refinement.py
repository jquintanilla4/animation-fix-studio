"""The working copy must never become the accepted baseline by accident."""
import os,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import sequence,persistent,refinement,recovery
from test_recovery import frames,mix

class RefinementTests(unittest.TestCase):
    def simulate(self,approve=True,unsafe=False,limit=2,progress=True,chain=False):
        original=frames()
        parent=original.copy()
        for n in (25,26):parent[n]=original[n+1]
        child=parent.copy()
        child[27]=original[28]
        plan=dict(action='rebuild',issue='Repeated support',frontalRun=True,confidence='high',
                  box=[0,0,152,100],landings=list(range(1,62,6)),repeat=[25,31],rebuild=[],exchange=[])
        first=dict(decision='worse',confidence='high',reason='Turn still early',smooth=False,
                   coreImproved=progress,turnFrames=[26,27])
        second=dict(decision='better' if approve else 'uncertain',confidence='high',
                    smooth=approve,reason='Check shoulders')
        clean=dict(plan,action='clean',issue='Good motion',repeat=[],frontalRun=False)
        final=child.copy()
        final[28]=original[29]
        reviews=[plan,first,second,clean]
        stages=[(child,dict(turnFrames=[26,27]))]
        if chain:
            reviews.insert(2,dict(first,turnFrames=[],jitterFrames=[28]))
            stages.append((final,dict(jitterFrames=[27,29])))
        rows=[]
        with TemporaryDirectory() as tmp,patch.object(sequence,'load',return_value=dict(revision='a')), \
                patch.object(sequence.astra,'timeline',return_value=original), \
                patch.object(sequence,'measures',return_value=dict(score=1.,peak=1.,peakFrame=26)), \
                patch.object(sequence,'inspect',side_effect=reviews) as inspect, \
                patch.object(recovery,'stride',return_value=(parent,dict(join=25,edge='ending',turnLocked=True))), \
                patch.object(recovery,'clear_fragments',return_value=(parent,[])), \
                patch.object(refinement,'refine',side_effect=stages) as refine, \
                patch.object(recovery,'preservation',return_value=dict(safe=True)), \
                patch.object(recovery,'pace_check',return_value=dict(safe=True)), \
                patch.object(sequence.turn_motion,'playback',return_value=dict(safe=not unsafe,reason='drift')), \
                patch.object(sequence,'commit',return_value=(dict(revision='b'),'done',3)) as save:
            sequence.run(Path(tmp),dict(revision='a'),1,61,False,mix,Event(),lambda **r:rows.append(r),'job',limit,'')
        attempts=[r['record'] for r in rows if 'record' in r]
        if limit>1 and progress and not unsafe:
            self.assertIs(refine.call_args_list[0].args[1][25],parent[25])
            if chain:
                self.assertIs(refine.call_args_list[1].args[1][27],child[27])
                self.assertEqual(attempts[2]['plan']['parentPass'],2)
                self.assertIs(inspect.call_args_list[3].args[1],original)
            self.assertIs(inspect.call_args_list[2].args[1],original)
            self.assertIs(inspect.call_args_list[2].args[7][27],child[27])
            self.assertEqual(persistent.observation(attempts[0])['outcome'],'Provisional')
            self.assertEqual(persistent.observation(attempts[1])['parentPass'],1)
            if approve:
                save.assert_called_once()
                self.assertIs(save.call_args.args[4],original)
                self.assertIs(save.call_args.args[5],inspect.call_args_list[-2].args[7])
                self.assertIn('recheck',attempts[-1])
                return
        else:refine.assert_not_called()
        save.assert_not_called()

    def test_combined_repair_only(self):self.simulate()
    def test_unapproved_child_never_applied(self):self.simulate(approve=False)
    def test_limit_respected(self):self.simulate(limit=1)
    def test_failed_guard_or_no_gain_cannot_seed_trial(self):
        self.simulate(unsafe=True,approve=False)
        self.simulate(progress=False,approve=False)

    def test_local_arc_leaves_distant_frames_and_parent_untouched(self):
        parent=frames()
        snapshot=parent[20].copy()
        review=refinement.request(dict(confidence='high',coreImproved=True,jitterFrames=[1,20,20,83]),1,61)
        self.assertEqual(review['jitterFrames'],[20])
        out,notes=refinement.refine(parent,parent,1,61,dict(box=[0,0,152,100]),review,{},Event())
        self.assertEqual(notes['jitterFrames'],[19,21])
        for k in parent:
            if k<19 or k>21:self.assertIs(out[k],parent[k])
        np.testing.assert_array_equal(snapshot,parent[20])

    def test_chat_refine_keeps_pending_frames_out_of_export(self):
        import json,subprocess
        import cv2 as cv
        helper=Path('plugins/animation-fix-chat/skills/repair-animation/scripts/repair.py')
        with TemporaryDirectory() as folder:
            p=Path(folder)/'review'
            source=Path(folder)/'input.mp4'
            writer=cv.VideoWriter(str(source),cv.VideoWriter_fourcc(*'mp4v'),24,(240,144))
            for n in range(12):
                f=np.full((144,240,3),180,np.uint8)
                x=45+n*6+(6 if n==3 else 0)
                cv.rectangle(f,(x,28),(x+45,110),(42,62,125),-1)
                writer.write(f)
            writer.release()
            def run(*args):
                subprocess.run([sys.executable,'-B',helper,p,*args],check=True,stdout=subprocess.DEVNULL)
                return json.loads((p/'changes.json').read_text())
            run('start',source)
            m=run('bridge','1','12','Crossing','4')
            parent=m['edits'][0]['group']
            m=run('refine',parent,'--jitter','5')
            child=next(iter(m['refinements']))
            self.assertEqual(m['refinements'][child]['parent'],parent)
            self.assertEqual({e['status'] for e in m['edits'] if e['group']==parent},{'provisional'})
            self.assertEqual({e['status'] for e in m['edits'] if e['group']==child},{'pending'})
            run('reject',child,'Residual jitter')
            m=run('finish')
            self.assertFalse(any(e['status']=='accepted' for e in m['edits']))

    def test_chain_carries_progress_twice(self):self.simulate(chain=True,limit=3)

    def test_no_repeat_and_no_smoothing_contiguous_edges(self):
        review=dict(haloFrames=[11,12],jitterFrames=[],turnFrames=[])
        self.assertIsNone(refinement.remaining(review,dict(refinedFrames=dict(haloFrames=[11,12]))))
        def invalid(*args):self.fail('Requires two clean neighbors')
        _,changed=refinement.mend_edges(frames(),[11,12],1,61,invalid,Event())
        self.assertEqual(changed,[])
        self.assertEqual(refinement.edge_targets(review,[dict(frame=8,after=.8)],
                                                 [dict(frame=12,after=.12)],{}),[8,11])

    def test_pale_edge_interpolation_cannot_import_adjacent_boot(self):
        import cv2 as cv
        im=np.full((360,600,3),170,np.uint8)
        cv.rectangle(im,(290,59),(310,290),(33,33,33),-1)
        middle=im.copy()
        cv.rectangle(middle,(150,102),(215,157),(250,250,250),-1)
        cv.rectangle(middle,(146,164),(178,226),(16,16,16),-1)
        seq={k:im.copy() for k in range(1,6)}
        with patch.object(refinement.turn,'neckline',return_value=(60,300)):
            out,fixed=refinement.mend_edges(seq,[3],1,5,lambda l,r,t:middle,Event())
        self.assertEqual(fixed,[3])
        self.assertGreater(int(out[3][120,154,0]),170)
        np.testing.assert_array_equal(out[3][164:227,146:179],im[164:227,146:179])
        np.testing.assert_array_equal(out[3][198:],im[198:])

    def fabric_scene(self):
        import cv2 as cv
        drawing=np.full((360,600,3),170,np.uint8)
        cv.rectangle(drawing,(290,59),(310,290),(33,33,33),-1)
        cv.rectangle(drawing,(140,101),(220,172),(250,250,250),-1)
        cv.rectangle(drawing,(199,97),(214,135),(38,38,38),-1)
        middle=drawing.copy()
        cv.line(middle,(157,111),(188,111),(144,144,144),2)
        return drawing,middle

    def test_fabric_detail_local_and_repeat_safe(self):
        f,mid=self.fabric_scene()
        old=f.copy()
        out,check=refinement.fabric_detail(f,mid,[mid,mid],(59,300))
        self.assertIsNotNone(check)
        self.assertLess(check['missingAfter'],check['missingBefore'])
        self.assertEqual(check['pixels'],np.any(out!=f,axis=2).sum())
        self.assertLess(out[111,172,0],180)
        np.testing.assert_array_equal(f,old)
        np.testing.assert_array_equal(out[198:],f[198:])
        np.testing.assert_array_equal(out[:,199:],f[:,199:])
        self.assertIsNone(refinement.fabric_detail(out,mid,[mid,mid],(59,300))[1])
        self.assertIsNone(refinement.fabric_detail(f,mid,[mid,f*0],(59,300))[1])

    def test_fabric_scope_and_cuts(self):
        f,mid=self.fabric_scene()
        seq={1:mid,2:f,3:mid,4:f,5:mid}
        plan=dict(refinement=dict(edgeFrames=[2]))
        edit=dict(start=1,end=5,status='applied',checks=dict(plan=plan))
        def check():
            return refinement.restore_fabric(seq,dict(edits=[edit]),1,5,lambda l,r,t:mid,Event())
        out,found=check()
        self.assertEqual([r['frame'] for r in found],[2])
        self.assertIs(out[4],f)
        plan['refinement']['fabric']=found
        self.assertFalse(check()[1])
        plan['refinement'].pop('fabric')
        edit['status']='original'
        self.assertFalse(check()[1])
        edit['status']='applied'
        seq[1]=mid*0
        self.assertFalse(check()[1])

    def test_existing_fabric_patch_gets_review_without_timing_changes(self):
        f,mid=self.fabric_scene()
        seq={1:mid,2:f,3:mid,4:mid,5:mid}
        edit=dict(start=1,end=5,status='applied',checks=dict(plan=dict(refinement=dict(edgeFrames=[2]))))
        plan=dict(action='clean',confidence='high',issue='Clean motion',rebuild=[],frontalRun=True)
        verdict=dict(decision='better',confidence='high',smooth=True,reason='Clear fold')
        rows=[]
        with TemporaryDirectory() as tmp,patch.object(sequence,'load',return_value=dict(revision='a')), \
                patch.object(sequence.astra,'timeline',return_value=seq), \
                patch.object(sequence,'frames',return_value=seq.items()), \
                patch.object(sequence.halo,'clean',return_value=(seq,[])), \
                patch.object(recovery,'source_profile',return_value=None), \
                patch.object(recovery,'preservation',return_value=dict(safe=True)), \
                patch.object(sequence,'measures',return_value=dict(score=1.,peak=1.,peakFrame=4)), \
                patch.object(sequence,'inspect',side_effect=[plan,verdict,plan]) as inspect, \
                patch.object(sequence,'drive_plan') as drive,patch.object(sequence.tempo,'detect') as pace, \
                patch.object(sequence,'commit',return_value=(dict(revision='b'),'approved',1)) as commit:
            sequence.run(Path(tmp),dict(revision='a',edits=[edit]),1,5,False,lambda a,b,t:mid,
                         Event(),lambda **r:rows.append(r),'test',2,'')
        drive.assert_not_called()
        pace.assert_not_called()
        commit.assert_called_once()
        result=commit.call_args.args[5]
        self.assertEqual([k for k in seq if not np.array_equal(seq[k],result[k])],[2])
        self.assertIs(inspect.call_args_list[1].args[7],result)
        evidence=persistent.observation(rows[-1]['record'])
        self.assertEqual(evidence['outcome'],'Applied')
        self.assertEqual(evidence['refinement']['fabric'][0]['frame'],2)

    def test_review_links_to_refined_trial_before_rough_parent(self):
        parent=dict(section=1,turn=1,retained=True)
        child=dict(section=1,turn=2,numericChecksPassed=True,metrics=dict(fabric=[dict(frame=8)]),
                   verdict=dict(decision='better',smooth=True,confidence='medium'))
        other=dict(section=1,turn=3,metrics=dict(after={}),verdict=dict(decision='uncertain'))
        self.assertEqual(persistent.preview_turn([parent,child,other],1),2)
        self.assertIsNone(persistent.preview_turn([parent,child,dict(section=1,edit='done')],1))
        self.assertIsNone(persistent.preview_turn([parent,child],2))
        self.assertEqual(persistent.preview_turn([parent],1),1)
