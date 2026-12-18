"""Offline branches from published passes. No model or original project writes."""
from pathlib import Path
import json
import os
import sys
from tempfile import TemporaryDirectory
from threading import Event,Lock
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import astra
import feedback
import gaze
import persistent
import review
import studio
import trial_feedback
from test_gaze import eyes,key
from test_paired_gaze import exposure,plan as pair_plan


class TrialFeedback(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)
        self.m=dict(width=220,height=100,count=5,fps=24,rate='24',edits=[],history=[])
        studio.save(self.p,self.m)
        self.seq={n:eyes(40) for n in range(1,6)}
        self.job='123456abcdef'
        self.status=dict(running=False,mode='gaze',source='player',job=self.job,revision=self.m['revision'],
                         initial=self.m['revision'],kept=0,smooth=False,sections=2,attempts=[])
        self.url=f'gaze-preview/{self.job}/2/1'
        self.plan=dict(action='gaze',target='screen-left',confidence='high',issue='Alignment',
                       spans=[[key(n)+[0,62,50,8,135,50,8,0] for n in (2,3,4)]])
        self.file=self.p/'runs'/(self.job+'.json')
        self.span=dict(start=2,end=4,smooth=False)

    def publish(self,plan=None,section=2,turn=1):
        records=[]
        with patch.object(astra,'timeline',return_value=self.seq),patch.object(gaze,'locate',return_value=plan or self.plan), \
                patch.object(gaze,'compare',side_effect=ValueError('incomplete evidence')):
            gaze.run(self.p,self.m,2,4,False,None,Event(),lambda record=None,**kw:records.append(record) if record else None,
                     self.job,1,'initial',section)
        row=records[0]
        self.assertIn('metrics',row)
        if turn!=1:
            d=self.p/'runs'/self.job/f'section-{section}'
            (d/'pass-1').rename(d/f'pass-{turn}')
            row['turn']=turn
        self.status['attempts'].append(row)
        self.file.write_text(json.dumps(self.status))
        return row

    def base(self,url=None,**span):
        return review.feedback_base(self.p,self.m,self.status,dict(baseTrial=url or self.url),dict(self.span,**span))

    def test_round_from_earlier_pass_revalidates_without_promoting(self):
        self.publish(section=1)['plan']['refinement']=dict(offsets=[[3,-3,0]])
        latest=self.publish(dict(self.plan,spans=[[key(n,dx=-4)+[0,62,50,8,135,50,8,0] for n in (2,3,4)]]),turn=2)
        self.publish()
        self.status['attempts']=[self.status['attempts'][0],self.status['attempts'][2],latest]
        self.file.write_text(json.dumps(self.status))
        base=self.base(start=3,end=3)
        session=persistent.Session(self.p,Lock())
        with patch.object(persistent,'MODEL',self.p/'missing'),patch.object(astra,'timeline',return_value=self.seq), \
                patch.object(gaze,'locate',side_effect=AssertionError('Restarted from saved cut')), \
                patch.object(gaze,'compare',side_effect=ValueError('incomplete evidence')) as check, \
                patch.object(persistent,'export',return_value=self.p/'unchanged.mp4'):
            done=Event()
            def worker(*args,**kw):
                try:persistent.Session.run(session,*args,**kw)
                finally:done.set()
            with patch.object(session,'run',worker):
                session.start(self.m,dict(mode='gaze',baseTrial=base,focus='1 px right',**self.span),'player')
                self.assertTrue(done.wait(5))
        check.assert_called_once()
        audit=json.loads((self.p/'runs'/(session.status()['job']+'.json')).read_text())
        self.assertEqual(audit['baseTrial'],base)
        self.assertEqual((audit['passes'],audit['kept'],audit['limit']),(1,0,4))
        row=audit['attempts'][0]
        self.assertEqual([e['dx'] for e in row['metrics']['track'].values()],[-6,-5,-6])
        self.assertEqual(row['plan']['baseTrial'],base)
        self.assertEqual(studio.load(self.p)['edits'],[])
        self.assertEqual(latest['metrics']['track']['3']['dx'],-4)
        self.assertTrue(np.array_equal(self.seq[3][:,105:],check.call_args.args[2][3][:,105:]))
        self.assertTrue(self.file.exists())

    def test_freeform_uses_render_and_rejects_bad_selection_or_changed_pixels(self):
        self.publish()
        for url in (self.url+'0',self.url.replace(self.job,'aaaaaaaaaaaa'),'../project.json'):
            with self.assertRaises(ValueError):self.base(url)
        with self.assertRaises(ValueError):self.base(start=1)
        base=self.base()
        response=dict(changes=[[2,4,-1,0]],softenFrames=[],reason='further')
        def prepare():
            return trial_feedback.prepare(self.p,self.m,self.seq,base,self.p/'note','a little further',Event())
        with patch.object(astra,'invoke',return_value=response) as model:
            replay=prepare()
            self.assertFalse(np.array_equal(replay.prior[2],replay.seq[2]))
            self.assertEqual(replay.poses[2][12],-7)
            self.assertIn('ADDITIONAL',model.call_args.args[2])
            response['changes']=[[1,4,-1,0]]
            with self.assertRaisesRegex(ValueError,'outside'):prepare()
            path=self.p/'runs'/self.job/'section-2/pass-1/comparison/trial/2.png'
            cv.imwrite(str(path),self.seq[2])
            with self.assertRaisesRegex(ValueError,'reproduce'):prepare()
            self.assertEqual(model.call_count,2)
            self.m['revision']='changed'
            with self.assertRaisesRegex(ValueError,'stale'):prepare()

    def test_paired_replay_preserves_shared_motion(self):
        self.seq={n:exposure(n)[0] for n in range(1,6)}
        self.m['width']=240
        plan=pair_plan()
        plan.update(gaze.paired_gaze.landmarks([[exposure(n)[1] for n in (2,3,4)]],plan['box'],plan))
        self.publish(plan)
        replay=trial_feedback.prepare(self.p,self.m,self.seq,self.base(),self.p,'2px left',Event())
        self.assertEqual((replay.poses[3][12],replay.right[3][12]),(1,1))
        self.assertFalse(np.array_equal(replay.seq[3],replay.prior[3]))

    def test_move_after_rounding_has_a_new_review_goal(self):
        self.seq={n:exposure(n,dx=0)[0] for n in range(1,6)}
        self.m['width']=240
        plan=pair_plan(aim='shape',goal='Preserve existing gaze')
        plan.update(gaze.paired_gaze.landmarks([[exposure(n,dx=0)[1] for n in (2,3,4)]],plan['box'],plan))
        self.publish(plan)
        replay=trial_feedback.prepare(self.p,self.m,self.seq,self.base(),self.p,'1 px right',Event())
        self.assertEqual(replay.plan['aim'],'right')
        self.assertNotIn('Preserve existing gaze',replay.plan['goal'])
        self.assertTrue(replay.plan['roundIrises'])
        with patch.object(trial_feedback,'replay',return_value=replay):
            child=trial_feedback.prepare(self.p,self.m,self.seq,self.base(),self.p,'2 px left',Event())
        self.assertEqual((child.poses[3][12],child.right[3][12]),(-1,-1))
        self.assertEqual(child.plan['aim'],'left')
        self.assertNotIn('1 px right',child.plan['goal'])

    def test_replay_after_restoring_then_replacing_the_same_edit(self):
        self.publish(dict(self.plan,renderBase=['A']))
        self.m['history']=[dict(id=k,start=2,end=4) for k in 'ABA']
        with patch.object(astra,'timeline',return_value=self.seq) as timeline:
            trial_feedback.replay(self.p,self.m,self.seq,self.base(),Event())
        self.assertEqual([e['id'] for e in timeline.call_args.args[1]['edits']],['A'])

    def test_refinement_keeps_parent_pixels_and_rechecks_child(self):
        self.publish()
        base=self.base()
        first=dict(decision='worse',reason='edge',smooth=False,retry='stop',confidence='high',
                   **{k:dict(decision='fail',flagged=[3],reason='edge') for k in gaze.CHECKS})
        second=ValueError('offline review')
        records=[]
        with patch.object(astra,'timeline',return_value=self.seq),patch.object(gaze,'compare',side_effect=[first,second]) as check, \
                patch.object(astra,'invoke',return_value=dict(offsets=[[3,-5.25,0]],softenFrames=[],reason='edge')):
            gaze.run(self.p,self.m,2,4,False,None,Event(),lambda record=None,**kw:records.append(record) if record else None,
                     'child',4,'1 px right',baseTrial=base)
        self.assertEqual(check.call_count,2)
        self.assertEqual([r['metrics']['track']['3']['dx'] for r in records],[-5,-5.25])
        self.assertEqual([r['plan']['baseTrial'] for r in records],[base,base])
        self.assertEqual(studio.load(self.p)['edits'],[])

    def test_chat_routes_selected_pass_and_saved_cut_by_name(self):
        for url in (self.url,''):
            selection=dict(self.span,baseTrial=url)
            def call(route,data=None):
                if route=='state':return dict(self.m,selection=selection,smooth=False)
                return dict(data,running=False)
            self.assertEqual(feedback.submit(call,'1 px right')['baseTrial'],url)
            self.assertNotIn('baseTrial',feedback.submit(call,'another fix',frames=(1,5)))
