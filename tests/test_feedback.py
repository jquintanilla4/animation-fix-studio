"""Feedback transport, one terminal report and portable revision checks."""
import importlib.util
import json
import os
from pathlib import Path
from subprocess import CompletedProcess,TimeoutExpired
import sys
from tempfile import TemporaryDirectory
from threading import Event,Lock,Thread
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(os.environ.get('TEST_PLUGIN','plugins/animation-fix'))/'scripts'))
import feedback
import persistent
import review
import sequence
import studio


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p=Path(folder.name)
        self.m=dict(count=121,fps=24,width=1280,height=720,edits=[],name='example.mp4')
        studio.save(self.p,self.m)
        self.data=dict(start=76,end=97,mode='sequence',focus='Private footfall description',revision=self.m['revision'])

    def test_cli_target_and_warnings(self):
        thread='12345678-1234-1234-1234-123456789abc'
        with patch('feedback.shutil.which',return_value='codex'),patch.dict(os.environ,CODEX_THREAD_ID=thread):
            send=feedback.reporter(self.p)
            os.environ['CODEX_THREAD_ID']='invalid'
            self.assertIsNone(feedback.reporter(self.p))
            record=dict(self.data,job='123456789abc',message='Export ready',passes=1,kept=0,flags=[],output='clip.mp4')
            with patch('feedback.subprocess.run') as run:
                run.return_value=CompletedProcess([],0,'','warning: failed to resume thread')
                self.assertEqual(send(record),'resume')
                args=run.call_args.args[0]
                self.assertEqual(args[:4],['codex','queue','--thread',thread])
                self.assertNotIn(record['focus'],args[5])
                self.assertIn('no repairs applied',args[5])
                self.assertEqual(args[-1],'--resume')
                run.return_value=CompletedProcess([],1,'','')
                self.assertEqual(send(record),'failed')
                run.side_effect=TimeoutExpired('codex',20)
                self.assertEqual(send(record),'unknown')

    def test_report_once_even_when_delivery_fails(self):
        notify=Mock(side_effect=OSError('offline'))
        session=persistent.Session(self.p,Lock(),notify)
        with patch.object(persistent,'MODEL',self.p/'missing'),patch.object(sequence,'run',return_value='Possible cut'),patch.object(
                persistent,'export',return_value=self.p/'done.mp4'):
            job=session.start(self.m,self.data,'player')
            self.finish(session.status)
        notify.assert_called_once()
        audit=json.loads((self.p/'runs'/(job['job']+'.json')).read_text())
        self.assertEqual((audit['delivery'],audit['output'],len(audit['flags'])),('failed','done.mp4',1))
        self.assertEqual(audit['focus'],self.data['focus'])
        self.assertEqual(audit['message'],'No repairs applied · 1 section to check')
        self.assertEqual(persistent.Session(self.p,Lock(),notify).status()['delivery'],'failed')
        notify.assert_called_once()

    def finish(self,status):
        deadline=time.monotonic()+5
        while status()['running'] and time.monotonic()<deadline:
            time.sleep(.01)
        self.assertFalse(status()['running'])

    def test_stop_and_error_are_reported(self):
        def cancel(*args):
            args[6].set()
            return 'Astra found no further defect'
        for failure in (cancel,ValueError('no video')):
            notify=Mock(return_value='queued')
            session=persistent.Session(self.p,Lock(),notify)
            with patch.object(persistent,'MODEL',self.p/'missing'),patch.object(sequence,'run',side_effect=failure):
                session.start(self.m,self.data,'player')
                self.finish(session.status)
            notify.assert_called_once()
            self.assertNotIn('output',session.status())
            self.assertEqual(session.status()['message'],'Stopped' if failure==cancel else 'Review stopped. no video')

    def test_home_repair_routes_the_saved_request_in_the_worker(self):
        self.m['request']=dict(focus='Check the step at four seconds.',references=[])
        studio.save(self.p,self.m)
        session=persistent.Session(self.p,Lock())
        plan=dict(start=76,end=97,mode='sequence',limit=3)
        with patch('astra.plan_repairs',return_value=[plan]),patch.object(persistent,'MODEL',self.p/'missing'), \
                patch.object(sequence,'run',return_value='Astra found no further defect') as review_motion, \
                patch.object(persistent,'export',return_value=self.p/'done.mp4'):
            job=session.start(self.m,dict(mode='auto',start=1,end=121),'player')
            self.assertEqual(job['mode'],'auto')
            self.finish(session.status)
            self.assertEqual(review_motion.call_args.args[2:4],(76,97))
            self.assertEqual(review_motion.call_args.args[9:11],(3,self.m['request']['focus']))
            for field,value in plan.items():
                self.assertEqual(session.status()[field],value)

    def test_live_activity_captures_steps_between_polls_and_resets_per_job(self):
        session=persistent.Session(self.p,Lock())
        ready,release=Event(),Event()
        def review_eyes(*args):
            report=args[7]
            for i in range(125):
                report(message=f'Tracking frame {i}')
            report(message='Locating both eyes…')
            report(message='Locating both eyes…')
            report(finding='Left iris drifts.')
            report(gazeChecks=dict(frames='passed',fullVideo='running'))
            report(gazeChecks=dict(frames='passed',fullVideo='flagged'))
            report(record=dict(turn=1,plan=dict(issue='Left iris drifts.'),
                               verdict=dict(reason='Glance still jumps.'),private='raw attempt'))
            ready.set()
            release.wait(5)
            return 'Needs review'
        with patch('gaze.run',side_effect=review_eyes),patch.object(persistent,'export',return_value=self.p/'done.mp4'):
            data=dict(self.data,mode='gaze')
            first=session.start(self.m,data,'player')
            try:
                self.assertTrue(ready.wait(3))
                live=session.status()
                self.assertTrue(live['running'])
                rows=live['activity']
                self.assertEqual(len(rows),120)
                self.assertGreater(rows[0]['id'],1)
                self.assertEqual(live['created'],first['activity'][0]['time'])
                self.assertEqual([row['id'] for row in rows],list(range(rows[0]['id'],rows[0]['id']+120)))
                self.assertEqual([row['text'] for row in rows][-5:],[
                    'Locating both eyes…','Left iris drifts.','Close-up frames · passed',
                    'Full-shot playback · flagged','Pass 1 · Rejected · Glance still jumps.'])
                self.assertEqual(len(first['activity']),1)
                self.assertEqual(session.status()['activity'],rows)
                self.assertNotIn(data['focus'],str(rows))
                self.assertNotIn('raw attempt',str(rows))
                self.assertIn('Stopping',session.cancel(first['job'])['activity'][-1]['text'])
            finally:
                release.set()
                self.finish(session.status)
            second=session.start(self.m,data,'player')
            self.finish(session.status)
            self.assertEqual([row['id'] for row in second['activity']],[1])
            self.assertNotIn('Stopping',str(session.status()['activity']))
            audit=json.loads((self.p/'runs'/(second['job']+'.json')).read_text())
            self.assertNotIn('activity',audit)

    def test_range_jobs_skip_gaps_and_export_once(self):
        self.m['request']=dict(focus='',references=[],ranges=[[9,9],[63,84],[111,112]])
        studio.save(self.p,self.m)
        session=persistent.Session(self.p,Lock())
        calls=[]
        def record(*args):
            calls.append((args[2],args[3],args[11]))
            return 'Astra found no further defect'
        with patch.object(persistent,'MODEL',self.p/'missing'),patch('astra.run',side_effect=record) as pose, \
                patch.object(sequence,'run',side_effect=record) as motion, \
                patch.object(persistent,'export',return_value=self.p/'done.mp4') as export:
            session.start(self.m,dict(mode='auto',start=1,end=121),'player')
            self.finish(session.status)
        self.assertEqual(calls,[(9,9,1),(63,84,2),(111,112,3)])
        self.assertEqual((pose.call_count,motion.call_count,export.call_count),(2,1,1))
        restored=persistent.Session(self.p,Lock()).status()
        self.assertEqual([(area['start'],area['end']) for area in restored['ranges']],[(9,9),(63,84),(111,112)])

    def test_mixed_gaze_instructions_and_lazy_model(self):
        import paired_gaze
        notes=['Move both eyes right','Keep the screen-left eye fixed and correct the other eye']
        self.m['request']=dict(focus='. '.join(notes),references=[],ranges=[[10,20],[40,50]])
        studio.save(self.p,self.m)
        (self.p/'sheets').mkdir()
        for n in (1,26):
            (self.p/'sheets'/f'{n:05}.jpg').touch()
        session=persistent.Session(self.p,Lock())
        def gaze(*args):
            if args[2]==10:
                paired_gaze.validate_goal(dict(aim='right',goal='right'),args[10])
            else:
                paired_gaze.check_single_request(args[10])
            return 'Astra found no further defect'
        choices=[dict(kind='gaze',passes=2,instruction=note) for note in notes]
        with patch.object(persistent,'MODEL',self.p/'project.json'),patch('persistent.interpolator') as model, \
                patch('astra.invoke',return_value=dict(repairs=choices)),patch('gaze.run',side_effect=gaze) as run, \
                patch.object(sequence,'run',return_value='Astra found no further defect') as motion, \
                patch.object(persistent,'export',return_value=self.p/'done.mp4'):
            data=dict(mode='auto',start=1,end=121)
            session.start(self.m,data)
            self.finish(session.status)
            self.assertEqual([c.args[10] for c in run.call_args_list],notes)
            self.assertEqual(session.status()['focus'],self.m['request']['focus'])
            self.assertIn('output',session.status())
            model.assert_not_called()
            for choice in choices:choice['kind']='motion'
            session.start(self.m,data)
            self.finish(session.status)
            self.assertEqual(motion.call_count,2)
            model.assert_called_once()

    def test_chat_selection_and_seconds(self):
        for seconds in (None,(3.15,4)):
            state=dict(self.m,smooth=False,selection=dict(self.data,smooth=True))
            call=Mock(side_effect=[state,dict(job='j',running=False)])
            feedback.submit(call,'boot',seconds=seconds)
            self.assertEqual(call.call_args.args,('feedback',dict(revision=self.m['revision'],start=76,end=97,
                note='boot',smooth=True,source='chat')))

    def test_guided_gaze_round_includes_requested_render_and_resets(self):
        session=persistent.Session(self.p,Lock())
        adjustment=dict(job='123456789abc',turn=8,target='screen-right',dx=3)
        def gaze(*args,**kw):
            self.assertEqual(kw['adjustment'],adjustment)
            for turn in range(1,args[9]+1):
                args[7](record=dict(turn=turn,section=1))
            return 'Review limit reached'
        with patch.object(persistent,'MODEL',self.p/'missing'),patch('gaze.run',side_effect=gaze), \
                patch.object(persistent,'export',return_value=self.p/'done.mp4'):
            for extra,count in [({},4),({'persistent':True},8),({},4),({'limit':1},1)]:
                options=review.request_pass(self.m,dict(self.data,note='Move it',adjustment=adjustment,source='chat'))
                job=session.start(self.m,dict(options,**extra),'chat')
                self.finish(session.status)
                audit=json.loads((self.p/'runs'/(job['job']+'.json')).read_text())
                self.assertEqual((audit['passes'],audit['limit']),(count,count))
                self.assertEqual([a['turn'] for a in audit['attempts']],list(range(1,count+1)))
            for invalid in (dict(limit=8),dict(persistent='true'),dict(mode='astra',persistent=True,limit=8)):
                with self.assertRaises(ValueError):
                    session.start(self.m,dict(self.data,**invalid))

    def test_shared_round_budget_carries_forward_and_flags_untouched_sections(self):
        session=persistent.Session(self.p,Lock())
        def engine(*args):
            for turn in range(1,(1 if args[11]==1 else args[9])+1):
                args[7](record=dict(turn=turn,section=args[11]))
            return 'Astra found no further defect'
        with patch.object(persistent,'MODEL',self.p/'missing'),patch('gaze.run',side_effect=engine) as gaze, \
                patch('astra.run',side_effect=engine) as pose,patch.object(persistent,'export',return_value=self.p/'done.mp4'):
            session.start(self.m,dict(mode='gaze',start=1,end=80))
            self.finish(session.status)
            self.assertEqual([call.args[9] for call in gaze.call_args_list],[2,3])
            self.assertEqual(session.status()['passes'],4)
            session.start(self.m,dict(mode='astra',start=1,end=121))
            self.finish(session.status)
            self.assertEqual(pose.call_count,4)
            self.assertEqual([(f['start'],f['end']) for f in session.status()['flags']],[(81,100),(101,121)])
            self.assertIn('Not reviewed',session.status()['flags'][0]['reason'])

    def test_auto_cli_requires_explicit_opt_in_before_scanning(self):
        cmd=['studio','auto',str(self.p),'clip.mp4','--gaze','--frames','1','20']
        with patch('studio.scan') as scan,patch('studio.probe',return_value=('24',121)),patch('review.serve') as serve:
            with patch.object(sys,'argv',cmd+['--passes','8']),self.assertRaisesRegex(ValueError,'--persistent'):
                studio.main()
            scan.assert_not_called()
            for extra,enabled in [([],False),(['--persistent','--passes','8'],True)]:
                with patch.object(sys,'argv',cmd+extra):
                    studio.main()
                self.assertEqual(serve.call_args.args[2]['persistent'],enabled)

    def test_short_sequence_rejected_before_registration(self):
        cmd=['studio','auto',str(self.p/'new'),'clip.mp4','--sequence']
        with patch.object(studio,'probe',return_value=('24',12)),patch.object(studio,'scan') as scan, \
                patch.object(sys,'argv',cmd+['--frames','2','4']),self.assertRaisesRegex(ValueError,'four frames'):
            studio.main()
        scan.assert_not_called()
        with patch.object(studio,'probe',return_value=('24',3)),self.assertRaisesRegex(ValueError,'four frames'):
            studio.scan(self.p/'new',self.p/'project.json',automatic=True,sequence=True)
        self.assertFalse((self.p/'new').exists())

    def test_project_owner_and_tab_cleanup(self):
        players=review.Players()
        self.addCleanup(players.close)
        prefix=players.register(self.p,1234)
        player=players.active[prefix]
        endpoint=feedback.registry(self.p)
        original=endpoint.read_text()
        with self.assertRaisesRegex(ValueError,'already open'):
            review.Players().register(self.p,5678)
        self.assertEqual(endpoint.read_text(),original)
        self.assertEqual(players.register(self.p,1234),prefix)
        player.tabs={'first','second'}
        player.tabs.remove('first')
        players.expire(before_create=True)
        self.assertIn(prefix,players.active)
        player.tabs.clear()
        player.session.state['running']=True
        players.expire(before_create=True)
        self.assertTrue(endpoint.exists())
        player.session.state['running']=False
        players.expire(before_create=True)
        self.assertNotIn(prefix,players.active)
        self.assertFalse(endpoint.exists())
        reopened=players.acquire(prefix,1234,reopen=True,tab=None,leave=False)
        self.assertIsNot(reopened,player)
        self.assertEqual(players.register(self.p,1234),prefix)
        self.assertTrue(endpoint.exists())

    def test_chatgpt_revision(self):
        spec=importlib.util.spec_from_file_location('portable','plugins/animation-fix-chat/skills/repair-animation/scripts/repair.py')
        portable=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(portable)
        log=self.p/'changes.json'
        log.write_text(json.dumps(dict(self.m,flags=[])))
        args=SimpleNamespace(project=self.p,action='feedback',first=4,last=28,revision=self.m['revision'],note='arm')
        portable.run(args)
        self.assertEqual(json.loads(log.read_text())['feedback'][0]['sections'],[[4,27],[25,28]])
        with self.assertRaisesRegex(ValueError,'out of date'):
            portable.run(args)

    def test_player_to_chat_and_back(self):
        # Loopback only, with a deterministic local reviewer and a fake queue.
        ready=Event()
        servers=[]
        notify=Mock(return_value='queued')
        real_server=review.ThreadingHTTPServer
        def factory(*args):
            server=real_server(*args)
            servers.append(server)
            return server
        def engine(*args):
            args[7](record=dict(plan=dict(issue='no visible jump')))
            return 'Astra found no further defect'
        with patch.object(review,'ThreadingHTTPServer',factory),patch.object(review,'reporter',return_value=notify),patch.object(
            review,'print',lambda *a,**kw:ready.set(),create=True),patch.object(persistent,'MODEL',self.p/'missing'),patch.object(
            sequence,'run',side_effect=engine),patch.object(persistent,'export',return_value=self.p/'done.mp4'):
            worker=Thread(target=review.serve,args=(self.p,0),daemon=True)
            worker.start()
            self.assertTrue(ready.wait(3))
            try:
                call=feedback.connect(self.p)
                # Block the encoder and a live review independently. Stop must bypass the export lock.
                encoding,release,cancelled=Event(),Event(),Event()
                def blocked_export(*args):
                    encoding.set()
                    release.wait(5)
                    return self.p/'preview.mp4'
                def blocked_review(*args):
                    if args[6].wait(5):cancelled.set()
                    return 'Stopped'
                with patch.object(review,'export_view',side_effect=blocked_export),patch.object(sequence,'run',side_effect=blocked_review):
                    job=call('feedback',dict(self.data,note='timing',source='chat'))
                    exporting=Thread(target=call,args=('export',dict(self.data,view='original')))
                    exporting.start()
                    try:
                        self.assertTrue(encoding.wait(2))
                        call('stop',dict(job=job['job']))
                        self.assertTrue(cancelled.wait(1))
                    finally:
                        release.set()
                        exporting.join(3)
                    self.finish(lambda:call('progress'))
                call('selection',self.data)
                self.assertEqual(call('state')['selection']['start'],76)
                with self.assertRaisesRegex(ValueError,'Project changed'):
                    call('feedback',dict(self.data,note='timing',revision='old'))
                call('feedback',dict(self.data,note='timing'))
                self.finish(lambda:call('progress'))
                self.assertEqual(call('state')['session']['delivery'],'queued')
                self.assertEqual(call('progress')['output'],'done.mp4')
                chat=feedback.submit(call,'boot')
                self.assertEqual((chat['delivery'],chat['output'],chat['passes']),('conversation','done.mp4',1))
                self.assertEqual(call('state')['session']['focus'],'boot')
                notify.assert_called_once()
                self.assertEqual(chat['limit'],4)
                call('persistent',dict(self.data,limit=8))
                self.finish(lambda:call('progress'))
                self.assertEqual(call('progress')['limit'],8)
                call('feedback',dict(self.data,note='timing',limit=8,persistent=True))
                self.finish(lambda:call('progress'))
                self.assertEqual(call('progress')['limit'],4)
                self.assertEqual(feedback.submit(call,'boot',persistent=True)['limit'],8)
                self.assertEqual(feedback.submit(call,'boot')['limit'],4)
            finally:
                servers[0].shutdown()
                worker.join(3)
        self.assertFalse(feedback.registry(self.p).exists())
