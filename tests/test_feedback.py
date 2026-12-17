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

    def test_chat_selection_and_seconds(self):
        for seconds in (None,(3.15,4)):
            state=dict(self.m,smooth=False,selection=dict(self.data,smooth=True))
            call=Mock(side_effect=[state,dict(job='j',running=False)])
            feedback.submit(call,'boot',seconds=seconds)
            self.assertEqual(call.call_args.args,('feedback',dict(revision=self.m['revision'],start=76,end=97,
                note='boot',smooth=True,source='chat')))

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
            finally:
                servers[0].shutdown()
                worker.join(3)
        self.assertFalse(feedback.registry(self.p).exists())
