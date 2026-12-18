"""Run with .venv/bin/python -m unittest discover -s tests -v."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
import unittest
from threading import Event, Lock
from unittest.mock import patch

import cv2 as cv
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PLUGIN=Path(os.environ.get('TEST_PLUGIN',ROOT/'plugins/animation-fix'))
sys.path.insert(0,str(PLUGIN/'scripts'))
import studio
import passes
import persistent
import astra
import intake
import smooth
from continuity import detect
from transfer import transfer


def clip(file):
    args=['ffmpeg','-v','error','-f','rawvideo','-s','320x180','-pix_fmt','bgr24',
          '-framerate','24000/1001','-i','pipe:0','-f','lavfi','-i','sine=frequency=240:duration=0.5',
          '-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-c:a','aac',str(file)]
    frames=np.full((12,180,320,3),125,np.uint8)
    frames[3,20:50,38:68]=255
    frames[8]=0
    sp.run(args,input=frames.tobytes(),check=True)


def audio_hash(file):
    return sp.check_output(['ffmpeg','-v','error','-i',str(file),'-map','0:a:0','-c:a','copy','-f','hash','-'])


class Repairs(unittest.TestCase):
    def upload(self, files, focus='Match both eyes.',marked=None):
        header=json.dumps(dict(focus=focus,range=marked,files=[
            dict(name=name, size=len(body), lastModified=1700000000000)
            for name,body in files])).encode()
        payload=len(header).to_bytes(4,'big')+header+b''.join(body for _,body in files)
        return BytesIO(payload),len(payload)

    def test_preview_timing_and_marks_match_scanned_source(self):
        with TemporaryDirectory() as folder, patch.object(Path,'cwd',return_value=Path(folder).resolve()):
            video=Path(folder)/'test.mp4'
            clip(video)
            raw=video.read_bytes()
            timing=intake.preview_timing(BytesIO(raw),len(raw))
            self.assertEqual(timing,dict(count=12,first=0.,fps=24000/1001))
            self.assertFalse((Path(folder)/'projects').exists())
            with self.assertRaisesRegex(ValueError,'Incomplete upload'):
                intake.preview_timing(BytesIO(raw),len(raw)+1)
            files=[('shot.mp4',raw)]
            with self.assertRaisesRegex(ValueError,'valid frame range'):
                intake.create_project(*self.upload(files,marked=[3,13]))
            self.assertFalse(list((Path(folder)/'projects').iterdir()))
            p=intake.create_project(*self.upload(files,marked=[6,6]))
            m=studio.load(p)
            self.assertEqual(m['request']['ranges'],[[6,6]])
            self.assertEqual((m['count'],m['fps']),(timing['count'],timing['fps']))
            with patch.object(astra,'invoke',return_value=dict(repairs=[dict(kind='motion',passes=5)])) as choose:
                self.assertEqual(astra.plan_repairs(p,m,p/'plan',Event())[0],
                                 dict(start=6,end=6,mode='astra',limit=4))
                self.assertNotIn('start',choose.call_args.args[3]['repairs']['items']['properties'])
            m['request']=dict(focus='',references=[],range=[1,7])
            self.assertEqual(astra.plan_repairs(p,m,p/'plan',Event())[0],
                             dict(start=1,end=7,mode='sequence',limit=4))

    def test_upload_bundles_source_and_scopes_reference_previews(self):
        with TemporaryDirectory() as folder, patch.object(Path,'cwd',return_value=Path(folder).resolve()):
            video=Path(folder)/'test.mp4'
            clip(video)
            png=cv.imencode('.png',np.full((20,40,3),120,np.uint8))[1].tobytes()
            files=[('clip.mp4',video.read_bytes()),('ref.png',png),('clip.mp4',video.read_bytes())]
            p=intake.create_project(*self.upload(files))
            manifest=json.loads((p/'project.json').read_text())
            self.assertEqual(manifest['source'],'assets/clip.mp4')
            self.assertEqual(manifest['mtime'],1700000000000000000)
            self.assertEqual(manifest['edits'],[])
            self.assertEqual(manifest['request'],dict(focus='Match both eyes.',references=['ref.png','clip.mp4']))
            self.assertTrue((p/'.animation-fix-project').exists())
            self.assertEqual((p/'assets/references/1/original.png').read_bytes(),png)
            p=p.rename(Path(folder)/'moved')
            with astra.reference_material(p,studio.load(p)):
                a,b=astra._references.get()
                self.assertEqual(cv.imread(str(a)).shape,(20,40,3))
                self.assertEqual(cv.imread(str(b)).shape,(180,960,3))
            self.assertFalse(astra._references.get())
            self.assertEqual(len(list(studio.frames(p,studio.load(p)))),12)

    def test_new_repair_without_references(self):
        with TemporaryDirectory() as folder, patch.object(Path,'cwd',return_value=Path(folder).resolve()):
            video=Path(folder)/'test.mp4'
            clip(video)
            p=intake.create_project(*self.upload([('shot.mp4',video.read_bytes())],''))
            m=studio.load(p)
            self.assertEqual(m['request'],dict(focus='',references=[]))
            with patch.object(astra,'invoke') as model:
                self.assertEqual(astra.plan_repairs(p,m,p/'plan',Event())[0],
                                 dict(mode='sequence',start=1,end=12,limit=4))
                model.assert_not_called()

    def test_background_plan_uses_the_note_numbered_clip_and_reference(self):
        with TemporaryDirectory() as folder, patch.object(Path,'cwd',return_value=Path(folder).resolve()):
            video=Path(folder)/'test.mp4'
            clip(video)
            png=cv.imencode('.png',np.full((20,40,3),120,np.uint8))[1].tobytes()
            p=intake.create_project(*self.upload([('shot.mp4',video.read_bytes()),('eyes.png',png)],
                                                'Match the outlines on frames 2 through 9.'))
            m=studio.load(p)
            def choose(directory,images,prompt,fields,stop):
                self.assertIn(m['request']['focus'],prompt)
                self.assertEqual(images,[p/'sheets/00001.jpg'])
                self.assertEqual(list(astra._references.get()),[p/'assets/references/1/preview.png'])
                return dict(repairs=[dict(kind='detail',start=2,end=9,passes=20)])
            with patch.object(astra,'invoke',side_effect=choose):
                self.assertEqual(astra.plan_repairs(p,m,p/'plan',Event())[0],
                                 dict(mode='astra',start=2,end=9,limit=4))
            self.assertFalse(astra._references.get())
            with patch.object(astra,'invoke',return_value=dict(repairs=[dict(kind='motion',start=2,end=3,passes=2)])):
                self.assertEqual(astra.plan_repairs(p,m,p/'plan',Event())[0]['mode'],'astra')
            with patch.object(astra,'invoke',return_value=dict(repairs=[dict(kind='motion',start=5,end=13,passes=4)])):
                with self.assertRaisesRegex(ValueError,'requested range'):
                    astra.plan_repairs(p,m,p/'plan',Event())[0]

    def test_multiple_ranges_are_optional_sorted_and_disjoint(self):
        self.assertEqual(intake.marked_ranges({'ranges':[]},12),[])
        self.assertEqual(intake.marked_ranges({'ranges':[[9,11],[1,3],[2,5],[9,11],[6,6]]},12),
                         [[1,5],[6,6],[9,11]])
        for bad in (None,[1,2],[[1,2],[4,3]],[[1,2],[3,13]],[[True,4]]):
            with self.assertRaises(ValueError):
                intake.marked_ranges({'ranges':bad},12)
        with TemporaryDirectory() as folder:
            p=Path(folder)
            (p/'sheets').mkdir()
            (p/'sheets/00001.jpg').touch()
            m=dict(count=12,fps=24,request=dict(focus='Fix frame 3 and motion from frames 8 through 12',references=[]))
            answers=[dict(kind='detail',start=3,end=3,passes=2,instruction='Fix frame 3'),dict(kind='motion',start=8,end=12,passes=6,instruction='Fix motion')]
            with patch.object(astra,'invoke',return_value=dict(repairs=answers)) as model:
                self.assertEqual(astra.plan_repairs(p,m,p/'plan',Event()),
                                 [dict(mode='astra',start=3,end=3,limit=2,instruction='Fix frame 3'),
                                  dict(mode='sequence',start=8,end=12,limit=4,instruction='Fix motion')])
                model.assert_called_once()
            m['request']['ranges']=[[2,4],[8,12]]
            with patch.object(astra,'invoke',return_value=dict(repairs=answers[:1])):
                with self.assertRaisesRegex(ValueError,'every repair range'):
                    astra.plan_repairs(p,m,p/'plan',Event())

    def test_invalid_upload_does_not_register_or_leave_a_partial_project(self):
        with TemporaryDirectory() as folder, patch.object(Path,'cwd',return_value=Path(folder).resolve()), \
                patch.object(intake,'retain') as register:
            video=Path(folder)/'test.mp4'
            clip(video)
            valid=('shot.mp4',video.read_bytes())
            for files in ([],[('../test.mp4',b'x')],[('bad.mp4',b'x')],[valid,('bad.png',b'x')],[valid]*6):
                with self.assertRaises(ValueError):
                    intake.create_project(*self.upload(files))
            with self.assertRaises(ValueError):
                intake.create_project(*self.upload([valid],'x'*401))
            self.assertFalse(list((Path(folder)/'projects').iterdir()))
            register.assert_not_called()

    def test_projects_survive_cleanup_of_source_project(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()/'projects'
            root.mkdir()
            with TemporaryDirectory(dir=root) as previous:
                video = Path(previous)/'previous export.mp4'
                clip(video)
                expected = audio_hash(video)
                for automatic in (False, True):
                    p = root/str(automatic)
                    studio.scan(p, video, automatic=automatic)
                    source = studio.source_path(studio.load(p))
                    self.assertEqual(source, p/'assets'/video.name)
                    self.assertFalse(source.samefile(video))
            for p in root.iterdir():
                m = studio.load(p)
                self.assertEqual(len(list(studio.frames(p, m))), 12)
                self.assertEqual(audio_hash(studio.export(p, m)), expected)

    def test_bundled_source_survives_move_and_edit(self):
        with TemporaryDirectory() as folder:
            p = Path(folder).resolve()/'original'
            (p/'assets').mkdir(parents=True)
            source = p/'assets'/'clip.mp4'
            source.write_bytes(b'clip')
            studio.save(p, dict(source=str(source), size=4, mtime=source.stat().st_mtime_ns))
            p = p.rename(p.with_name('moved'))
            with studio.update(p) as m:
                self.assertEqual(studio.source_path(m), p/'assets'/'clip.mp4')
            self.assertEqual(json.loads((p/'project.json').read_text())['source'], 'assets/clip.mp4')
            (p/'assets'/'clip.mp4').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Original file changed'):
                studio.source_path(studio.load(p))

    def test_astra_rechecks_localized_redraw(self):
        with TemporaryDirectory() as folder:
            p,m=self.timing_project(folder)
            plan=dict(action='redraw',frame=5,issue='swing',box=[70,45,130,80],confidence='medium')
            reject=dict(decision='reject',confidence='high',reason='rear boot overshoots',
                        keepRegion='left',offsetX=3,offsetY=-4)
            accept=dict(decision='accept',confidence='high',reason='corrected foot arc')
            with patch.object(astra,'review',return_value=plan),patch.object(astra,'redraw',
                     return_value=np.full((180,320,3),88,np.uint8)) as draw,patch.object(astra,'verify',
                     side_effect=[reject,accept]) as verify:
                astra.run(p,m,4,6,False,None,Event(),lambda **kw:None,'job',1,'stride')
            self.assertEqual(draw.call_count,1)
            self.assertEqual(verify.call_count,2)
            result=next(studio.frames(p,studio.load(p),True,5,5))[1]
            self.assertEqual(result[90,100,0],88)
            self.assertEqual(result[90,175,0],63)

    def test_astra_half_frame_is_scoped_and_reversible(self):
        with TemporaryDirectory() as folder:
            p,m=self.timing_project(folder)
            seq=dict(studio.frames(p,m,True,4,7))
            seq[5.5]=seq[5].copy()
            new={**seq,5.5:seq[6].copy()}
            plan=dict(frame=5.5,action='redraw',box=[60,50,80,80],issue='Glove')
            verdict=dict(decision='accept',confidence='high',reason='Arm reaches the midpoint.')
            with self.assertRaises(ValueError):
                astra.commit(p,m,seq,new,plan,dict(verdict,confidence='medium'),'test',1,Event())
            updated,eid=astra.commit(p,m,seq,new,plan,verdict,'test',1,Event())
            self.assertEqual(studio.visual_history(updated)[0]['frame'],5.5)
            key=smooth.midpoint_key(updated)
            self.assertNotEqual(key(5),smooth.midpoint_key(m)(5))
            for i in [4,6]:
                self.assertEqual(key(i),smooth.midpoint_key(m)(i))
            np.testing.assert_array_equal(cv.imread(str(p/'midpoints'/key(5))),new[5.5])
            np.testing.assert_array_equal(next(studio.frames(p,updated,True,5,5))[1],seq[5])
            old=passes.restore(p,updated['revision'],eid)
            self.assertEqual(smooth.midpoint_key(old)(5),smooth.midpoint_key(m)(5))
            self.assertFalse(studio.visual_history(old))

    def test_astra_retry_after_rejection(self):
        with TemporaryDirectory() as folder:
            p,m=self.timing_project(folder)
            plan=dict(action='redraw',frame=5,issue='gait',box=[70,45,90,80],confidence='medium')
            reject=dict(decision='reject',confidence='high',reason='overextended')
            accept=dict(decision='accept',confidence='high',reason='better')
            events=[]
            with patch.object(astra,'review',return_value=plan), patch.object(astra,'redraw',
                     return_value=np.full((180,320,3),88,np.uint8)) as draw, patch.object(astra,'verify',
                     side_effect=[reject,accept]):
                reason=astra.run(p,m,4,6,False,None,Event(),lambda **kw:events.append(kw),'job',2,'legs')
            self.assertEqual(draw.call_count,2)
            self.assertEqual(sum(x.get('kept',0) for x in events),1)
            self.assertEqual(reason,'Review limit reached')
            updated=studio.load(p)
            self.assertEqual(updated['edits'][0]['prior'],m['edits'][0]['id'])
            result=next(studio.frames(p,updated,True,5,5))[1]
            self.assertEqual(result[80,90,0],88)
            self.assertEqual(result[12,282,0],63)

    def test_astra_guards(self):
        with TemporaryDirectory() as folder:
            p,m=self.timing_project(folder)
            for plan in (dict(action='clean'),dict(action='uncertain',issue='overlap')):
                with patch.object(astra,'review',return_value=plan),patch.object(astra,'redraw') as draw:
                    astra.run(p,m,4,6,False,None,Event(),lambda **kw:None,'job',2,'')
                    draw.assert_not_called()
            cancel=Event()
            cancel.set()
            with self.assertRaisesRegex(ValueError,'Stopped'):
                astra.run(p,m,4,6,False,None,cancel,lambda **kw:None,'job',2,'')
            with self.assertRaisesRegex(ValueError,'invalid frame'),patch.object(astra,'review',
                    return_value=dict(action='redraw',confidence='high',frame=9)):
                astra.run(p,m,4,6,False,None,Event(),lambda **kw:None,'job',2,'')
            self.assertEqual(studio.load(p),m)

    def timing_project(self, folder):
        p=Path(folder)/'project'
        file=Path(folder)/'animation.mp4'
        clip(file)
        studio.scan(p,file)
        with studio.update(p) as m:
            m['edits']=[]
            values=[31,41,51,61,63,81,91,101,111,121,131,141]
            seq=[np.full((180,320,3),v,np.uint8) for v in values]
            studio.store_edit(p,m,1,seq,status='applied',issue='stride',kind='Legs',box=[0,0,320,180])
        return p,m

    def test_persistent_review_and_undo(self):
        with TemporaryDirectory() as folder:
            p,m=self.timing_project(folder)
            events=[]
            blend=lambda a,b,t:cv.addWeighted(a,1-t,b,t,0)
            updated,reason=persistent.improve(p,m,5,5,blend,Event(),lambda **kw:events.append(kw),'test')
            self.assertNotEqual(m['revision'],updated['revision'])
            self.assertEqual(reason,'Timing target reached')
            self.assertEqual(len([e for e in events if 'record' in e]),2)
            edit=updated['edits'][0]
            self.assertEqual(edit['status'],'applied')
            self.assertEqual(edit['checks']['changes'][0]['frame'],5)
            for (n,a),(_,b) in zip(studio.frames(p,m),studio.frames(p,updated)):
                if n==5:
                    self.assertGreater(b.mean(),a.mean())
                else:
                    np.testing.assert_array_equal(a,b)
            restored=passes.restore(p,updated['revision'],edit['id'])
            self.assertEqual(restored['edits'],m['edits'])

    def test_persistent_stop_and_reject(self):
        with TemporaryDirectory() as folder:
            p,m=self.timing_project(folder)
            stop=Event()
            def cancel(a,b,t):
                stop.set()
                return a
            for fn,reason in [(cancel,'Stopped'),(lambda a,b,t:np.zeros_like(b),'No safer improvement')]:
                stop.clear()
                result,why=persistent.improve(p,m,5,5,fn,stop,lambda **kw:None,'test')
                self.assertEqual(why,reason)
                self.assertEqual(studio.load(p),m)
            session=persistent.Session(p,Lock())
            session.state=dict(running=True,job='current')
            with self.assertRaises(ValueError):
                session.cancel('other')
            session.cancel('current')
            self.assertTrue(session.stop.is_set())

    def test_persistent_range_guards(self):
        m=dict(count=120,width=1280,height=720,edits=[dict(start=42,end=70,status='applied')])
        self.assertEqual(persistent.steps(m,2,91),[(2,41),(42,70),(71,91)])
        for bounds in [(0,50),(5,1),(1,121),(1.5,12)]:
            with self.assertRaises(ValueError):
                persistent.steps(m,*bounds)
        for state in ('pending','original'):
            m['edits'][0]['status']=state
            with self.assertRaises(ValueError):
                persistent.steps(m,1,100)

    def test_persistent_stale_project(self):
        with TemporaryDirectory() as folder:
            p,m=self.timing_project(folder)
            moved=studio.decide(p,m['edits'][0]['id'],'original')
            blend=lambda a,b,t:cv.addWeighted(a,1-t,b,t,0)
            with self.assertRaisesRegex(ValueError,'Project changed'):
                persistent.improve(p,m,5,5,blend,Event(),lambda **kw:None,'test')
            self.assertEqual(studio.load(p),moved)

    def test_pass_feedback(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)
            m={'revision':'v2','count':121}
            note='The foot jumps at 2.5 s.'
            result=passes.request_pass(m,dict(start=48,end=74,note=note))
            self.assertEqual(result,dict(start=48,end=74,revision='v2',mode='sequence',smooth=False,focus=note))
            self.assertEqual(passes.request_pass(m,dict(start=48,end=48,note=note))['mode'],'astra')
            for a,b,text in [(74,48,note),(1,122,note),(1,1,'  '),(True,2,note)]:
                with self.assertRaises(ValueError):
                    passes.request_pass(m,dict(start=a,end=b,note=text))

    def test_timing_pass_and_restore(self):
        with TemporaryDirectory() as folder:
            file=Path(folder)/'animation.mp4'
            p=Path(folder)/'review'
            clip(file)
            studio.scan(p,file)
            with studio.update(p) as m:
                seq=[np.full((180,320,3),v,np.uint8) for v in (127,154,151)]
                old=studio.store_edit(p,m,5,seq,status='applied',issue='uneven stride')
            blend=lambda a,b,t:cv.addWeighted(a,1-t,b,t,0)
            with self.assertRaises(ValueError):
                passes.retime(p,m,5,6,between=blend)
            eid=passes.retime(p,m,5,7,between=blend)
            proposed=studio.load(p)
            self.assertEqual(proposed['edits'][1]['status'],'pending')
            self.assertEqual(proposed['edits'][1]['prior'],old['id'])
            self.assertNotIn(6,studio.index(proposed))
            with self.assertRaises(ValueError):
                passes.restore(p,m['revision'],eid)
            applied=studio.decide(p,eid,'applied')
            self.assertNotEqual(smooth.smooth_path(p,applied),smooth.smooth_path(p,m))
            restored=passes.restore(p,applied['revision'],eid)
            self.assertEqual(restored['edits'],m['edits'])
            self.assertEqual(smooth.smooth_path(p,restored),smooth.smooth_path(p,m))
            np.testing.assert_array_equal(next(studio.frames(p,restored,True,6,6))[1],seq[1])

    def test_interpolated_export(self):
        with TemporaryDirectory() as folder:
            file=Path(folder)/'animation.mp4'
            p=Path(folder)/'review'
            clip(file)
            studio.scan(p,file)
            m=studio.load(p)
            m=studio.decide(p,m['edits'][0]['id'],'original')
            m=studio.decide(p,m['edits'][1]['id'],'original')
            blend=lambda a,b:cv.addWeighted(a,.5,b,.5,0)
            with patch.object(smooth,'interpolator',return_value=blend) as model:
                out=smooth.render(p,m,None)
                self.assertEqual(smooth.render(p,m,None),out)
                model.assert_called_once()
            self.assertEqual(studio.probe(out),('48000/1001',24))
            self.assertEqual(studio.probe(out.with_suffix('.compare.mp4')),('48000/1001',24))
            self.assertEqual(audio_hash(out),audio_hash(file))
            self.assertIn(8,json.loads(out.with_suffix('.json').read_text())['holdsAfter'])

    def test_cuts_and_held_frames(self):
        a=np.zeros((80,100,3),np.uint8)
        b=255-a
        self.assertIsNone(detect(a,a,b))
        self.assertIsNone(detect(a,b,b))
        self.assertIsNone(detect(a,a,a))
        self.assertEqual(detect(a,b,a)[1]['status'],'pending')

    def test_automatic_local_patch(self):
        a=np.full((180,320,3),60,np.uint8)
        b=a.copy()
        b[20:52,60:80]=180
        fixed,report=detect(a,b,a)
        self.assertEqual(report['status'],'applied')
        self.assertTrue(report['checks']['improved'])
        np.testing.assert_array_equal(fixed,a)

    def test_transfer_preserves_outside(self):
        dst=np.full((120,120,3),200,np.uint8)
        dst[:100,45:65]=12
        src=np.fliplr(dst).copy()
        src[65:100,75:90]=12
        result=transfer(dst,src,60)
        np.testing.assert_array_equal(result[:,:15],dst[:,:15])
        self.assertLess(int(result[80,70,0]),40)
        with self.assertRaises(ValueError):
            transfer(dst,dst,1)

    def test_detects_local_jump(self):
        history=[]
        hints=[]
        for i in [0,0,80,80,80,80,80,80,0]:
            f=np.zeros((54,96,3),np.uint8)
            f[27:,32:64]=i
            history.append(f)
        studio.repeat_hints(history,len(history),hints)
        self.assertTrue(any(h.get('tile')==[1,1] for h in hints))

    def test_export_and_review(self):
        with TemporaryDirectory() as folder:
            file=Path(folder)/'source with spaces.mp4'
            p=Path(folder)/'project'
            clip(file)
            digest=hashlib.sha256(file.read_bytes()).digest()
            studio.scan(p,file)
            m=studio.load(p)
            self.assertEqual(studio.source_path(m),file.resolve())
            self.assertEqual([e['start'] for e in m['edits']],[4,9])
            applied,pending=m['edits']
            self.assertEqual((applied['status'],pending['status']),('applied','pending'))
            output=studio.export(p,m)
            self.assertEqual(studio.probe(output),('24000/1001',12))
            self.assertEqual(audio_hash(file),audio_hash(output))
            repaired=list(studio.raw_frames(output))
            self.assertLess(repaired[3][30,55].mean(),135)
            self.assertLess(repaired[8].mean(),5)
            before=m['revision']
            m=studio.decide(p,applied['id'],'original',before)
            with self.assertRaises(ValueError):
                studio.decide(p,applied['id'],'applied',before)
            m=studio.decide(p,pending['id'],'applied')
            second=studio.export(p,m)
            self.assertNotEqual(output,second)
            exact=studio.export(p,m,lossless=True)
            self.assertNotEqual(second,exact)
            self.assertEqual(audio_hash(file),audio_hash(exact))
            for (_,expected),decoded in zip(studio.frames(p,m),studio.raw_frames(exact),strict=True):
                np.testing.assert_array_equal(decoded,expected)
            import turn
            paired=second.with_suffix('.compare.mp4')
            self.assertFalse(output.with_suffix('.compare.mp4').exists())
            self.assertEqual(studio.probe(paired),('24000/1001',12))
            screen=turn.screen(paired)
            self.assertEqual(screen['samples'],12)
            self.assertEqual(screen['windowMs'],250)
            views=list(studio.raw_frames(paired))
            self.assertEqual(views[0].shape,(180,640,3))
            self.assertGreater(views[3][30,55].mean(),240)
            self.assertGreater(views[8][30,375].mean(),115)
            changed=list(studio.raw_frames(second))
            self.assertGreater(changed[3][30,55].mean(),240)
            self.assertGreater(changed[8].mean(),115)
            self.assertNotIn('source',json.loads(second.with_suffix('.json').read_text()))
            self.assertEqual(digest,hashlib.sha256(file.read_bytes()).digest())
            with self.assertRaises(FileExistsError):
                studio.scan(p,file)

    def test_external_edit_roundtrip(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)
            p=path/'project'
            clip(path/'clip.mp4')
            studio.scan(p,path/'clip.mp4')
            for n in [6,7]:
                cv.imwrite(str(path/f'{n}.png'),np.full((40,80,3),30,np.uint8))
            args=studio.argparse.Namespace(frame=6,end=7,box=[20,20,80,40],kind='Test',method='Patch',
                                           issue='Detail',note='Changed detail.',image=path,replace=None)
            studio.propose(p,args)
            m=studio.load(p)
            e=m['edits'][1]
            self.assertEqual(len(e['checks']['after']),3)
            self.assertNotIn(6,studio.index(m))
            with self.assertRaises(ValueError):
                studio.propose(p,args)
            m=studio.decide(p,e['id'],'applied')
            six=next(studio.frames(p,m,True,6,6))[1]
            self.assertEqual(int(six[30,35,0]),30)
            self.assertGreater(int(six[61,35,0]),100)
            studio.context(p,6,7,original=True)
            self.assertTrue((p/'context/6-7-original/6.png').exists())


if __name__=='__main__':
    unittest.main()
