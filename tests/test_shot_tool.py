"""Offline custom tool design, visual gates, rendering and revision tests."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
import time
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'plugins/animation-fix/scripts'))
import astra
import passes
import persistent
import sequence
import shot_tool as tools
import studio


def frame(n):
    im=np.full((180,240,3),(77,42,25),np.uint8)
    x=94+4*n
    cv.rectangle(im,(x-14,53),(x+14,77),(255,241,213),-1)
    cv.rectangle(im,(x-14,113),(x+14,135),(245,223,193),-1)
    cv.circle(im,(x,135),14,(245,223,193),-1)
    cv.rectangle(im,(x-26,78),(x+34,112),(37,108,185),-1)
    return cv.GaussianBlur(im,(7,7),1.1)


def tool():
    return dict(confidence='high',reason='Round the moving end.',steps=[
        dict(op='round',anchor='cool',keys=[[2,102,65,0,65,14.5,1],[6,118,65,0,65,14.5,1]])])


def diagnosis(action='custom'):
    return dict(action=action,frame=4,issue='Flat upper tip',correction='Match the other end.',
                box=[60,30,100,130],confidence='high')


def attempt():
    return dict(section=1,start=2,end=6,turn=1,plan=diagnosis())


def approved():
    return dict(decision='better',smooth=True,confidence='high',reason='Consistent through the turn.',
                video=dict(first=1,last=7,samples=7,fps=24))


class ShotTools(unittest.TestCase):
    def setUp(self):
        self.seq={n:frame(n) for n in range(1,8)}
        self.box=[0,0,240,180]
        self.stop=Event()
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p=Path(folder.name)
        self.m=dict(width=240,height=180,count=7,edits=[],history=[],fps=24,rate='24')
        studio.save(self.p,self.m)

    def finish(self,session,*,exported=True):
        deadline=time.monotonic()+10
        while session.status()['running'] and time.monotonic()<deadline:
            time.sleep(.01)
        state=session.status()
        self.assertFalse(state['running'])
        self.assertEqual('output' in state,exported,state['message'])
        return state

    def play(self,program):
        return tools.render(self.seq,self.box,2,6,program,self.stop)

    def test_measure_moving_cap_occluder_and_replay(self):
        out,track=self.play(tool())
        self.assertEqual(list(track),list(range(2,7)))
        again,_=self.play(json.loads(json.dumps(tool())))
        for n,im in self.seq.items():
            np.testing.assert_array_equal(im,frame(n))
            np.testing.assert_array_equal(again[n],out[n])
            if n in track:
                x=94+4*n
                self.assertGreater(int(out[n][51,x,1])-int(im[51,x,1]),70)
                self.assertLess(int(out[n][54,x+13,1])-int(im[54,x+13,1]),-35)
                np.testing.assert_array_equal(out[n][77:],im[77:])
            else:
                self.assertIs(out[n],im)

    def test_zero_strength_does_not_require_a_visible_landmark(self):
        program=tool()
        program['steps'][0]['keys'][-1][-1]=0
        self.seq[6][:]=0
        result,track=self.play(program)
        self.assertEqual(list(track),[2,3,4,5])
        self.assertIs(result[6],self.seq[6])

    def test_round_rejects_a_jump_at_the_opposite_endpoint(self):
        self.seq={n:frame(4) for n in range(2,7)}
        for n,im in self.seq.items():
            im[113:]=(77,42,25)
            cv.circle(im,(100 if n<4 else 120,130),12,(245,223,193),-1)
        program=tool()
        keys=program['steps'][0]['keys']
        for key in keys:
            key[1]=110
        with self.assertRaisesRegex(ValueError,'Landmark jumped'):
            self.play(program)
        keys.insert(1,[4,110,65,0,65,14.5,0])
        _,track=self.play(program)
        self.assertEqual(list(track),[2,3,5,6])

    def test_short_clip_cannot_erase_the_only_moving_object(self):
        seq={n:np.zeros((180,240,3),np.uint8) for n in range(1,5)}
        for n,im in seq.items():
            cv.circle(im,(78+6*n,90),12,(255,255,255),-1)
        clone=dict(op='clone',anchor='manual',keys=[[1,84,90,70,0,30,1],[4,102,90,70,0,30,1]])
        events=[]
        verdict=dict(approved(),video=dict(first=1,last=4,samples=4,fps=24))
        with patch('shot_tool.design',return_value=dict(tool(),steps=[clone])), \
             patch('astra.invoke',return_value=verdict),patch('sequence.commit') as commit:
            reason=tools.run(self.p,self.m,seq,dict(attempt(),start=1,end=4),'shape',self.stop,
                             lambda **kw:events.append(kw),'hold',1)
        commit.assert_not_called()
        self.assertIn('Unexpected still frame',reason)
        row,=[e['record'] for e in events if 'record' in e]
        self.assertFalse(row['guardPassed'])
        self.assertTrue(row['verdict']['playback']['holds'])

    def test_exact_stationary_tone_stabilization_preserves_spatial_guards(self):
        still={n:np.full((180,240,3),100,np.uint8) for n in range(1,9)}
        def tone(sign):
            keys=[[n,120,51,0,0,36,(-1)**n*sign] for n in still]
            return dict(tool(),steps=[dict(op='tone',anchor='manual',keys=keys)])
        seq,_=tools.render(still,self.box,1,8,tone(1),self.stop)
        verdict=dict(approved(),video=dict(first=1,last=8,samples=8,fps=24))
        with patch('shot_tool.design',return_value=tone(-1)),patch('astra.invoke',return_value=verdict), \
             patch('sequence.commit',return_value=(self.m,'edit',8)) as commit:
            reason=tools.run(self.p,self.m,seq,dict(attempt(),start=1,end=8),'flicker',self.stop,
                             lambda **kw:None,'tone',1)
        self.assertEqual(reason,'Astra found no further defect')
        metrics=commit.call_args.args[-1]
        self.assertTrue(metrics['sourceMotion']['stationaryTone'])
        self.assertTrue(verdict['playback']['exposureChanges'])
        # Prior edits count only when applied within the reviewed timeline.
        for start,status,accepted in [(50,'applied',True),(4,'original',True),(4,'applied',False)]:
            earlier=dict(self.m,count=60,edits=[dict(start=start,end=start+2,status=status)])
            with self.subTest(start=start,status=status),patch('shot_tool.design',return_value=tone(-1)), \
                 patch('recovery.source_profile',return_value=tools.recovery.profile(seq)), \
                 patch('astra.invoke',return_value=dict(approved(),video=verdict['video'])), \
                 patch('sequence.commit',return_value=(earlier,'edit',8)) as commit:
                tools.run(self.p,earlier,seq,dict(attempt(),start=1,end=8),'flicker',self.stop,
                          lambda **kw:None,'tone',1)
                self.assertEqual(commit.called,accepted)
        changed=tone(-1)
        changed['steps'][0]['keys'][2][1]+=8
        self.assertFalse(tools.stationary_tone(changed,seq,still,metrics['track']))
        still[4][0,0]=0
        self.assertFalse(tools.stationary_tone(tone(-1),seq,still,metrics['track']))

    def test_composed_tool_and_protected_area(self):
        keys=[[2,80,60,0,0,28,.75],[6,96,60,0,0,28,.75]]
        program=dict(tool(),steps=[dict(op='tone',anchor='manual',keys=keys),
            dict(op='protect',anchor='manual',keys=[[2,80,60,0,0,6,1],[6,96,60,0,0,6,1]])])
        out,_=self.play(program)
        np.testing.assert_array_equal(out[4][60,88],self.seq[4][60,88])
        self.assertGreater(out[4][60,76,0],self.seq[4][60,76,0])
        for op,dx in [('push',6),('scale',0),('clone',35)]:
            step=dict(op=op,anchor='manual',keys=[[2,88,60,dx,0,20,.9],[6,104,60,dx,0,20,.9]])
            out,_=self.play(dict(tool(),steps=[step]))
            self.assertFalse(np.array_equal(out[3],self.seq[3]))
            np.testing.assert_array_equal(out[3][82:],self.seq[3][82:])

    def test_clone_validates_resolved_donor_on_every_frame(self):
        for n,im in self.seq.items():
            im[:]=0
            im[:,0]=100
            im[46:55,28:37]=255
        for anchor,dx,final in [('light',-42,-42),  # snapped donor x=-10
                                ('manual',-38,-38),  # donor center inside, disk outside
                                ('manual',-20,20)]:  # interpolation collapses the offset
            step=dict(op='clone',anchor=anchor,keys=[[2,43,50,dx,0,10,1],[6,43,50,final,0,10,1]])
            with self.subTest(anchor=anchor,dx=dx),self.assertRaisesRegex(ValueError,'Clone donor'):
                self.play(dict(tool(),steps=[step]))

    def test_invalid_programs_are_inert(self):
        step=tool()['steps'][0]
        for change in [dict(op='exec'),dict(path='../another'),dict(anchor='unknown'),
                       dict(keys=[[1,25,66,0,65,14,1]]),dict(keys=[[2,25,66,0,65,14,float('nan')]]),
                       dict(keys=[[2,25,66,0,65,14,True]]),dict(keys=[[2,25,66,0,65,99999,1]]),
                       dict(keys=[[2,5,25,0,65,14,1]])]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.play(dict(tool(),steps=[dict(step,**change)]))
        with self.assertRaises(ValueError):
            self.play(dict(tool(),steps=[step]*7))
        self.seq[4][:]=0
        with self.assertRaisesRegex(ValueError,'landmark'):
            self.play(tool())
        self.stop.set()
        with self.assertRaisesRegex(ValueError,'Stopped'):
            self.play(tool())

    def test_player_auto_builds_exports_and_reverts(self):
        assets=self.p/'assets'
        assets.mkdir()
        path=assets/'prop.mp4'
        video=cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*'mp4v'),24,(240,180))
        for im in self.seq.values():
            video.write(im)
        video.release()
        self.m.update(source='assets/prop.mp4',size=path.stat().st_size,mtime=path.stat().st_mtime_ns,
                      name=path.name,request=dict(focus='Round the flat end',references=[],ranges=[[2,6]]))
        studio.save(self.p,self.m)
        (self.p/'sheets').mkdir()
        studio.sheet(self.p/'sheets/00001.jpg',list(self.seq.items()))
        session=persistent.Session(self.p,Lock())
        calls=[]
        def invoke(folder,images,prompt,fields,stop,**kw):
            calls.append(folder.name)
            if folder.name=='plan':return dict(repairs=[dict(kind='detail',passes=2,instruction='')])
            if folder.name=='review':return dict(diagnosis('uncertain'),video=approved()['video'])
            if folder.name=='detail':return dict(diagnosis(),video=approved()['video'])
            if folder.name=='tool':
                self.assertTrue(all(i.is_file() for i in images))
                return tool()
            if folder.name=='comparison':
                self.assertEqual(kw['movie']['count'],7)
                return approved()
            raise AssertionError(folder)
        with patch('astra.invoke',side_effect=invoke),patch.object(persistent,'MODEL',self.p/'missing'):
            job=session.start(studio.load(self.p),dict(mode='auto',start=1,end=7),'player')
            state=self.finish(session)
        self.assertEqual(calls,['plan','review','detail','tool','comparison'],state['message'])
        audit=json.loads((self.p/'runs'/(job['job']+'.json')).read_text())
        row,=audit['attempts']
        self.assertEqual(row['wide']['action'],'uncertain')
        self.assertEqual(row['plan']['action'],'custom')
        self.assertEqual(state['samples'],21)
        self.assertEqual((state['kept'],state['passes'],state['flags']),(5,1,[]),state['message'])
        self.assertEqual(studio.probe(self.p/'exports'/state['output']),('24',7))
        recipe=self.p/'runs'/job['job']/'section-1/pass-1/tool.json'
        m=studio.load(self.p)
        edit,=m['edits']
        self.assertEqual((edit['start'],edit['end'],edit['status']),(2,6,'applied'))
        self.assertEqual(edit['checks']['plan']['recipe'],json.loads(recipe.read_text()))
        self.assertNotIn(str(self.p),recipe.read_text())
        self.assertTrue(any('custom tool' in line['text'] for line in state['activity']))
        original=studio.decide(self.p,edit['id'],'original',m['revision'])
        self.assertFalse(studio.index(original))

    def test_flicker_uses_next_pass_and_never_reuses_failed_pixels(self):
        reject=dict(decision='reject',confidence='high',reason='Single-frame pop',failure='isolated-flicker')
        for limit in (1,2):
            events=[]
            with patch('astra.timeline',return_value=self.seq),patch('astra.review',return_value=diagnosis('redraw')), \
                 patch('astra.redraw',return_value=self.seq[4]) as draw, \
                 patch('astra.composite',return_value=np.zeros_like(self.seq[4])), \
                 patch('astra.verify',return_value=reject),patch('shot_tool.design',return_value=tool()) as build, \
                 patch('shot_tool.verify',return_value=dict(approved(),decision='worse')) as check:
                astra.run(self.p,self.m,2,6,False,None,self.stop,lambda **kw:events.append(kw),'demo',limit,'tip')
            self.assertEqual(draw.call_count,1)
            self.assertEqual(build.call_count,limit-1)
            self.assertEqual([e['record']['turn'] for e in events if 'record' in e],list(range(1,limit+1)))
            if limit==2:
                np.testing.assert_array_equal(check.call_args.args[2][4][77:],frame(4)[77:])
            self.assertEqual(studio.load(self.p)['revision'],self.m['revision'])

    def test_motion_feedback_dispatches_tool_and_requires_strong_approval(self):
        with patch('astra.timeline',return_value=self.seq),patch('sequence.inspect',return_value=dict(diagnosis(),target=4)), \
             patch('shot_tool.design',return_value=tool()),patch('shot_tool.verify',return_value=dict(approved(),confidence='medium')) as check:
            why=sequence.run(self.p,self.m,2,6,False,None,self.stop,lambda **kw:None,'demo',1,'shape')
        self.assertIn('needs review',why)
        check.assert_called_once()
        self.assertFalse(studio.load(self.p)['edits'])

    def test_verifier_distinguishes_section_from_context_and_changed_span(self):
        seq={n:frame(n) for n in range(1,16)}
        track={n:dict(box=[105,52,22,20]) for n in (7,8)}
        record=dict(attempt(),start=4,end=12)
        with patch('astra.invoke',return_value=dict(approved(),video=dict(first=1,last=15,samples=15))) as invoke, \
             patch('astra.sheets',return_value=[]) as sheets:
            tools.verify(self.p,seq,seq,'24',track,'round the tip',record,self.stop)
        self.assertIn('only within F4–F12 inclusive',invoke.call_args.args[2])
        self.assertEqual(invoke.call_args.kwargs['movie']['count'],15)
        for call in sheets.call_args_list:
            self.assertEqual(list(call.args[1]),list(range(2,15)))

    def test_invalid_box_flags_one_section_and_finishes_the_next(self):
        m=dict(self.m,count=25)
        studio.save(self.p,m)
        seq={n:frame(n) for n in range(1,26)}
        for box in ([],[241,12,30,30],[50,50,4,10],[239,179,15,12]):
            session=persistent.Session(self.p,Lock())
            with self.subTest(box=box),patch.object(persistent,'MODEL',self.p/'missing'), \
                 patch('astra.timeline',return_value=seq),patch('shot_tool.design') as build, \
                 patch('astra.review',side_effect=[dict(diagnosis(),box=box),diagnosis('clean')]), \
                 patch('persistent.export',return_value=self.p/'done.mp4'):
                session.start(m,dict(mode='astra',start=1,end=25))
                state=self.finish(session)
                self.assertEqual(state['passes'],2)
                flag,=state['flags']
                self.assertIn('Invalid',flag['reason'])
                self.assertEqual((flag['start'],flag['end']),(1,12))
                build.assert_not_called()

    def test_diagnosis_includes_stationary_target_outside_motion_crop(self):
        for im in self.seq.values():
            im[30:60,4:12]=255
        self.assertGreater(sequence.framing(self.seq)[0],12)
        plan=dict(diagnosis(),target=4,box=[2,24,20,40])
        with patch('motion.clip',return_value={}) as clip,patch('astra.invoke',return_value=plan) as review:
            result=sequence.inspect(self.p,self.seq,self.m,2,6,'left edge',self.stop)
        self.assertIn('custom',review.call_args.args[3]['action'])
        self.assertEqual(result['box'],[2,24,20,40])
        np.testing.assert_array_equal(clip.call_args.args[1][4],self.seq[4])
        candidate={n:im.copy() for n,im in self.seq.items()}
        candidate[4][30:60,4:12]=200
        with patch('motion.clip',return_value=dict(path='video')) as compare, \
             patch('sequence.turn_motion.screen',return_value={}),patch('astra.invoke',return_value=approved()):
            sequence.inspect(self.p,self.seq,self.m,2,6,'left edge',self.stop,candidate)
        np.testing.assert_array_equal(compare.call_args.args[3][4],candidate[4])

    def test_custom_commit_rechecks_whole_sequence_before_claiming_clean(self):
        updated,_=self.play(tool())
        saved=dict(self.m,revision='new')
        for action in ('clean','smooth'):
            events=[]
            fresh=dict(diagnosis(action),issue='Foot still slips')
            with self.subTest(action=action),patch('astra.timeline',side_effect=[self.seq,updated]), \
                 patch('sequence.inspect',side_effect=[dict(diagnosis(),target=4),fresh]) as inspect, \
                 patch('shot_tool.design',return_value=tool()),patch('shot_tool.verify',return_value=approved()), \
                 patch('sequence.commit',return_value=(saved,'edit',5)):
                result=sequence.run(self.p,self.m,2,6,False,None,self.stop,
                                    lambda **kw:events.append(kw),'test',2,'tip')
                self.assertIs(inspect.call_args.args[1],updated)
                self.assertIs(inspect.call_args.args[2],saved)
                kept,=[e for e in events if 'record' in e]
                self.assertEqual(kept['kept'],5)
                self.assertEqual(kept['record']['recheck'],fresh)
                self.assertEqual(result,'Astra found no further defect' if action=='clean' else
                                 'Needs visual input · Foot still slips')

    def test_cut_inside_selection_blocks_both_reviewers(self):
        self.seq[4][:]=255
        for engine in (astra,sequence):
            events=[]
            with self.subTest(engine=engine),patch('astra.timeline',return_value=self.seq), \
                 patch('astra.review',return_value=diagnosis()), \
                 patch('sequence.inspect',return_value=dict(diagnosis(),target=4)), \
                 patch('shot_tool.design') as build:
                reason=engine.run(self.p,self.m,2,6,False,None,self.stop,
                                  lambda **kw:events.append(kw),'cut',2,'shape')
                self.assertIn('Possible cut',reason)
                build.assert_not_called()
                self.assertEqual(sum('record' in event for event in events),1)
                self.assertFalse(studio.load(self.p)['edits'])

    def test_motion_recheck_uses_accepted_frames_and_remaining_budget(self):
        motion=dict(diagnosis('smooth'),rebuild=[])
        fresh=dict(diagnosis(),target=4,video=approved()['video'])
        del fresh['frame']
        score=dict(score=1,peak=.2,peakFrame=4)
        edited={n:cv.add(im,(2,2,2,0)) if 2<n<6 else im for n,im in self.seq.items()}
        for limit in (1,2):
            events=[]
            with self.subTest(limit=limit),patch('astra.timeline',side_effect=[self.seq,edited]), \
                 patch('sequence.tempo.detect',return_value=None), \
                 patch('sequence.inspect',side_effect=[motion,approved(),fresh]), \
                 patch('sequence.measures',side_effect=[score,dict(score,score=.8)]), \
                 patch('sequence.candidate',return_value=edited) as adjust, \
                 patch('sequence.commit',return_value=(self.m,'edit',3)), \
                 patch('shot_tool.design',return_value=tool()) as build, \
                 patch('shot_tool.verify',return_value=dict(approved(),decision='worse')):
                reason=sequence.run(self.p,self.m,2,6,False,None,self.stop,
                                    lambda **kw:events.append(kw),'motion',limit,'tip')
                rows=[e['record'] for e in events if 'record' in e]
                self.assertEqual([r['turn'] for r in rows],list(range(1,limit+1)),reason)
                adjust.assert_called_once()
                self.assertEqual(build.call_count,limit-1)
                self.assertIn('video',rows[0]['recheck'])
                if limit==2:
                    self.assertIs(build.call_args.args[1],edited)
                    self.assertEqual(rows[1]['plan']['frame'],4)
                    self.assertNotIn('video',rows[1]['plan'])

    def test_custom_writes_partition_overlapping_motion_sections(self):
        for size in range(4,25):
            for end in range(4,55):
                sections=[(0,span) for span in sequence.review_ranges(1,end,size)]
                ranges=[persistent.writable_range(sections,i) for i in range(len(sections))]
                self.assertEqual([n for a,b in ranges for n in range(a,b+1)],list(range(1,end+1)))
                self.assertTrue(all(a<b for a,b in ranges))
        sections=[(0,(1,12)),(0,(11,22)),(1,(27,36))]
        self.assertEqual([persistent.writable_range(sections,i) for i in range(3)],
                         [(1,11),(12,22),(27,36)])
        seq={n:frame(n) for n in range(9,25)}
        with patch('astra.timeline',return_value=seq),patch('sequence.inspect',return_value=dict(diagnosis(),frame=15)), \
             patch('shot_tool.run',return_value='done') as run:
            sequence.run(self.p,dict(self.m,count=25),11,22,False,None,self.stop,
                         lambda **kw:None,'job',2,'tone',2,custom_range=(12,22))
        self.assertIn(11,run.call_args.args[2])
        row=run.call_args.args[3]
        self.assertEqual((row['start'],row['end']),(12,22))

    def test_unreviewable_clip_never_reaches_planning(self):
        m=dict(self.m,width=7680,height=4320,request=dict(focus='tip',references=[]))
        session=persistent.Session(self.p,Lock())
        with patch('astra.plan_repairs') as plan,self.assertRaisesRegex(ValueError,'memory limit'):
            session.start(m,dict(mode='auto',start=1,end=7))
        plan.assert_not_called()
        self.assertFalse(session.status()['running'])

    def test_detail_sections_never_strand_a_pose(self):
        for length in range(2,130):
            spans=persistent.visual_ranges(dict(self.m,count=140),4,3+length,'astra',False)
            self.assertTrue(all(2<=b-a+1<=passes.DETAIL_FRAMES for a,b in spans))
            self.assertEqual([n for a,b in spans for n in range(a,b+1)],list(range(4,4+length)))
        self.assertEqual(persistent.visual_ranges(self.m,4,4,'astra',False),[(4,4)])

    def test_detail_keeps_single_poses_when_memory_requires_them(self):
        for height,count,expected in [(3456,3,[(1,1),(2,3)]),(4096,2,[(1,1),(2,2)])]:
            m=dict(self.m,width=6144,height=height,count=count)
            studio.save(self.p,m)
            with self.subTest(height=height),patch.object(persistent,'MODEL',self.p/'missing'), \
                 patch('persistent.export',return_value=self.p/'done.mp4'), \
                 patch('astra.run',return_value='Astra found no further defect') as detail:
                session=persistent.Session(self.p,Lock())
                session.start(m,dict(mode='astra',start=1,end=count))
                self.finish(session)
                self.assertEqual([c.args[2:4] for c in detail.call_args_list],expected)
                with self.assertRaises(ValueError):
                    persistent.visual_ranges(m,1,count,'gaze',False)

    def test_long_feedback_plans_only_the_selection_and_keeps_original_request(self):
        saved=dict(focus='Earlier issue',references=[],ranges=[[1,4]])
        m=dict(self.m,count=130,request=saved)
        studio.save(self.p,m)
        (self.p/'sheets').mkdir()
        for n in range(1,131,25):
            (self.p/'sheets'/f'{n:05}.jpg').touch()
        for note,kind,end in [('Try another round on the footfall stutter','motion',124),
                              ('Make the tip circular','detail',29)]:
            options=passes.request_pass(m,dict(start=5,end=end,note=note))
            self.assertEqual(options['mode'],'auto')
            session=persistent.Session(self.p,Lock())
            choice=dict(kind=kind,passes=4,instruction='')
            with patch('astra.invoke',return_value=dict(repairs=[choice])) as plan, \
                 patch.object(persistent,'MODEL',self.p/'missing'), \
                 patch('persistent.export',return_value=self.p/'done.mp4'), \
                 patch('sequence.run',return_value='Astra found no further defect') as motion, \
                 patch('astra.run',return_value='Astra found no further defect') as detail:
                session.start(m,options,'player')
                self.finish(session)
                self.assertIn(note,plan.call_args.args[2])
                self.assertIn(f'[[5, {end}]]',plan.call_args.args[2])
                self.assertEqual([c.args[2:4] for c in motion.call_args_list],[(5,124)] if kind=='motion' else [])
                self.assertEqual([c.args[2:4] for c in detail.call_args_list],[(5,16),(17,29)] if kind=='detail' else [])
                self.assertEqual(studio.load(self.p)['request'],saved)
        self.assertEqual(passes.request_pass(m,dict(start=1,end=52,note='Eyes should be round'))['mode'],'gaze')
        self.assertEqual(passes.request_pass(m,dict(start=1,end=52,note='Round',smooth=True))['mode'],'sequence')

    def test_failed_tracking_retries_from_source_and_stops_at_budget(self):
        bad=tool()
        bad['steps'][0]['keys'][0][1]=20
        records=[]
        with patch('shot_tool.design',side_effect=[bad,tool()]) as design, \
             patch('shot_tool.verify',return_value=dict(approved(),decision='worse')) as check:
            tools.run(self.p,self.m,self.seq,attempt(),'',self.stop,
                      lambda **kw:records.append(kw),'test',2)
        self.assertIn('trackingError',design.call_args.args[-2])
        self.assertEqual([e['record']['turn'] for e in records if 'record' in e],[1,2])
        check.assert_called_once()
        self.assertEqual(studio.load(self.p),self.m)

    def test_no_repeat_of_identical_rejected_tool_or_unsafe_motion(self):
        for safe in (True,False):
            with patch('shot_tool.design',side_effect=lambda *a:tool()) as design, \
                 patch('recovery.preservation',return_value=dict(safe=safe)), \
                 patch('recovery.reason',return_value='motion lost'), \
                 patch('shot_tool.verify',return_value=dict(approved(),decision='worse')) as check:
                tools.run(self.p,self.m,self.seq,attempt(),'',self.stop,lambda **kw:None,
                          'test',4)
            self.assertEqual((design.call_count,check.call_count),(2,1) if safe else (1,0))
            self.assertEqual(studio.load(self.p),self.m)

    def test_failed_comparison_keeps_the_attempt_in_the_saved_audit(self):
        for error in (ValueError('Incomplete coverage'),OSError('Disconnected')):
            session=persistent.Session(self.p,Lock())
            wide=dict(diagnosis('uncertain'),video=approved()['video'])
            with self.subTest(error=error),patch.object(persistent,'MODEL',self.p/'missing'), \
                 patch('astra.timeline',return_value=self.seq),patch('astra.review',side_effect=[wide,diagnosis()]), \
                 patch('shot_tool.design',return_value=tool()),patch('shot_tool.verify',side_effect=error):
                session.start(self.m,dict(mode='astra',start=2,end=6))
                state=self.finish(session,exported=False)
                audit=json.loads((self.p/'runs'/(state['job']+'.json')).read_text())
                self.assertEqual((audit['passes'],audit['samples']),(1,7))
                row,=audit['attempts']
                self.assertEqual(row['error'],str(error))
                self.assertEqual(row['wide'],wide)
                self.assertEqual(row['plan']['recipe']['tool'],tool())
                self.assertEqual(len(row['metrics']['track']),5)
                self.assertFalse(studio.load(self.p)['edits'])

    def test_reject_incomplete_coverage_changed_revision_or_stop(self):
        with patch('astra.invoke',return_value=dict(approved(),video={})),self.assertRaisesRegex(ValueError,'Incomplete'):
            tools.verify(self.p,self.seq,self.seq,'24',{4:dict(box=[12,20,30,40])},'',attempt(),self.stop)
        def change(*args):
            studio.save(self.p,self.m.copy())
            return approved()
        with patch('shot_tool.design',return_value=tool()),patch('shot_tool.verify',side_effect=change), \
             self.assertRaisesRegex(ValueError,'Project changed'):
            tools.run(self.p,self.m,self.seq,attempt(),'',self.stop,lambda **kw:None,'demo',1)
        self.assertFalse(studio.load(self.p)['edits'])
