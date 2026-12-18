"""Exercise both plugin entry points using disposable workspaces."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_studio import clip, studio
import project_history as history
import review

CHAT = Path(__file__).resolve().parents[1]/'plugins/animation-fix-chat/skills/repair-animation/scripts/repair.py'


class ProjectHistory(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.projects = self.root/'projects'
        self.projects.mkdir()
        self.source = self.root/'upload.mp4'
        clip(self.source)

    def chat(self, name, *args):
        return subprocess.run([sys.executable, '-B', CHAT, self.projects/name, *args],
                              capture_output=True, text=True, check=True)

    def test_chat_start_refresh_and_failed_start(self):
        original = self.source.read_bytes()
        for name in 'abcd':
            self.chat(name, 'start', self.source)
        # An edited older project becomes recent without changing its directory.
        self.chat('a', 'flag', '2', 'Revisit')
        with self.assertRaises(subprocess.CalledProcessError):
            self.chat('failed', 'start', self.root/'missing.mp4')
        self.assertEqual(sorted(p.name for p in self.projects.iterdir()), list('abcd'))
        self.chat('e', 'start', self.source)
        self.assertEqual(sorted(p.name for p in self.projects.iterdir()), list('acde'))
        self.assertEqual(self.source.read_bytes(), original)
        self.chat('a', 'finish')
        self.assertEqual(studio.probe(self.projects/'a/repaired.mp4'), ('24000/1001', 12))

    def test_scope_and_protected_projects(self):
        # Identical filenames alone must never authorize removal.
        unrelated = self.projects/'unrelated'
        unrelated.mkdir()
        (unrelated/'source.mp4').write_bytes(b'private')
        (unrelated/'changes.json').write_text('{"edits":[]}')
        (self.projects/'link').symlink_to(unrelated, target_is_directory=True)
        folders = []
        for i in range(8):
            p = self.projects/str(i)
            p.mkdir()
            (p/history.MARKER).write_text(history.CHAT)
            (p/'source.mp4').write_bytes(b'clip')
            (p/'changes.json').write_text('{"edits":[]}')
            folders.append(p)
        (folders[0]/'notes.txt').write_text('user notes')
        (folders[1]/'changes.json').write_text('{"edits":[{"status":"pending"}]}')
        (folders[2]/'motion.mp4').symlink_to(self.source)
        for i, p in enumerate(folders):
            for f in [p, *p.iterdir()]:
                if not f.is_symlink():
                    os.utime(f, (100+i, 100+i))
        with history.in_use(folders[3]):
            history.retain(folders[-1], history.CHAT)
            self.assertTrue(all(p.exists() for p in folders))
        history.retain(folders[-1], history.CHAT)
        self.assertFalse(folders[3].exists())
        self.assertTrue(all(p.exists() for p in folders[:3]+folders[4:]))
        self.assertTrue((self.projects/'link').is_symlink())
        self.assertEqual((unrelated/'source.mp4').read_bytes(), b'private')
        self.assertTrue(self.source.exists())

    def test_desktop_scan_uses_trash_and_nested_activity(self):
        for name in 'abcd':
            studio.scan(self.projects/name, self.source, automatic=True)
        nested = self.projects/'a/sheets/00001.jpg'
        nested.touch()
        with patch.object(history, 'trash_desktop', side_effect=FileNotFoundError('No Trash in test')) as trash:
            studio.scan(self.projects/'e', self.source, automatic=True)
        trash.assert_called_once_with(self.projects/'b')
        self.assertEqual(len(list(self.projects.iterdir())), 5)
        self.assertTrue(nested.is_file())
        self.assertEqual(json.loads((self.projects/'e/project.json').read_text())['source'], 'assets/upload.mp4')
        with patch.object(Path,'cwd',return_value=self.root):
            self.assertEqual([p.name for p,_ in review.recent_projects()],list('eadc'))

    def test_recent_projects_only_offers_independent_managed_players(self):
        with patch.object(Path,'cwd',return_value=self.root):
            self.assertEqual(review.recent_projects(),[])
            p=self.projects/'shot'
            studio.scan(p,self.source,automatic=True)
            (self.projects/'link').symlink_to(p,target_is_directory=True)
            lab=self.projects/'lab'
            lab.mkdir()
            (lab/history.MARKER).write_text(history.DESKTOP)
            before=(p/'project.json').read_bytes()
            (found,info),=review.recent_projects()
            self.assertEqual(found,p)
            self.assertEqual(info['revision'],studio.load(p)['revision'])
            self.assertEqual(info['name'],self.source.name)
            self.assertNotIn(str(self.root),json.dumps(info))
            self.assertEqual((p/'project.json').read_bytes(),before)
            (p/history.MARKER).unlink()
            self.assertEqual(review.recent_projects(),[])
            (p/history.MARKER).write_text(history.DESKTOP)
            with studio.update(p) as m:
                m['source']=str(self.source)
            self.assertEqual(review.recent_projects(),[])
