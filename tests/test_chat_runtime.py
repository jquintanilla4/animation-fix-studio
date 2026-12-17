"""Offline regression tests for the ChatGPT CLI's private dependency cache."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]/'plugins/animation-fix-chat/skills/repair-animation/scripts'
spec = importlib.util.spec_from_file_location('media_runtime', SCRIPTS/'media_runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class MediaRuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for mock in (patch.object(runtime.tempfile, 'gettempdir', return_value=tmp.name),
                     patch.object(sys, 'path', sys.path.copy())):
            mock.start()
            self.addCleanup(mock.stop)

    def test_working_environment_does_not_install(self):
        with patch.object(runtime, 'find_spec', return_value=object()), patch.object(subprocess, 'run') as run:
            runtime.ensure_media()
            run.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_missing_opencv_installs_once_and_reuses_verified_target(self):
        def command(args, **kw):
            if 'pip' in args:
                self.assertEqual(args[:3], [sys.executable, '-m', 'pip'])
                self.assertIn('--only-binary=:all:', args)
                self.assertTrue(any(a.startswith('opencv-python-headless') for a in args))
                dest = Path(args[args.index('--target')+1])
                dest.mkdir()
                (dest/'example').write_text('installed')
            else:
                self.assertIn('import cv2, numpy', args[-2])
        with patch.object(runtime, 'find_spec', side_effect=lambda name: None if name=='cv2' else object()), \
                patch.object(subprocess, 'run', side_effect=command) as run:
            runtime.ensure_media()
            first = sys.path.pop(0)
            self.assertEqual((Path(first)/'example').read_text(), 'installed')
            runtime.ensure_media()
            self.assertEqual(sys.path[0], first)
            self.assertEqual(run.call_count, 2)

    def test_failed_install_does_not_publish_partial_cache(self):
        before = sys.path.copy()
        with patch.object(runtime, 'find_spec', return_value=None), \
                patch.object(subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'pip')):
            with self.assertRaisesRegex(RuntimeError, 'Automatic OpenCV setup failed'):
                runtime.ensure_media()
        self.assertEqual(sys.path, before)
        self.assertEqual([f.name for f in self.root.rglob('*') if f.is_file()], ['install.lock'])

    def test_help_needs_no_site_packages(self):
        subprocess.run([sys.executable, '-BS', SCRIPTS/'repair.py', '--help'], check=True, capture_output=True)
