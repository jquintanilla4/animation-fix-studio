"""Exercise the local distribution and subscription boundary without API calls."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugins/animation-fix/scripts'))
import astra


class LocalReleaseTests(unittest.TestCase):
    def test_verified_subscription_only(self):
        with patch('astra.shutil.which', return_value='codex'), patch('astra.sp.run') as run, \
                patch.dict(os.environ, OPENAI_API_KEY='fake', CODEX_API_KEY='fake', OPENAI_BASE_URL='unused'):
            for code, message in [(0, b'Logged in using API key'), (0, b'Please log in with ChatGPT'),
                                  (1, b'Logged in using ChatGPT'), (0, b'')]:
                run.return_value = subprocess.CompletedProcess([], code, b'', message)
                with self.assertRaisesRegex(ValueError, 'ChatGPT'):
                    astra.subscription_client()
            run.return_value = subprocess.CompletedProcess([], 0, b'', b'Warning\nLogged in using ChatGPT\n')
            client, env = astra.subscription_client()
            self.assertEqual(client, 'codex')
            self.assertEqual(run.call_args.args[0], ['codex', 'login', 'status'])
            self.assertEqual(run.call_args.kwargs['env'], env)
            self.assertTrue({'OPENAI_API_KEY', 'CODEX_API_KEY', 'OPENAI_BASE_URL'}.isdisjoint(env))

    def test_standalone_build(self):
        # The normal build must work with no hosted card code or portable helper present.
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('package.py', 'LICENSE', 'INSTALL.md', 'Install Studio.command', '.agents/plugins/marketplace.json'):
                (root/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT/name, root/name)
            shutil.copytree(ROOT/'plugins/animation-fix', root/'plugins/animation-fix')
            subprocess.run([sys.executable, '-B', 'package.py'], cwd=root, capture_output=True, check=True)
            packages = list((root/'releases').glob('*.zip'))
            self.assertEqual(len(packages), 2)
            for path in packages:
                with ZipFile(path) as z:
                    prefix = 'plugins/animation-fix/' if 'studio-' in path.name else ''
                    names = z.namelist()
                    if prefix:
                        self.assertIn('.agents/plugins/marketplace.json', names)
                        self.assertTrue(z.getinfo('Install Studio.command').external_attr >> 16 & 0o100)
                    manifest = json.loads(z.read(prefix+'.codex-plugin/plugin.json'))
                    self.assertTrue(manifest['requires_local_executor'])
                    self.assertLessEqual(len(manifest['interface']['defaultPrompt']), 3)
                    for item in ('run','runtime.sh','runtime.lock','runtime-intel.lock','skills/repair-animation/SKILL.md','scripts/iris.py','scripts/feedback.py',
                                 'scripts/review.py','scripts/gaze.py','scripts/paired_gaze.py','scripts/blink.py','scripts/reflections.py','scripts/shot_tool.py',
                                 'ui/index.html','ui/new.html','ui/scrub.js','ui/selection.js'):
                        self.assertIn(prefix+item, names)
                    self.assertFalse(any('mcp.json' in n or 'chatgpt-ui/' in n or 'projects/' in n for n in names))


class FirstLaunchTests(unittest.TestCase):
    def setUp(self):
        import shutil
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'empty home'
        self.root.mkdir()
        self.plugin = self.root / 'test plugin'
        shutil.copytree(ROOT/'plugins/animation-fix', self.plugin)
        self.cache = self.root / 'Library/Caches/AnimationFixStudio'
        self.env = dict(HOME=str(self.root), PATH=f'{self.root}:/usr/bin:/bin')
        self.helper('uname', 'case "$1" in -s) echo Darwin ;; -m) echo arm64 ;; esac')
        self.helper('curl', """echo fetch >> "$HOME/downloads"
while [ "$1" != --output ]; do shift; done
echo 'invalid bytes' > "$2"
""")

    def helper(self, name, body):
        path = self.root / name
        path.write_text('#!/bin/sh\nset -eu\n' + body + '\n')
        path.chmod(0o700)

    def launch(self, action):
        return subprocess.run(['sh', self.plugin/'run', action], cwd=self.root, env=self.env,
                              text=True, capture_output=True, timeout=10)

    def test_reject_unverified_bootstrap_and_discard_staging(self):
        result = self.launch('new')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Checksum did not match', result.stderr)
        self.assertFalse(list(self.cache.glob('setup.*')))
        self.assertFalse(list(self.cache.glob('v1-*')))

    def test_optional_download_failure_does_not_block_or_repeat(self):
        import hashlib
        key = hashlib.sha256((self.plugin/'runtime.lock').read_bytes()).hexdigest()
        binaries = self.cache / ('v1-darwin_arm64-' + key) / 'bin'
        binaries.mkdir(parents=True)
        for tool in ('python','ffmpeg','ffprobe'):
            path = binaries / tool
            path.write_text('#!/bin/sh\nexit 0\n')
            path.chmod(0o700)
        first = self.launch('new')
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn('Standard repairs are ready', first.stderr)
        self.assertFalse((self.cache/'rife.onnx').exists())
        self.assertEqual(self.launch('new').returncode, 0)
        self.assertEqual((self.root/'downloads').read_text(), 'fetch\n')
        self.assertEqual(self.launch('setup').returncode, 0)
        self.assertEqual((self.root/'downloads').read_text(), 'fetch\nfetch\n')
