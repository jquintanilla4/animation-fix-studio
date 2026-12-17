"""Provide OpenCV and NumPy for ChatGPT media commands without changing host Python."""
import fcntl
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def ensure_media():
    if find_spec('cv2') is not None and find_spec('numpy') is not None:
        return

    # A private runtime shared across CLI calls, independent of project retention.
    cache = Path(tempfile.gettempdir()) / f'animation-fix-media-{os.getuid()}'
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if cache.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError('Unsafe media cache directory. Use a private temporary directory.')
    target = cache / f'{sys.implementation.cache_tag}-{os.uname().machine}-v1'
    with (cache / 'install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            print('Animation Fix: installing OpenCV and NumPy in the temporary runtime.', file=sys.stderr)
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                packages = Path(staging) / 'packages'
                try:
                    subprocess.run([
                        sys.executable, '-m', 'pip', 'install', '--no-input', '--quiet',
                        '--disable-pip-version-check', '--only-binary=:all:', '--no-cache-dir',
                        '--target', str(packages), 'opencv-python-headless>=4.10,<6', 'numpy>=2,<3',
                    ], cwd=staging, check=True, timeout=180)
                    # Verify the native wheels before making them visible to another command.
                    subprocess.run([sys.executable, '-I', '-c',
                                    'import sys; sys.path.insert(0, sys.argv[1]); import cv2, numpy',
                                    str(packages)], check=True, timeout=30)
                except (subprocess.SubprocessError, OSError) as error:
                    raise RuntimeError('Automatic OpenCV setup failed. This runtime needs pip and '
                                       'access to compatible OpenCV and NumPy wheels.') from error
                packages.rename(target)
    sys.path.insert(0, str(target))
