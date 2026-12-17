"""Limit plugin-owned history in one workspace. No scheduler or global state."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys

KEEP = 4
MARKER = '.animation-fix-project'
CHAT = 'animation-fix-chat-v1'
DESKTOP = 'animation-fix-desktop-v1'


def managed(project, kind):
    marker = project / MARKER
    return (not project.is_symlink() and project.is_dir() and
            not marker.is_symlink() and marker.is_file() and
            marker.read_text().strip() == kind)


@contextmanager
def in_use(project):
    """A running command or player prevents eviction, even between writes."""
    marker = project / MARKER
    if marker.is_symlink() or not marker.is_file():
        yield
        return
    with marker.open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        yield


def modified(folder):
    # Nested exports and edits need not change the project directory timestamp.
    stamp = folder.stat().st_mtime_ns
    for child in folder.iterdir():
        if child.is_symlink() or child.name in ('.DS_Store', '__pycache__'):
            continue
        stamp = max(stamp, modified(child) if child.is_dir() else child.stat().st_mtime_ns)
    return stamp


def discard_chat(project):
    # Chat workspaces have no system Trash. Only remove the helper's flat files.
    files = list(project.iterdir())
    if any(f.is_symlink() or not f.is_file() for f in files):
        return False
    log = project / 'changes.json'
    if not log.is_file() or not (project / 'source.mp4').is_file():
        return False
    data = json.loads(log.read_text())
    edits = data['edits']
    if any(e['status'] == 'pending' for e in edits):
        return False
    if any(r['status'] == 'reviewing' for r in data.get('feedback', [])):
        return False
    allowed = {MARKER, 'source.mp4', 'changes.json', 'check.mp4', 'motion.mp4',
               'comparison.mp4', 'repaired.mp4'}
    allowed.update(e['id'] + '.png' for e in edits if re.fullmatch('[0-9a-f]{12}', e['id']))
    if any(f.name not in allowed and not re.fullmatch(r'F[0-9]+\.png', f.name) for f in files):
        return False
    for f in files:
        if f.name != MARKER:
            f.unlink()
    (project / MARKER).unlink()
    project.rmdir()
    return True


def trash_desktop(project):
    runs = project / 'runs'
    if runs.is_symlink():
        return False
    if runs.is_dir():
        last = max(runs.glob('*.json'), key=lambda f: f.stat().st_mtime_ns, default=None)
        if last and (last.is_symlink() or json.loads(last.read_text()).get('running')):
            return False
    # Never fall back to permanent deletion on desktop.
    command = ['/usr/bin/trash'] if sys.platform == 'darwin' else ['gio', 'trash']
    subprocess.run([*command, str(project)], check=True)
    return True


def retain(current, kind, *, register=False):
    """Register only successful starts. Never sweep arbitrary sibling folders."""
    if current.parent.name != 'projects' or current.parent.is_symlink() or current.is_symlink():
        return
    try:
        if register:
            with (current / MARKER).open('x') as marker:
                marker.write(kind + '\n')
        if not managed(current, kind):
            return
        others = [p for p in current.parent.iterdir() if p != current and managed(p, kind)]
        if len(others) < KEEP:
            return
        recent = sorted(((modified(p), p) for p in others), reverse=True)
        for stamp, project in recent[KEEP-1:]:
            try:
                with (project / MARKER).open('rb') as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if not managed(project, kind) or modified(project) != stamp:
                        continue
                    removed = discard_chat(project) if kind == CHAT else trash_desktop(project)
                    action = 'Expired' if kind == CHAT else 'Moved to Trash'
                    print(action if removed else 'Deferred cleanup for', project.name, file=sys.stderr)
            except BlockingIOError:
                continue
            except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
                print('Cleanup deferred for', project.name, error, file=sys.stderr)
    except (OSError, UnicodeError) as error:
        print('Project cleanup deferred:', error, file=sys.stderr)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Add a desktop lab to the four-project history.')
    parser.add_argument('lab', type=Path)
    lab = parser.parse_args().lab
    if (lab.parent.resolve() != (Path.cwd() / 'projects').resolve() or
            lab.is_symlink() or not lab.is_dir() or lab.name.startswith('.')):
        parser.error('Choose a lab directly under this workspace’s projects directory.')
    retain(lab, DESKTOP, register=True)
