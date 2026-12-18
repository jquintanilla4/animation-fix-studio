"""Stream a local repair request into a standalone, source-bundled project."""
import json
from fractions import Fraction
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2 as cv
import numpy as np

from project_history import DESKTOP, retain
from studio import frame_timing, require, scan, update, write_image

MAX_BYTES = 1024**3
VIDEOS = {'.mov', '.mp4', '.webm', '.m4v'}
IMAGES = {'.png', '.jpg', '.jpeg', '.webp'}


def write_upload(stream, count, path):
    with path.open('xb') as handle:
        while count:
            chunk = stream.read(min(count, 256 * 1024))
            require(chunk, 'Incomplete upload. Choose your files again.')
            handle.write(chunk)
            count -= len(chunk)


def preview_timing(stream, length):
    """Read the same frame timestamps as scan, without creating a managed project."""
    require(0 < length <= MAX_BYTES, 'Choose a video up to 1 GB.')
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'clip'
        write_upload(stream, length, path)
        try:
            rate, count, first = frame_timing(path, upload=True)
        except (sp.SubprocessError, KeyError, ZeroDivisionError) as error:
            raise ValueError('Could not read frame timing for this video.') from error
        return dict(fps=float(Fraction(rate)), count=count, first=first)


def read_upload(stream, length, staging):
    # A bounded UTF-8 manifest followed by the raw files, in order.
    require(4 < length <= MAX_BYTES + 8196, 'Choose up to 1 GB of media.')
    size = int.from_bytes(stream.read(4), 'big')
    require(0 < size <= 8192 and size + 4 < length, 'Invalid upload header.')
    data = json.loads(stream.read(size))
    focus, files = data['focus'], data['files']
    require(isinstance(focus, str) and len(focus) <= 400, 'Use up to 400 characters.')
    require(isinstance(files, list) and 1 <= len(files) <= 5, 'Choose one video and up to four references.')
    remaining = length - 4 - size
    require(remaining <= MAX_BYTES, 'Choose up to 1 GB of media.')
    paths = []
    for i, entry in enumerate(files):
        name, count = entry['name'], entry['size']
        require(isinstance(name, str) and 0 < len(name) <= 255 and not re.search(r'[/\\\x00-\x1f]', name),
                'Invalid filename.')
        suffix = Path(name).suffix.lower()
        require(suffix in VIDEOS or (i and suffix in IMAGES), 'Unsupported media type.')
        require(type(count) is int and 0 < count <= remaining, 'Invalid file size.')
        remaining -= count
        folder = staging / str(i)
        folder.mkdir()
        path = folder / name
        write_upload(stream, count, path)
        modified = entry.get('lastModified')
        if type(modified) is int and 0 < modified < 2**42:
            os.utime(path, ns=(path.stat().st_atime_ns, modified * 1_000_000))
        if suffix in VIDEOS:
            # Reject playlists and other indirect inputs before the scanner opens them.
            check = sp.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file',
                            '-format_whitelist', 'mov,matroska,webm', '-select_streams', 'V:0',
                            '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(path)],
                           capture_output=True, timeout=30)
            require(not check.returncode and check.stdout.strip(), 'Choose a playable MP4, MOV or WebM file.')
        paths.append(path)
    require(remaining == 0, 'Upload size mismatch.')
    return focus.strip(), paths, data


def marked_ranges(request, count):
    """Accept earlier single marks and combine overlaps without spanning gaps."""
    single = request.get('range')
    marks = request.get('ranges', [] if single is None else [single])
    require(isinstance(marks, list), 'Invalid frame ranges.')
    for span in marks:
        require(isinstance(span, list) and len(span) == 2 and
                all(type(n) is int for n in span) and 1 <= span[0] <= span[1] <= count,
                'Choose a valid frame range.')
    result = []
    for start, end in sorted(marks):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def reference_preview(path):
    if path.suffix.lower() in IMAGES:
        require(path.stat().st_size <= 32 * 1024**2, 'Choose a reference image under 32 MB.')
        image = cv.imread(str(path))
        require(image is not None, 'Could not read the reference image.')
        scale = min(1, 2048 / max(image.shape[:2]))
        return cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    # Only representative frames, never reference audio, go to the reviewer.
    video = cv.VideoCapture(str(path), cv.CAP_FFMPEG)
    frames = []
    try:
        count = max(1, int(video.get(cv.CAP_PROP_FRAME_COUNT)))
        for n in sorted({0, count // 2, count - 1}):
            if n:
                video.set(cv.CAP_PROP_POS_FRAMES, n)
            ok, frame = video.read()
            if ok:
                scale = min(1, 768 / max(frame.shape[:2]))
                frames.append(cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA))
    finally:
        video.release()
    require(frames, 'Could not decode the reference video.')
    return np.hstack(frames)


def create_project(stream, length):
    root = Path.cwd() / 'projects'
    require(not root.is_symlink(), 'Choose a workspace with a local projects folder.')
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        staging = Path(folder)
        focus, (source, *refs), data = read_upload(stream, length, staging)
        project = staging / 'shot'
        # Use the launcher's scanner without unreviewed detector changes. Register
        # only after all assets are ready so a failed upload cannot evict a project.
        scan(project, source, automatic=True)
        for i, ref in enumerate(refs, 1):
            folder = project / 'assets' / 'references' / str(i)
            folder.mkdir(parents=True)
            write_image(folder / 'preview.png', reference_preview(ref))
            shutil.move(ref, folder / ('original' + ref.suffix.lower()))
        with update(project) as m:
            m['request'] = dict(focus=focus, references=[r.name for r in refs])
            marks = marked_ranges(data, m['count'])
            if marks:
                m['request']['ranges'] = marks
        stem = re.sub('[^a-zA-Z0-9_-]+', '-', source.stem).strip('-')[:60] or 'shot'
        target = root / (stem + '-' + uuid4().hex[:8])
        project.rename(target)
        retain(target, DESKTOP, register=True)
        return target
