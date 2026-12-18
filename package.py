"""Build the self-hosted ChatGPT desktop plugin and its local installer source."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def bundle(name, files, base=Path('.')):
    output = Path('releases') / name
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, 'w', compression=ZIP_DEFLATED) as out:
        out.write('LICENSE', 'LICENSE')
        for path in sorted(files):
            if path.is_symlink():
                raise ValueError(path)
            out.write(path, path.relative_to(base))
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        print(output, len(archive.namelist()), 'files')


def build(chat_only=False):
    """The portable chat helper is an independent, opt-in build."""
    name = 'animation-fix-chat' if chat_only else 'animation-fix'
    base = Path('plugins') / name
    manifest = base / ('plugin.json' if chat_only else '.codex-plugin/plugin.json')
    metadata = json.loads(manifest.read_text())
    version = metadata['version']
    paths = [manifest]
    paths.extend((base / 'skills').rglob('SKILL.md'))
    if chat_only:
        paths.extend((base / 'skills/repair-animation/scripts').glob('*.py'))
    else:
        if metadata.get('requires_local_executor') is not True:
            raise ValueError('Studio requires local execution.')
        paths.extend([base / 'run', base / 'runtime.sh', base / 'runtime.lock', base / 'runtime-intel.lock', base / 'requirements.txt'])
        paths.extend((base / 'scripts').glob('*.py'))
        paths.extend(p for p in (base / 'ui').iterdir() if p.suffix in {'.html', '.css', '.js'})
    bundle(f'{name}-{version}.zip', paths, base)
    if not chat_only:
        marketplace = [Path('.agents/plugins/marketplace.json'), Path('INSTALL.md'), Path('Install Studio.command'), *paths]
        bundle(f'animation-fix-studio-{version}.zip', marketplace)


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument('--chat-only', action='store_true', help='Build only the optional portable chat helper')
    build(parser.parse_args().chat_only)
