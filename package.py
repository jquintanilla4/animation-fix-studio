"""Build separate directory drafts and a local marketplace artifact."""
import json
import argparse
import os
from urllib.parse import urlsplit
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def bundle(name, files, base=Path('.'), remote=None):
    output = Path('releases') / name
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output,'w',compression=ZIP_DEFLATED) as out:
        out.write('LICENSE', 'LICENSE')
        for path in sorted(files):
            if path.is_symlink():
                raise ValueError(path)
            out.write(path,path.relative_to(base))
        if remote:
            out.writestr('mcp.json',json.dumps({
                '$schema':'https://agent-plugins.org/schemas/1.0.0/mcp.schema.json',
                'mcpServers':{'animation-review':{'type':'streamable-http','url':remote,
                              'extensions':{'com.openai':{'auth':{'type':'none'}}}}}},indent=2))
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        print(output,len(archive.namelist()),'files')


if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    parser=argparse.ArgumentParser()
    parser.add_argument('--review-url',help='HTTPS endpoint for the deployed stateless ChatGPT review card')
    parser.add_argument('--chat-only',action='store_true',help='Build only the ChatGPT plugin archive')
    args=parser.parse_args()
    url=args.review_url
    if url:
        parsed=urlsplit(url)
        if (parsed.scheme!='https' or not parsed.hostname or parsed.username is not None or
                parsed.query or parsed.fragment or parsed.path!='/mcp'):
            parser.error('Supply the HTTPS /mcp URL without credentials or parameters.')
    # Share motion analysis and project retention with the standalone chat helper.
    for filename in ('trajectory.py','cadence.py','tempo.py','recovery.py','turn.py','projection.py','halo.py','coat.py','refinement.py','project_history.py'):
        source=Path('plugins/animation-fix/scripts')/filename
        target=Path('plugins/animation-fix-chat/skills/repair-animation/scripts')/filename
        if not target.exists() or source.read_bytes()!=target.read_bytes():
            target.write_bytes(source.read_bytes())
    shared=[Path('.agents/plugins/marketplace.json'),Path('README.md'),Path('package.py'),
            Path('tests/test_studio.py'),Path('tests/test_motion.py'),Path('tests/test_feedback.py'),Path('tests/test_tempo.py'),Path('tests/test_recovery.py'),
            Path('tests/test_halo.py'),Path('tests/test_coat.py'),Path('tests/test_refinement.py'),Path('tests/test_history.py'),Path('tests/test_chat_runtime.py'),Path('tests/review_card.js')]
    shared.extend(p for p in Path('chatgpt-ui').iterdir() if p.suffix in {'.py','.html','.txt'})
    for name in ['animation-fix-chat','animation-fix']:
        base=Path('plugins')/name
        manifest=base/'plugin.json'
        if not manifest.exists():
            manifest=base/'.codex-plugin/plugin.json'
        version=json.loads(manifest.read_text())['version']
        paths=[p for p in base.rglob('*') if p.is_file() and
               (p.name in {'run','requirements.txt','SKILL.md','plugin.json'}
                or p.suffix in {'.js','.html','.css','.py'})]
        bundle(f'{name}-{version}.zip',paths,base)
        if url and name=='animation-fix-chat':
            bundle(f'{name}-ui-{version}.zip',paths,base,url)
        if args.chat_only:
            break
        shared+=paths
    if not args.chat_only:
        bundle(f'animation-fix-studio-{version}.zip',shared)
