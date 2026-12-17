"""Smoke-test the packaged SDK schema, UI resource and file handoff."""
import asyncio
from server import app,uri
from mcp.shared.memory import create_connected_server_and_client_session


async def check():
    async with create_connected_server_and_client_session(app) as client:
        tool,=(await client.list_tools()).tools
        assert tool.meta['openai/fileParams']==['comparison']
        assert tool.meta['ui']['resourceUri']==uri
        resource,=(await client.read_resource(uri)).contents
        assert resource.mimeType=='text/html;profile=mcp-app' and 'sendFollowUpMessage' in resource.text
        file=dict(file_id='file-123',download_url='https://example.invalid/secret')
        result=await client.call_tool(tool.name,dict(comparison=file,revision='b'*32,count=121,fps=24,review_notes='Review the crossing'))
        assert not result.isError and result.meta['fileId']==file['file_id']
        assert result.structuredContent==dict(revision='b'*32,count=121,fps=24,reviewNotes='Review the crossing')
        assert 'secret' not in str(result)
        assert (await client.call_tool(tool.name,dict(comparison=file,revision='stale',count=12,fps=24))).isError
        print('ChatGPT review resource and tool OK')


asyncio.run(check())
