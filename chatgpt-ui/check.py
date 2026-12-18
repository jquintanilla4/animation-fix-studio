"""Exercise the real MCP transport in memory without uploading or fetching files."""
import asyncio
from server import app,uri
from mcp.shared.memory import create_connected_server_and_client_session


async def check():
    async with create_connected_server_and_client_session(app) as client:
        tools={t.name:t for t in (await client.list_tools()).tools}
        assert set(tools)=={'open_animation_studio','open_animation_clip','open_animation_review'}
        for name,tool in tools.items():
            assert tool.meta['ui']['resourceUri']==uri
            assert tool.annotations.readOnlyHint
        resource,=(await client.read_resource(uri)).contents
        assert resource.mimeType=='text/html;profile=mcp-app' and 'sendFollowUpMessage' in resource.text
        initial=await client.call_tool('open_animation_studio',{})
        assert initial.structuredContent==dict(stage='new')
        file=dict(file_id='file-123',download_url='https://example.invalid/secret')
        for name,field,stage in [('open_animation_clip','source','source'),('open_animation_review','comparison','review')]:
            assert tools[name].meta['openai/fileParams']==[field]
            args={field:file,'revision':'b'*32,'count':121,'fps':24,'frame':50,'ranges':[[50,69],[74,79]]}
            if stage=='review':
                args.update(review_notes='Check the gaze',changed_frames=26)
            result=await client.call_tool(name,args)
            assert not result.isError and result.meta['fileId']==file['file_id']
            data=result.structuredContent
            assert data['stage']==stage and data['frame']==50 and data['ranges']==args['ranges']
            assert 'secret' not in str(result)
            for bad in (dict(revision='old'),dict(frame=122),dict(ranges=[[51,50]])):
                assert (await client.call_tool(name,{**args,**bad})).isError
        print('Studio, clip and review tools, range validation and private grants OK')


asyncio.run(check())
