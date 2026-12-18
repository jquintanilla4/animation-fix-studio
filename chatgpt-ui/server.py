"""Stateless ChatGPT interface. The conversation workspace owns the project."""
from pathlib import Path
from typing import Annotated
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field

app=FastMCP('Animation Fix Studio',stateless_http=True,json_response=True)
uri='ui://animation-fix/studio-v4.html'
readonly=ToolAnnotations(readOnlyHint=True,destructiveHint=False,openWorldHint=False)
Revision=Annotated[str,Field(pattern=r'^[0-9a-f]{32}$')]
Count=Annotated[int,Field(ge=3)]
Rate=Annotated[float,Field(gt=0,le=1000)]
Ranges=Annotated[list[list[int]],Field(max_length=64)]
Notes=Annotated[str,Field(max_length=2400)]


class ChatFile(BaseModel):
    file_id: str
    download_url: str
    mime_type: str=''
    file_name: str=''


@app.resource(uri,mime_type='text/html;profile=mcp-app',
              meta={'ui':{'prefersBorder':True,'csp':{'connectDomains':[],
                    'resourceDomains':['https://*.oaiusercontent.com','https://chatgpt.com']}}})
def review_card() -> str:
    return Path(__file__).with_name('review.html').read_text()


def render(stage, file=None, **data):
    # File grants stay in the host. Do not echo signed URLs or download media.
    if file:
        count=data['count']
        if (not 1<=data['frame']<=count or
                any(len(r)!=2 or not 1<=r[0]<=r[1]<=count for r in data['ranges'])):
            raise ValueError('Selection outside this clip.')
    text={'new':'Choose a video here or attach it in chat.',
          'source':'Clip ready. Select optional ranges or describe a repair in chat.',
          'review':'Compare both versions here or continue editing in chat.'}[stage]
    return CallToolResult(content=[TextContent(type='text',text=text)],
                          structuredContent=dict(stage=stage,**data),
                          _meta={'fileId':file.file_id} if file else {})


@app.tool(meta={'ui':{'resourceUri':uri}},annotations=readonly)
def open_animation_studio() -> CallToolResult:
    """Open New repair when the user wants to choose a clip in the UI. No upload required to open."""
    return render('new')


@app.tool(meta={'ui':{'resourceUri':uri},'openai/fileParams':['source']},annotations=readonly)
def open_animation_clip(source:ChatFile,revision:Revision,count:Count,fps:Rate,
                        ranges:Ranges=[],frame:int=1,note:Annotated[str,Field(max_length=400)]='') -> CallToolResult:
    """Open the prepared source from Animation Fix start or state for optional frame selection. Use the verified timing and revision."""
    return render('source',source,revision=revision,count=count,fps=fps,ranges=ranges,frame=frame,note=note)


@app.tool(meta={'ui':{'resourceUri':uri},'openai/fileParams':['comparison']},annotations=readonly)
def open_animation_review(comparison:ChatFile,revision:Revision,count:Count,fps:Rate,
                          review_notes:Notes='',ranges:Ranges=[],frame:int=1,
                          changed_frames:Annotated[int,Field(ge=0)]=0,
                          applied_frames:Annotated[int,Field(ge=0)]=0) -> CallToolResult:
    """Show the latest Animation Fix comparison.mp4 after finish. Pass the returned revision, timing, changed_frames and optional inclusive ranges."""
    if max(changed_frames,applied_frames)>count:
        raise ValueError('Invalid number of changed frames.')
    return render('review',comparison,revision=revision,count=count,fps=fps,ranges=ranges,
                  frame=frame,reviewNotes=review_notes,changedFrames=changed_frames,appliedFrames=applied_frames)


if __name__=='__main__':
    app.run(transport='streamable-http')
