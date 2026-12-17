"""Stateless review card for the ChatGPT skill. Run behind an HTTPS proxy."""
from pathlib import Path
from typing import Annotated
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field

app=FastMCP('Animation Fix',stateless_http=True,json_response=True)
uri='ui://animation-fix/review-v3.html'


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


@app.tool(meta={'ui':{'resourceUri':uri},'openai/fileParams':['comparison']},
          annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,openWorldHint=False))
def open_animation_review(comparison:ChatFile,revision:Annotated[str,Field(pattern=r'^[0-9a-f]{32}$')],
                          count:Annotated[int,Field(ge=3)],fps:Annotated[float,Field(gt=0,le=1000)],
                          review_notes:Annotated[str,Field(max_length=2400)]='') -> CallToolResult:
    """Show the latest comparison.mp4 from Animation Fix finish with its revision, frame count and fps. Allows selecting a range for feedback."""
    # Never fetch the signed URL or return it to the model. Playback uses the
    # host's file grant in the component. No run or user state on this server.
    return CallToolResult(content=[TextContent(type='text',text='Select frames in the comparison or give feedback in chat.')],
                          structuredContent=dict(revision=revision,count=count,fps=fps,reviewNotes=review_notes),
                          _meta={'fileId':comparison.file_id})


if __name__=='__main__':
    app.run(transport='streamable-http')
