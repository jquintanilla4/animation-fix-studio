// Exercise the ChatGPT component against a simulated host, without a browser or network.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const html=fs.readFileSync('chatgpt-ui/review.html','utf8');
const elements=Object.fromEntries([...html.matchAll(/id="(\w+)"/g)].map(([,id])=>[id,{value:''}]));
const revision='a'.repeat(32);
const messages=[];
const host={
  toolOutput:{revision,count:121,fps:24,reviewNotes:'F 20 · Traversal still needs review'},toolInput:{comparison:{file_id:'file-1'}},
  getFileDownloadUrl:async({fileId})=>({downloadUrl:'https://example.invalid/'+fileId}),
  setWidgetState:state=>host.widgetState=state,
  sendFollowUpMessage:async({prompt})=>messages.push(prompt)
};
elements.movie.pause=()=>{};
elements.loop.setAttribute=()=>{};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{
  document:{getElementById:id=>elements[id]},window:{openai:host,addEventListener(){}},URL
});
async function check(){
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(elements.reviewNotes.textContent,host.toolOutput.reviewNotes);
  assert.equal(elements.evidence.hidden,false);
  assert.equal(elements.movie.src,'https://example.invalid/file-1');
  elements.movie.readyState=2;
  elements.movie.currentTime=3;
  elements.rate.value='.25';
  elements.rate.onchange();
  assert.equal(elements.movie.playbackRate,.25);
  elements.next.onclick();
  assert.equal(elements.position.textContent,'F 74 / 121');
  elements.back.onclick();
  assert.equal(elements.position.textContent,'F 73 / 121');
  elements.movie.currentTime=0;
  elements.back.onclick();
  assert.equal(elements.position.textContent,'F 1 / 121');
  elements.first.value='98';
  elements.last.value='97';
  elements.note.value='Check the pace';
  elements.note.oninput();
  assert(elements.submit.disabled);
  elements.first.value='76';
  elements.first.oninput();
  assert.equal(host.widgetState.animationSelection.first,76);
  assert(!elements.submit.disabled);
  const submit=()=>elements.feedback.onsubmit({preventDefault(){}});
  const send=host.sendFollowUpMessage;
  host.sendFollowUpMessage=async()=>{throw Error('offline')};
  await submit();
  assert(!elements.submit.disabled);
  assert.equal(elements.note.value,'Check the pace');
  host.sendFollowUpMessage=send;
  await Promise.all([submit(),submit()]);
  assert.equal(messages.length,1);
  assert(messages[0].endsWith(JSON.stringify({revision,first:76,last:97,note:'Check the pace'})));
  assert(!messages[0].includes('file-1'));
  console.log('Range, version, failure recovery and single follow-up OK');
}
check().catch(error=>{console.error(error);process.exitCode=1});
