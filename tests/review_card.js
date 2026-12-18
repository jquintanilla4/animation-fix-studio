// The real card, simulated ChatGPT host. No network access or user files.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const html=fs.readFileSync('chatgpt-ui/review.html','utf8');
function element(){
  return {value:'',children:[],classList:{toggle(){},add(){},remove(){}},setAttribute(){},
    replaceChildren(){this.children=[]},append(child){this.children.push(child)}};
}
const els=Object.fromEntries([...html.matchAll(/id="(\w+)"/g)].map(([,id])=>[id,element()]));
const revision='a'.repeat(32);
const messages=[];
let refresh;
const host={
  toolOutput:{stage:'new'},
  getFileDownloadUrl:async({fileId})=>({downloadUrl:'https://example.invalid/'+fileId}),
  uploadFile:async file=>({fileId:file.name+'-id'}),
  requestDisplayMode:async({mode})=>{host.displayMode=mode},
  setWidgetState:state=>host.widgetState=state,
  sendFollowUpMessage:async({prompt})=>messages.push(prompt)
};
Object.assign(els.movie,{currentTime:0,pause(){this.paused=true},play:async()=>{this.paused=false}});
const document={getElementById:id=>els[id],createElement:element,body:element()};
const window={openai:host,addEventListener:(name,f)=>{refresh=f}};
const render=()=>vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,window,URL});
const settled=()=>new Promise(resolve=>setImmediate(resolve));
const submit=()=>els.feedback.onsubmit({preventDefault(){}});
const selection=()=>host.widgetState.modelContent.animationSelection;
async function check(){
  render();
  assert.equal(els.submit.disabled,true);
  els.file.files=[{name:'clip.mp4',type:'video/mp4'}];els.file.onchange();await settled();
  assert.equal(els.submit.disabled,false);
  els.refFiles.files=[{name:'guide.png',type:'image/png'}];els.refFiles.onchange();await settled();
  assert.equal(host.widgetState.imageIds[0],'guide.png-id');
  els.note.value='Private draft';els.note.oninput();
  assert(!JSON.stringify(host.widgetState.modelContent).includes('Private draft'));
  await els.prepare.onclick();
  assert(messages[0].includes('clip.mp4-id') && messages[0].includes('guide.png-id'));
  assert(!messages[0].includes('https:'));
  host.toolOutput={stage:'source',revision,count:121,fps:24,frame:30,note:'Fix gaze'};
  host.toolResponseMetadata={fileId:'source'};refresh();await settled();
  els.movie.readyState=2;els.movie.onloadedmetadata();
  assert.equal(els.position.textContent,'F 30 / 121');
  assert.equal(selection().ranges.length,0);
  await els.pin.onclick();assert.equal(host.displayMode,'pip');
  els.movie.currentTime=3;els.next.onclick();assert.equal(els.position.textContent,'F 74 / 121');
  els.movie.currentTime=0;els.back.onclick();assert.equal(els.position.textContent,'F 1 / 121');
  els.first.value='98';els.last.value='97';els.first.oninput();assert(els.submit.disabled);
  els.first.value='76';els.first.oninput();els.add.onclick();
  els.first.value='4';els.last.value='9';els.last.oninput();
  assert.equal(JSON.stringify(selection().ranges),'[[4,9],[76,97]]');
  assert.equal(messages.length,1);
  render();await settled();assert.equal(els.note.value,'Fix gaze');
  assert.equal(JSON.stringify(selection().ranges),'[[4,9],[76,97]]');
  const send=host.sendFollowUpMessage;
  host.sendFollowUpMessage=async()=>{throw Error('offline')};
  await submit();assert(!els.submit.disabled);assert.equal(els.note.value,'Fix gaze');
  host.sendFollowUpMessage=send;
  await Promise.all([submit(),submit()]);await submit();
  assert.equal(messages.length,2);
  assert(messages[1].includes('"ranges":[[4,9],[76,97]]'));
  host.toolOutput={stage:'review',revision:'b'.repeat(32),count:121,fps:24,frame:76,
    changedFrames:0,ranges:[[76,97]],reviewNotes:'Check the gaze'};
  host.toolResponseMetadata={fileId:'comparison'};refresh();await settled();
  assert.equal(els.movie.src,'https://example.invalid/comparison');
  assert.equal(els.summary.textContent,'No new edits');
  assert.equal(els.reviewNotes.textContent,'Check the gaze');
  assert.equal(els.note.value,'');
  assert.equal(selection().revision,'b'.repeat(32));
  els.marks.children[0].onclick();assert.equal(selection().ranges.length,0);
  els.note.value='Fix the other eye';els.note.oninput();await submit();
  assert(messages[2].includes('Animation Fix feedback'));
  assert(!messages[2].includes(revision));
  host.toolOutput={...host.toolOutput,revision:'c'.repeat(32),changedFrames:1,appliedFrames:1};
  refresh();await settled();assert(!els.undo.hidden);
  await els.undo.onclick();assert(messages[3].includes('"action":"undo"'));
  host.getFileDownloadUrl=async()=>{throw Error('Expired grant')};
  host.toolOutput={...host.toolOutput,revision:'d'.repeat(32),frame:21};
  refresh();await settled();
  assert.equal(els.position.textContent,'F 21 / 121');
  assert(els.loop.disabled);
  els.next.onclick();els.in.onclick();
  assert.equal(selection().frame,22);
  assert.equal(els.first.value,22);
  assert.equal(els.position.textContent,'F 22 / 121');
  console.log('Intake, private draft, chat context, PiP, disjoint selections, recovery, revisions and undo OK');
}
check().catch(err=>{console.error(err);process.exitCode=1});
