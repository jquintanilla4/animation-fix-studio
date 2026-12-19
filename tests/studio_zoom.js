// Exercise the real player viewport without a decoder or DOM dependency.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = process.env.TEST_PLUGIN || path.join(__dirname,'../plugins/animation-fix');
const js = ['selection.js','studio.js'].map(file=>fs.readFileSync(path.join(root,'ui',file),'utf8')).join('\n');
const elements = new Map();
function element(){
  return {readyState:0,style:{},attributes:{},classList:{toggle(){},add(){},remove(){}},setAttribute(key,value){this.attributes[key]=value},
    dataset:{},children:[],replaceChildren(...children){this.children=children},append(child){this.children.push(child)},
    options:[],setPointerCapture(){},getContext:()=>({}),
    getBoundingClientRect:()=>({width:500,height:250})};
}
const panes = [element(),element()];
const document = {
  createElement:element,
  getElementById(id){
    if(!elements.has(id))elements.set(id,element());
    return elements.get(id);
  },
  querySelectorAll:selector=>selector==='canvas'?panes:[]
};
const html = fs.readFileSync(path.join(root,'ui/index.html'),'utf8');
const options = html.split('id="zoomLevel"')[1].split('</select>')[0];
document.getElementById('zoomLevel').options =
  Array.from(options.matchAll(/value="([^"]+)"/g),m=>({value:m[1]}));
const viewport = vm.runInNewContext(js.slice(0,js.lastIndexOf('init().catch'))+`
  project={width:1000,height:500,count:50,fps:24};
  video.pause=()=>{};
  canvases.forEach(bindPan);
  ({setZoom,region,showGazeChecks,follow(){selected={box:[225,100,150,80]};setZoom('auto')},
    pose(e,p){saving=true;select(e,p);setZoom('auto')}})
`,{document});
const rect = ()=>Array.from(viewport.region());
const event = (x,y)=>({clientX:x,clientY:y,pointerId:1,button:0,preventDefault(){}});
const drag = (pane,x,y)=>{
  pane.onpointerdown(event(0,0));
  pane.onpointermove(event(x,y));
  pane.onpointerup(event(x,y));
};
viewport.setZoom(2);
assert.deepEqual(rect(),[250,125,500,250]);
drag(panes[0],-50,25);
assert.deepEqual(rect(),[300,100,500,250]);
viewport.setZoom(4);
assert.deepEqual(rect(),[425,162.5,250,125]);
drag(panes[1],5000,-5000);
assert.deepEqual(rect(),[0,375,250,125]);
panes[1].ondblclick();
assert.deepEqual(rect(),[0,0,1000,500]);
viewport.follow();
const before=rect();
drag(panes[1],10,0);
assert.equal(rect()[2],before[2]);
assert.ok(rect()[0]<before[0]);
const tracked={id:'new',checks:{plan:{action:'custom',frame:8},
  metrics:{track:{8:{box:[790,90,20,20]}}}}};
viewport.pose(tracked,{frame:8,box:[790,90,20,20]});
assert.deepEqual(rect(),[737.5,68.75,125,62.5]);
viewport.pose(tracked,{frame:3,box:[50,50,100,50]});
assert.deepEqual(rect(),[37.5,43.75,125,62.5]);
assert.equal(document.getElementById('seek').value,3);
const panel=document.getElementById('gazeChecks');
const waiting={frames:'waiting',closeVideo:'waiting',fullFrames:'waiting',fullVideo:'waiting'};
viewport.showGazeChecks(waiting,true);
assert.equal(panel.children.length,4);
viewport.showGazeChecks({...waiting,frames:'flagged',closeVideo:'passed',fullVideo:'running'},true);
assert.deepEqual(panel.children.map(row=>row.children[1].textContent),
                 ['Needs review','Passed','Waiting','Reviewing…']);
viewport.showGazeChecks(waiting,false);
assert.equal(panel.hidden,true);
viewport.showGazeChecks({frames:'flagged',closeVideo:'passed',fullFrames:'failed',fullVideo:'passed'},false);
assert.equal(panel.hidden,false);
assert.equal(panel.children[2].children[1].textContent,'Failed');

// Range shortcuts keep the original marks intact as the current selection changes.
function checkReviewRanges(){
  const requests=[];
  const player=vm.runInNewContext(js.slice(0,js.lastIndexOf('init().catch'))+`
    project={count:100,fps:24,revision:'rev',edits:[],request:{ranges:[[7,16],[24,24],[31,41],[51,61]]}};
    video.pause=()=>{};
    bindRange();
    ({setupMarks,setRange,chooseMark,
      loopBounds:()=>[loopStart,loopEnd],
      busy(value){saving=value},
      clearRequest(){project.request={}},
      finish:()=>sync})
  `,{document,fetch:async(url,options)=>{
    requests.push(JSON.parse(options.body));
    return {ok:true,json:async()=>({})};
  }});
  const links=document.getElementById('reviewRanges');
  const bands=document.getElementById('rangeMarks');
  const track=document.getElementById('rangeTrack');
  const selected=document.getElementById('selection');
  player.setupMarks({start:51,end:61});
  assert.deepEqual(links.children.map(c=>c.textContent),['F 7–16','F 24','F 31–41','F 51–61']);
  assert.equal(bands.children[1].style.width,'1%');
  assert.equal(bands.children[2].style.left,'30%');
  links.children[1].onclick();
  assert.equal(selected.textContent,'F 24');
  assert.equal(document.getElementById('seek').value,24);
  assert.deepEqual(Array.from(player.loopBounds()),[17,30]);
  track.onpointerdown({button:0,target:bands.children[2]});
  assert.deepEqual(Array.from(player.loopBounds()),[25,50]);
  assert.equal(links.children[2].attributes['aria-pressed'],'true');
  assert.equal(bands.children[2].hidden,true);
  player.setRange(33,38,false);
  assert.equal(bands.children[2].hidden,false);
  assert.equal(links.children[2].textContent,'F 31–41');
  assert.equal(selected.textContent,'F 33–38');
  links.children[2].onclick();
  assert.equal(selected.textContent,'F 31–41');
  player.busy(true);
  links.children[0].onclick();
  assert.equal(selected.textContent,'F 31–41');
  player.busy(false);
  player.clearRequest();
  player.setupMarks({ranges:[{start:1,end:4},{start:5,end:6}]});
  assert.equal(links.children.length,2);
  player.chooseMark(0);
  assert.deepEqual(Array.from(player.loopBounds()),[1,4]);
  player.setupMarks({ranges:[{start:1,end:4}]});
  assert.equal(links.children.length,0);
  assert.equal(bands.children.length,0);
  assert.deepEqual(Array.from(player.loopBounds()),[1,14]);
  return player.finish().then(()=>{
    assert.deepEqual(requests.map(r=>[r.start,r.end]),[[24,24],[31,41],[31,41],[1,4]]);
    console.log('Marked ranges, active selection, timeline jumps, feedback scope and loop boundaries OK');
  });
}

// Hold responses out of order across refinements and different jobs. Simulate
// a decoder with no media clock so every selection is observable independently.
async function checkPreviews(){
  const pending=new Map(),shared=[];
  const list=document.getElementById('trial');
  list.add=child=>list.append(child);
  const follow=document.getElementById('followLatest');
  const player=vm.runInNewContext(js.slice(0,js.lastIndexOf('init().catch'))+`
    project={revision:'rev',edits:[]};
    ({receive(job){activeJob=job;liveTrials(job)},liveTrials,clearTrial,trialRequest,exportSelection,exportCurrent,updateEditLog,
      reopen(statuses,trials=[]){
        clearTrial();
        project.edits=statuses.map(status=>({status}));
        project.session=activeJob={job:'done',running:false,kept:statuses.includes('applied')};
        project.savedNewest=project.session.kept;
        project.gazeTrials=trials;
        project.selection={baseTrial:''};
        setupTrials();
      },
      defaultTrial(){
        clearTrial();
        project={revision:'rev',count:60,fps:24,edits:[],session:{job:'done',running:false},
          gazeTrials:[{url:'second',turn:1,start:31,end:60,section:2}]};
        activeJob=project.session;
        setRange(1,60,false);
        setupTrials();
        shareSelection();
      },
      setRange,finish:()=>sync,
      mode(double,pending){smooth=double;project.edits=pending?[{status:'pending'}]:[];clearTrial()},
      pixel(){return trialFrames?.get(2)?.bitmap.id}})
  `,{document, Option:class{constructor(label,value){Object.assign(this,{label,value})}},
    fetch:(url,options)=>new Promise(resolve=>{
      if(url==='selection'){
        shared.push(JSON.parse(options.body));
        resolve({ok:true,json:async()=>({})});
        return;
      }
      if(url==='export')assert.equal(JSON.parse(options.body).view,'a1');
      pending.set(url,resolve);
    }),atob,Blob,
    createImageBitmap:async blob=>({id:await blob.text()})});
  const job=(id,turn)=>({job:id,running:true,section:1,turn,mode:'gaze',revision:'rev',adjustment:{dx:3},
    gazeRenders:Array.from({length:turn},(_,i)=>({turn:i+1,start:1,end:3,url:id+(i+1)}))});
  async function release(id){
    pending.get(id)({ok:true,json:async()=>({2:[1,2,btoa(id)]})});
    await new Promise(resolve=>setImmediate(resolve));
  }
  const editLog=document.getElementById('editLog');
  const result=document.getElementById('result');
  result.hidden=true;
  const completed={revision:'rev',output:'movie.mp4',running:false};
  player.updateEditLog(completed);
  assert.equal(editLog.hidden,false);
  assert.equal(editLog.href,'report');
  player.updateEditLog({...completed,smooth:true});
  assert.equal(editLog.href,'smooth-report');
  for(const job of [null,{...completed,revision:'old'},{...completed,running:true}]){
    player.updateEditLog(job);
    assert.equal(editLog.hidden,true);
  }
  assert.equal(result.hidden,true);
  player.receive(job('a',1));
  player.receive(job('a',2));
  assert.equal(player.exportSelection().ready,false);
  await release('a2');
  assert.equal(player.exportSelection().view,'a2');
  assert.equal(player.exportSelection().ready,true);
  await release('a1');
  assert.equal(player.pixel(),'a2');
  assert.match(document.getElementById('trialNotice').textContent,/Unapproved · Validating/);
  list.value='a1';list.onchange();
  assert.throws(()=>player.trialRequest(),/load/);
  await release('a1');
  assert.equal(follow.checked,false);
  const next=job('a',3);
  Object.assign(next.gazeRenders[0],{recommended:true,evidence:{motion:2,numeric:false,frames:1}});
  next.gazeRenders[2].newest=true;
  player.receive(next);
  assert.match(list.children[1].label,/Recommended for review/);
  assert.match(list.children[3].label,/Newest.*Validating/);
  assert.match(document.getElementById('trialNotice').textContent,/Unapproved.*Numerical checks flagged.*Frame review flagged/);
  assert.equal(list.value,'a1');
  assert.equal(player.pixel(),'a1');
  assert.equal(player.trialRequest(),'a1');
  assert.equal(player.exportSelection().label,'Requested');
  assert.equal(player.exportSelection().view,'a1');
  // Changing the picker while encoding must not change the download.
  document.getElementById('source').pause=()=>{};
  let downloaded;
  document.createElement=()=>({...element(),click(){downloaded=this}});
  const exporting=player.exportCurrent();
  list.value='original';await list.onchange();
  pending.get('export')({ok:true,json:async()=>({file:'requested.mp4',url:'download/selected'})});
  await exporting;
  assert.equal(downloaded.href,'download/selected');
  assert.equal(downloaded.download,'requested.mp4');
  assert.equal(result.hidden,false);
  result.children.findLast(el=>el.textContent==='×').onclick();
  assert.equal(result.hidden,true);
  assert.equal(document.getElementById('export').textContent,'Export original');
  assert.equal(player.exportSelection().view,'original');
  assert.equal(player.pixel(),undefined);
  assert.equal(player.trialRequest(),'');
  const choices=()=>list.children.map(o=>o.value);
  assert.deepEqual(choices(),['original','a1','a2','a3']);
  assert.doesNotMatch(document.getElementById('trialNotice').textContent,/saved cut/i);
  follow.checked=true;follow.onchange();
  assert.equal(list.value,'a3');
  player.clearTrial();
  player.receive(job('b',1));
  await release('b1');
  await release('a3');
  player.liveTrials(job('a',4));
  assert.equal(list.value,'b1');
  assert.equal(player.pixel(),'b1');
  assert.equal(pending.has('a4'),false);
  const trials=job('done',1).gazeRenders;
  player.reopen(['pending']);
  assert.deepEqual(choices(),['proposed','original']);
  assert.equal(player.exportSelection().view,'proposed');
  player.reopen(['applied','pending']);
  assert.deepEqual(choices(),['proposed','saved','original']);
  player.reopen(['applied'],trials);
  assert.deepEqual(choices(),['saved','done1','original']);
  assert.match(list.children[0].label,/Saved cut.*Newest.*Recommended/);
  assert.equal(player.exportSelection().view,'saved');
  for(const statuses of [[],['original']]){
    player.reopen(statuses,trials);
    assert.deepEqual(choices(),['original','done1']);
    assert.equal(list.value,'original');
    assert.equal(player.exportSelection().view,'original');
    player.reopen(statuses);
    assert.equal(list.hidden,true);
    assert.equal(player.exportSelection().view,'original');
  }
  player.defaultTrial();
  await player.finish();
  assert.equal(shared.length,0);
  await release('second');
  await player.finish();
  assert.deepEqual(shared,[{start:31,end:60,smooth:false,revision:'rev',baseTrial:'second'}]);
  player.setRange(7,14);
  await player.finish();
  assert.equal(player.exportSelection().view,'original');
  assert.equal(list.value,'original');
  assert.deepEqual(shared.at(-1),{start:7,end:14,smooth:false,revision:'rev',baseTrial:''});
  for(const [double,pending,expected] of [[true,false,'smooth'],[true,true,'smooth-proposal'],[false,true,'proposed']]){
    player.mode(double,pending);
    assert.equal(player.exportSelection().view,expected);
  }
  console.log('Live pass selection, feedback, review badges, pinning and stale preview cancellation OK');
}
checkReviewRanges().then(checkPreviews).catch(err=>{console.error(err);process.exitCode=1});

// A refresh should keep the upload time even after the oldest activity expires.
function checkElapsedTime(){
  const source=fs.readFileSync(path.join(root,'ui/new.js'),'utf8');
  const code=source.slice(source.indexOf('const processing ='),source.indexOf('function upload('))+
    source.slice(source.indexOf('function follow('),source.indexOf('if (location.hash'));
  const history={replaceState(state){this.state=state}};
  const now=Date.parse('2026-01-01T10:00:00Z');
  const $=id=>document.getElementById(id);
  const load=()=>vm.runInNewContext(code+'\n({follow,logStep})',{
    document,$,fieldset:{},window:{addEventListener(){}},history,
    Date:class extends Date {static now(){return now}},
    clearInterval(){},setInterval(){return 1},setTimeout(){}
  });
  const job={job:'a',running:true,mode:'sequence',start:1,end:25,created:new Date(now-120000).toISOString(),
    activity:[{id:130,time:new Date(now-10000).toISOString(),text:'Checking motion'}]};
  const first=load();
  first.logStep('Uploading',new Date(now-165000));
  first.follow('/',job,'/');
  assert.equal($('elapsed').textContent,'2:45');
  load().follow('/',job,'/');
  assert.equal($('elapsed').textContent,'2:45');
  load().follow('/',{...job,job:'b'},'/');
  assert.equal($('elapsed').textContent,'2:00');
}
checkElapsedTime();
