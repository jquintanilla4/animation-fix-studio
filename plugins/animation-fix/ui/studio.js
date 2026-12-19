'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const video = $('source');
const canvases = all('canvas');
const contexts = canvases.map(c => c.getContext('2d',{alpha:false}));
const colors = ['#ffbf67','#b99aff','#70caff','#53edcd','#ff93b5'];
const images = new Map();
let project, current=1, selected, zoom=1, loop=false, saving=false;
let centerX=.5,centerY=.5,panDrag=null;
let smooth=false, paired=false, startAt=1;
let watchVersion=0;
const pad=(n,len=2)=>String(n).padStart(len,'0');
const stamp=n=>pad(Math.floor(n/60))+':'+pad(Math.floor(n%60));
const inEdit=(e,n)=>e.start<=n && Math.floor(n)<=e.end;
const step=()=>smooth ? .5 : 1;
function explainAgreement(container,approval){
  if(approval==='agreement'){
    node(container,'p','explanation','Both Astra reviews rated this version better and smooth with medium confidence. It passed the motion checks and became the baseline for further passes.');
  }
}
function haloRows(e){
  return e?.checks?.metrics?.halo || e?.checks?.outline?.frames || [];
}
function showCoat(span){
  if(saving)return;
  video.pause();
  setRange(...span.anchors);
  seek(span.patches.reduce((a,b)=>a.before<b.before?a:b).frame);
}
function showFabric(frame){
  if(saving)return;
  video.pause();
  setRange(Math.max(1,frame-2),Math.min(project.count,frame+2));
  seek(frame);
}
function haloLabel(rows){
  const spans=[];
  for(const {frame} of rows){
    const last=spans.at(-1);
    if(last && frame===last[1]+1)last[1]=frame;
    else spans.push([frame,frame]);
  }
  return spans.map(([a,b])=>a===b?'F '+a:'F '+a+'–'+b).join(', ');
}
const mid=e=>e.checks?.plan?.frame ?? haloRows(e)[Math.floor(haloRows(e).length/2)]?.frame ?? Math.round((e.start+e.end)/2);
const clock=n=>stamp(n)+'.'+pad(Math.floor(n*1000)%1000,3);
const frame=n=>Math.min(project.count,Math.max(1,n));
const at=n=>(n-1)/project.fps;
const position=n=>100*(n-1)/project.count+'%';
const editsAt=n=>project.edits.find(e=>inEdit(e,n));
function node(parent,tag,cls='',value=''){
  const el=document.createElement(tag);
  el.className=cls;
  el.textContent=value;
  parent.append(el);
  return el;
}
function icon(el,name){
  el.innerHTML='<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
}
function message(text){
  const result=$('result');
  result.hidden=false;
  result.textContent=text;
  const close=node(result,'button','','×');
  close.setAttribute('aria-label','Dismiss message');
  close.onclick=()=>{result.hidden=true};
}
const tabHeaders={};
async function api(route,body){
  const res=await fetch(route,body ? {method:'POST',headers:{...tabHeaders,'Content-Type':'application/json'},
    body:JSON.stringify({revision:project.revision,...body})} : {headers:tabHeaders});
  const data=await res.json();
  if(!res.ok)throw Error(data.error||'Could not read project.');
  return data;
}
function patch(n){
  const edit=editsAt(n);
  if(!edit || edit.status==='original')return;
  if(!images.has(n)){
    const img=new Image();
    images.set(n,img);
    img.onload=()=>{if(current===n && !video.seeking)draw(n)};
    img.onerror=()=>message('Could not load repair at frame '+n+'. Reload this project.');
    img.src='patch/'+edit.id+'/'+n;
    if(images.size>60)images.delete(images.keys().next().value);
  }
  return images.get(n);
}
function region(){
  const {width:w,height:h}=project;
  if(zoom===1)return [0,0,w,h];
  if(zoom!=='auto'){
    const bw=w/zoom,bh=h/zoom;
    return [Math.max(0,Math.min(w-bw,w*centerX-bw/2)),
            Math.max(0,Math.min(h-bh,h*centerY-bh/2)),bw,bh];
  }
  if(!selected)return [0,0,w,h];
  // Keep both eyes visible through a head turn, bridging closed lids only for the camera.
  const checks=selected.checks;
  const track=checks?.metrics?.track || checks?.track;
  const custom=checks?.plan?.action==='custom';
  if(track && (custom || checks.plan?.action==='gaze' || checks.reference)){
    const keys=Object.keys(track).map(Number);
    const first=keys.findLast(n=>n<=current) ?? keys[0];
    const last=keys.find(n=>n>=current) ?? keys.at(-1);
    const t=last===first?0:(current-first)/(last-first);
    const [left,top,width,height]=track[first].box.map((v,i)=>v+(track[last].box[i]-v)*t);
    if(custom){
      // Follow the changed area with a constant zoom as its silhouette turns.
      const k=Math.min(1,Math.max(1/8,...keys.map(n=>Math.max(
        3*track[n].box[2]/w,3*track[n].box[3]/h))));
      return [Math.max(0,Math.min(w-w*k,left+width/2-w*k/2)),
              Math.max(0,Math.min(h-h*k,top+height/2-h*k/2)),w*k,h*k];
    }
    const side=checks.reference==='screen-right' || checks.plan?.target==='screen-left'?1:-1;
    const both=checks.plan?.target==='both';
    const cx=left+width*(both ? .5 : .5+side*.85),cy=top+height/2;
    const k=Math.min(1,Math.max(...keys.map(n=>Math.max(
      (both?1.65:5)*track[n].box[2]/w,1.5*track[n].box[3]/h))));
    return [Math.max(0,Math.min(w-w*k,cx-w*k/2)),Math.max(0,Math.min(h-h*k,cy-h*k/2)),w*k,h*k];
  }
  const [x,y,bw,bh]=selected.box;
  const k=Math.min(.72,1.25*Math.max(bw/w,bh/h));
  return [Math.max(0,Math.min(w-w*k,x+bw/2-w*k/2)),Math.max(0,Math.min(h-h*k,y+bh/2-h*k/2)),w*k,h*k];
}
function setZoom(level){
  const [x,y,w,h]=region();
  centerX=(x+w/2)/project.width;
  centerY=(y+h/2)/project.height;
  zoom=level==='auto' && selected?'auto':Number(level)||1;
  const custom=$('freeZoom');
  custom.hidden=true;
  custom.value='';
  if(![...$('zoomLevel').options].some(o=>o.value===String(zoom))){
    custom.textContent=zoom.toFixed(1)+'×';
    custom.value=String(zoom);
    custom.hidden=false;
  }
  $('zoomLevel').value=String(zoom);
  $('zoomLevel').classList.toggle('follow',zoom==='auto');
  $('crop').setAttribute('aria-pressed',zoom!==1);
  $('crop').title=zoom!==1?'Fit both views':selected?'Follow selected fix':'Zoom in';
  for(const canvas of canvases){
    canvas.classList.toggle('pannable',zoom!==1);
    canvas.title=zoom===1?'Click to play or pause':'Drag to pan both views · Double-click to fit';
  }
  draw(current);
}
function bindPan(canvas){
  canvas.onclick=()=>{if(zoom===1)toggle()};
  canvas.ondblclick=()=>{if(zoom!==1)setZoom(1)};
  canvas.onpointerdown=event=>{
    if(zoom===1 || event.button!==0 || panDrag)return;
    event.preventDefault();
    const [x,y,w,h]=region();
    panDrag={id:event.pointerId,x,y,w,h,startX:event.clientX,startY:event.clientY,
          bounds:canvas.getBoundingClientRect()};
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add('panning');
  };
  canvas.onpointermove=event=>{
    if(!panDrag || event.pointerId!==panDrag.id)return;
    const {x,y,w,h,startX,startY,bounds}=panDrag;
    if(zoom==='auto')setZoom(project.width/w);
    centerX=(x+w/2-(event.clientX-startX)*w/bounds.width)/project.width;
    centerY=(y+h/2-(event.clientY-startY)*h/bounds.height)/project.height;
    draw(current);
  };
  canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=event=>{
    if(panDrag?.id!==event.pointerId)return;
    panDrag=null;
    canvas.classList.remove('panning');
  };
}
function draw(n){
  if(video.readyState<2)return;
  current=frame(smooth?n:Math.floor(n));
  const {view,trial:displayed}=currentSelection();
  const edit=editsAt(current);
  const e=view==='original' || (edit?.status==='pending' && view!=='proposed' && !smooth)?null:edit;
  const [x,y,w,h]=region();
  const img=smooth||paired||!e?null:patch(current);
  contexts.forEach((ctx,i)=>{
    const src=i && img?.naturalWidth ? img : video;
    const sw=(src.videoWidth || src.naturalWidth)/(smooth||paired?2:1);
    const k=sw/project.width;
    const v=(src.videoHeight || src.naturalHeight)/project.height;
    ctx.drawImage(src,x*k+((smooth||paired) && view!=='original'?i*sw:0),y*v,w*k,h*v,0,0,ctx.canvas.width,ctx.canvas.height);
    const crop=i && trialFrames?.get(current);
    if(crop){
      const sx=ctx.canvas.width/w,sy=ctx.canvas.height/h;
      ctx.drawImage(crop.bitmap,(crop.x-x)*sx,(crop.y-y)*sy,crop.bitmap.width*sx,crop.bitmap.height*sy);
    }
    const mark=ctx.canvas.nextElementSibling;
    mark.hidden=!e || !video.paused || zoom!==1;
    if(!mark.hidden){
      const [a,b,c,d]=e.box;
      Object.assign(mark.style,{left:a/w*100+'%',top:b/h*100+'%',width:c/w*100+'%',height:d/h*100+'%'});
    }
  });
  $('after').classList.toggle('preview',!!trialFrames || view==='smooth-proposal' || view==='proposed');
  $('after').textContent=trialFrames?(displayed && validating(displayed)?'Unapproved · Validating':'Unapproved trial'):
    view==='original'?'Original':view==='smooth-proposal'?'Unapproved proposal':smooth?'Higher frame rate':(!e || e.status==='original')?'Original · unchanged':
    !paired && !img?.naturalWidth?'Original · patch unavailable':
    e.status==='pending'?'Proposed':'Saved repair';
  $('time').textContent=clock(at(current));
  $('seek').value=current;
  $('head').style.left=position(current);
  all('output').forEach((el,i)=>el.textContent='F '+pad(Math.floor(current),4)+(i && current%1?'.5':''));
  if(!smooth && !paired)for(let i=1;i<=6;i++)patch(current+i);
}
function seek(n,pause=true){
  if(pause)video.pause();
  current=frame(smooth?n:Math.floor(n));
  video.currentTime=at(current)+.1/project.fps;
  $('head').style.left=position(current);
  $('seek').value=current;
}
// Keep a little context, without playing the neighboring repair.
let loopStart,loopEnd;
function tick(t,metadata){
  if(!video.paused && !video.seeking){
    const n=frame(1+Math.floor(metadata.mediaTime*project.fps/step()+.01)*step());
    if(loop && n>loopEnd)seek(loopStart,false);
    else draw(n);
  }
  video.requestVideoFrameCallback(tick);
}
function toggle(){
  if(!video.paused){ video.pause(); return; }
  if(loop && (current<loopStart || current>=loopEnd))seek(loopStart);
  else if(current>=project.count)seek(1);
  video.play().catch(err=>message(err.message));
}
function select(e,pose){
  // Historical chips have a fixed box. Only the current repair owns the track.
  selected=pose && pose.frame!==e.checks?.plan?.frame ? {id:e.id,box:pose.box} : e;
  if(!saving)useEdit(e);
  all('[data-edit]').forEach(el=>el.classList.toggle('chosen',el.dataset.edit===e.id));
  seek(pose?.frame ?? mid(e));
}
function render(){
  const {edits,count,fps}=project;
  updateEditLog(project.session);
  const kinds=[...new Set(edits.map(e=>e.kind))];
  const applied=edits.filter(e=>e.status==='applied').length;
  const pending=edits.filter(e=>e.status==='pending').length;
  $('summary').textContent=applied+' applied · '+pending+' pending · '+(edits.length-pending-applied)+' reverted';
  $('tracks').replaceChildren();
  $('labels').replaceChildren();
  $('edits').replaceChildren();
  if(!edits.length && !project.session?.job && !activeJob?.running){
    node($('edits'),'p','','No repairs recorded yet. Persistent mode can review the whole clip.');
  }
  $('zoomLevel').querySelector('[value="auto"]').hidden=!selected;
  if(zoom==='auto' && !selected)setZoom(1);
  const bands=new Map();
  for(const [i,kind] of (kinds.length?kinds:['Source']).entries()){
    const color=colors[i%colors.length];
    node($('labels'),'div','name',kind).style.setProperty('--c',color);
    const band=node(node($('tracks'),'div','track'),'div','band');
    band.style.setProperty('--c',color);
    bands.set(kind,band);
  }
  for(const e of edits){
    const title='F '+pad(e.start,4)+(e.end>e.start?'–'+pad(e.end,4):'');
    const active=e.id===selected?.id?' chosen':'';
    const btn=node(bands.get(e.kind),'button',e.status+active);
    btn.title=title+' · '+e.issue;
    btn.setAttribute('aria-label',btn.title);
    btn.dataset.edit=e.id;
    btn.style.left=position(e.start);
    btn.style.width=100*(e.end-e.start+1)/count+'%';
    btn.onclick=()=>select(e);
    const row=node($('edits'),'div','repair '+e.status+active);
    row.dataset.edit=e.id;
    row.style.setProperty('--c',colors[kinds.indexOf(e.kind)%colors.length]);
    row.onclick=()=>select(e);
    const jump=node(row,'button','jump');
    node(jump,'span','dot');
    node(jump,'span','',title);
    const details=node(row,'div','detail');
    node(details,'b','',e.issue);
    node(details,'span','method',e.method);
    node(details,'p','',e.note);
    explainAgreement(details,e.checks?.approval);
    const halo=haloRows(e);
    if(halo.length){
      const links=node(details,'div','poseLinks');
      const button=node(links,'button','','Halo · '+haloLabel(halo));
      button.onclick=event=>{
        event.stopPropagation();
        if(saving)return;
        video.pause();
        setRange(halo[0].frame,halo.at(-1).frame);
        seek(halo[Math.floor(halo.length/2)].frame);
      };
    }
    for(const span of e.checks?.metrics?.coatSpans||[]){
      const links=node(details,'div','poseLinks');
      const button=node(links,'button','','Coat · F '+span.start+'–'+span.end);
      button.onclick=event=>{event.stopPropagation();showCoat(span)};
    }
    const fabric=e.checks?.metrics?.fabric||[];
    if(fabric.length){
      const links=node(details,'div','poseLinks');
      for(const {frame} of fabric){
        const button=node(links,'button','','Fabric · F '+frame);
        button.onclick=event=>{event.stopPropagation();showFabric(frame)};
      }
    }
    const trail=(project.visualHistory||[]).filter((v,i,list)=>v.edit===e.id &&
      list.findIndex(p=>p.edit===v.edit && p.frame===v.frame)===i);
    if(trail.length){
      const jumps=node(details,'div','poseLinks');
      for(const pose of trail){
        const chip=node(jumps,'button','','F '+pose.frame+(pose.frame%1?' · 2×':''));
        chip.title=pose.issue+' '+pose.note;
        chip.onclick=event=>{
          event.stopPropagation();
          if(saving)return;
          if(pose.frame%1 && !project.smooth){message('Render double rate to inspect the in-between cel.');return}
          select(e,pose);
          if(pose.frame%1 && !smooth)playback(true,pose.frame);
          message(pose.issue+' '+pose.note);
        };
      }
    }
    const decision=node(row,'div','decision');
    const tag=node(decision,'span','tag');
    if(e.status==='applied')icon(tag,'check');
    node(tag,'span','',({applied:'Applied',pending:'Review',original:'Reverted'})[e.status]);
    if(e.status!=='applied'){
      node(decision,'button','apply','Apply').onclick=event=>change(event,e,'applied');
    }
    if(e.status!=='original' && !(e.status==='pending' && e.prior && e.checks?.sequence)){
      const undo=node(decision,'button');
      icon(undo,'undo');
      node(undo,'span','',e.status==='pending'?'Keep original':'Revert');
      undo.onclick=event=>change(event,e,'original');
    }
    if(e.prior){
      node(decision,'button','','Previous pass').onclick=event=>change(event,e,'restore');
    }
  }
}
async function change(event,e,status){
  event.stopPropagation();
  if(saving)return;
  saving=true;
  $('result').hidden=true;
  try{
    const wasSmooth=smooth;
    project=await api(status==='restore'?'restore':'decision',{id:e.id,status});
    clearTrial();
    $('runPanel').hidden=true;
    selected=project.edits.find(item=>item.start<=e.end && item.end>=e.start) || project.edits[0];
    images.clear();
    render();
    modes();
    if(wasSmooth || paired || project.smooth)playback(project.smooth,selected?mid(selected):current);
    else select(selected);
    setupTrials();
  }catch(err){ message(err.message) }
  finally{ saving=false }
}
function modes(){
  const el=$('mode');
  el.replaceChildren();
  const rate=n=>Number((project.fps*n).toFixed(2))+' fps';
  el.add(new Option(rate(1),'base'));
  if(project.smooth)el.add(new Option(rate(2),'smooth'));
  else if(project.canRender && !project.edits.some(e=>e.status==='pending'))
    el.add(new Option('Render '+rate(2),'render'));
  el.disabled=el.length===1;
}
function playback(useSmooth,n){
  clearTrial();
  video.pause();
  smooth=useSmooth;
  updateExport();
  startAt=smooth?n:Math.floor(n);
  $('seek').step=step();
  $('mode').value=smooth?'smooth':'base';
  paired=!smooth && !!project.paired;
  video.src=smooth?'comparison':paired?'paired/'+project.revision:'source';
  video.playbackRate=Number($('speed').value);
  $('result').hidden=true;
}
function scope(){
  const {start,end}=span();
  const ok=Number.isInteger(start)&&Number.isInteger(end)&&start>=(feedbackBase?.start??1)&&end>=start&&end<=(feedbackBase?.end??project.count);
  $('saveRequest').disabled=!ok;
  $('scope').textContent=ok?clock(at(start))+' – '+clock(at(end))+' · Up to 4 passes this round':
    feedbackBase?'Choose frames inside this pass, or select '+(hasApplied()?'Saved cut':'Original')+' for a different range.':'Choose a valid range.';
  if(ok)setRange(start,end);
}
function anotherPass(){
  if(saving)return;
  try{trialRequest()}catch(err){message(err.message);return}
  feedbackBase=currentSelection().trial;
  video.pause();
  $('first').value=range.start;
  $('last').value=range.end;
  for(const id of ['first','last']){
    $(id).min=feedbackBase?.start??1;
    $(id).max=feedbackBase?.end??project.count;
    $(id).oninput=scope;
  }
  scope();
  $('passStatus').textContent='';
  $('trialFeedback').textContent=feedbackBase?
    'Starting from Pass '+feedbackBase.turn+' · F'+feedbackBase.start+'–'+feedbackBase.end+' (unapproved). Describe changes relative to the right pane. Studio will recheck the entire pass.':
    hasApplied()?'Starting from the saved cut.':'Starting from the original.';
  $('local').hidden=!!feedbackBase || !project.canRender;
  $('pass').showModal();
  $('note').focus();
}
function span(){
  return {start:Number($('first').value),end:Number($('last').value)};
}
async function request(event){
  event.preventDefault();
  if(saving)return;
  const note=$('note').value.trim();
  if(!note){$('note').focus();$('passStatus').textContent='Describe what still looks wrong.';return}
  saving=true;
  $('saveRequest').disabled=true;
  try{
    await sync;
    const baseTrial=trialRequest();
    if(baseTrial!==(feedbackBase?.url||''))throw Error('The selected pass changed. Reopen feedback.');
    const job=await api('feedback',{...span(),note,smooth,baseTrial});
    $('note').value='';
    $('pass').close();
    follow(job);
  }catch(err){saving=false;$('passStatus').textContent=err.message}
  finally{$('saveRequest').disabled=false}
}
function follow(job){
  watchVersion++;
  clearTrial();
  draw(current);
  saving=true;
  for(const id of ['pass','automatic'])if($(id).open)$(id).close();
  $('result').hidden=true;
  setRange(job.start,job.end,false);
  showRun(job);
  watchRun();
}
async function listen(){
  try{
    if(!saving){
      const version=watchVersion;
      const job=await api('progress');
      if(version===watchVersion && !saving && job.job && job.job!==activeJob?.job &&
          (job.running || job.revision===project.revision || job.source==='chat'))follow(job);
    }
  }catch{/* Reconnect on the next poll. */}
  finally{setTimeout(listen,saving?750:400)}
}
async function timingPass(){
  if(saving)return;
  saving=true;
  $('passStatus').textContent='Building a new timing proposal locally…';
  for(const id of ['retime','saveRequest','cancel'])$(id).disabled=true;
  try{
    const {id}=await api('retime',span());
    project=await api('state');
    images.clear();
    selected=project.edits.find(e=>e.id===id);
    $('pass').close();
    modes();
    render();
    playback(false,mid(selected));
    setupTrials();
    message(selected.prior?'New timing proposal. Apply it or return to the previous pass.':'New timing proposal. Apply it or keep the original.');
  }catch(err){$('passStatus').textContent=err.message}
  finally{
    saving=false;
    for(const id of ['retime','saveRequest','cancel'])$(id).disabled=false;
  }
}
let activeJob=null;
function updateEditLog(job){
  const link=$('editLog');
  link.hidden=!job?.output || job.running || job.revision!==project.revision;
  if(!link.hidden)link.href=job.smooth?'smooth-report':'report';
}
function reviewEvidence(job){
  const rows=job.observations||[];
  const box=$('decisionLog');
  box.hidden=!rows.length && !job.strategy && !job.exportKind && !job.output;
  const final=job.exportKind || (job.output && !job.kept && !project.edits.length?
    (job.smooth?'Interpolation only':'No repairs applied'):'');
  $('reviewOutcome').textContent=job.running?
    (job.strategy?job.strategy+' at F '+job.target:'Review in progress'):
    [final,job.flags?.length?'Motion still needs review':''].filter(Boolean).join(' · ');
  const log=$('evidence');
  // Leave expanded decisions, keyboard focus and scrolling intact while polling.
  const key=job.job+'-'+rows.length;
  if(log.dataset.key===key)return;
  log.dataset.key=key;
  log.replaceChildren();
  for(const row of rows.slice().reverse()){
    const line=node(log,'div','observation');
    const jump=node(line,'button','jumpTo',row.frame?'F '+row.frame:'Section '+row.section);
    jump.disabled=!row.frame;
    jump.onclick=()=>{video.pause();seek(row.frame)};
    const body=node(line,'details');
    body.open=line===log.firstChild;
    const title=node(body,'summary');
    node(title,'strong','',row.method);
    const status=node(title,'span','',row.outcome);
    status.dataset.result=row.outcome;
    if(row.finding && row.finding!==row.reason)node(body,'p','',row.finding);
    if(row.gazeGoal)node(body,'p','','Both eyes · '+row.gazeGoal);
    node(body,'p','explanation',row.reason);
    for(const [key,label] of [['fullFrames','Full-shot frames'],['fullVideo','Full-shot playback']]){
      const check=row.gazeScene?.[key];
      if(!check)continue;
      const passed=check.decision==='pass' && check.confidence==='high' && !check.flagged.length;
      node(body,'p','',label+' · '+(passed?'Passed':'Needs review')+' · '+check.reason);
      for(const frame of check.flagged){
        const cue=node(body,'button','sourceCheck','F '+frame);
        cue.onclick=()=>{
          setZoom(1);
          seek(frame);
        };
      }
    }
    explainAgreement(body,row.approval);
    if(row.outcome==='Provisional'){
      node(body,'p','','Kept for refinement only. The export still uses the last approved cut.');
    }
    if(row.parentPass){
      const fixes=[];
      if(row.refinement?.gaze && row.refinement.frames?.length)fixes.push('gaze on '+haloLabel(row.refinement.frames.map(frame=>({frame}))));
      if(row.refinement?.projection)fixes.push('front-facing pace');
      if(row.refinement?.turnFrames?.length)fixes.push('shoulder turn');
      if(row.refinement?.haloFrames?.length)fixes.push('outline cleanup');
      if(row.refinement?.edgeFrames?.length)fixes.push('edge detail at F '+row.refinement.edgeFrames.join(', '));
      if(row.refinement?.jitterFrames?.length)fixes.push('local motion');
      node(body,'p','','Built on pass '+row.parentPass+(fixes.length?' to refine '+fixes.join(', '):'')+'.');
      if(row.refinement?.gaze && row.refinement.reason)node(body,'p','',row.refinement.reason);
    }
    for(const span of row.coatSpans||[]){
      const link=node(body,'button','sourceCheck','Coat edge · F '+span.start+'–'+span.end);
      link.dataset.safe=String(row.outcome==='Applied');
      link.onclick=()=>showCoat(span);
      node(body,'p','','The fabric faded across '+span.patches.length+' drawings. This correction uses the color at F '+span.anchors.join(' and F ')+' and follows each drawing’s own seam. It leaves the legs and frame timing unchanged.');
    }
    for(const patch of row.refinement?.fabric||[]){
      const link=node(body,'button','sourceCheck','F '+patch.frame+' · Pale fabric detail');
      link.dataset.safe=String(row.outcome==='Applied');
      link.onclick=()=>showFabric(patch.frame);
      node(body,'p','','The fold looked softer than the drawings on either side. The repair uses both neighbors to restore the line locally ('+patch.pixels.toLocaleString()+' pixels), with no retiming.');
    }
    if(row.stride?.turnLocked){
      node(body,'p','','Kept the approach through F '+row.stride.unchangedThrough+
        '. Rebuilt the exit using the last complete running cycle. The final pose changes.');
    }else if(row.stride?.edge){
      const {edge,step,donorFrames}=row.stride;
      node(body,'p','', 'Used F '+donorFrames.join('–')+' for a matching '+step+'-frame step at the '+edge+
        '. The '+edge+' pose changes and the intervening motion shifts '+step+' frames '+
        (edge==='opening'?'later':'earlier')+'. Duration stays the same.');
    }
    if(row.halo?.length){
      const frames=row.halo.map(r=>r.frame);
      const peak=row.halo.reduce((a,b)=>a.before>b.before?a:b);
      const cue=node(body,'button','sourceCheck','Halo check · '+haloLabel(row.halo));
      cue.dataset.safe=String(row.outcome==='Applied');
      cue.onclick=()=>{video.pause();setRange(frames[0],frames.at(-1));seek(peak.frame)};
      const verb=row.outcome==='Applied'?'Restored':'Tested restoring';
      node(body,'p','',verb+' the background around the silhouette. At F '+peak.frame+
        ' the average color difference from the original background fell from '+
        peak.before.toFixed(1)+' to '+peak.after.toFixed(1)+' on a 0–255 scale in the candidate.');
    }
    if(row.projection){
      const d=row.projection;
      const cue=node(body,'button','sourceCheck','F '+d.start+'–'+d.end+' · Front-facing run');
      cue.dataset.safe=String(d.safe);
      cue.onclick=()=>{video.pause();setRange(d.start,d.end);seek(d.frame)};
      node(body,'p','','Through the turn, the leg silhouette swept '+Math.round(100*d.motionRatio)+
        '% of the area it covered in the slower-moving of the two surrounding cycles.');
      if(d.travelChange!=null)node(body,'p','','Tracked lower-body movement in this trial changed by '+
        (100*d.travelChange).toFixed(1)+'% near F '+d.frame+'. The extra lift and swing ease in and out without retiming frames.');
    }
    if(row.turnTiming){
      const t=row.turnTiming;
      node(body,'p','',t.safe?'No sustained turn shift detected across '+t.samples+' samples at '+Number(t.fps.toFixed(2))+' fps.':t.reason);
    }
    if(row.playback){
      const t=row.playback;
      node(body,'p','','Synchronized video check · '+t.samples+' samples at '+Number(t.fps.toFixed(2))+' fps · '+
        (t.holds.length?t.holds.length+' unexpected holds':'no new holds'));
    }
    const pace=row.cadence;
    if(pace?.resultMs){
      node(body,'p','', 'Estimated step time · '+pace.sourceMs+' ms original → '+pace.resultMs+
        ' ms in this pass. Measured '+pace.resultSteps+' complete stances against '+pace.sourceSteps+' in the source.');
      if(pace.first && pace.last){
        const cue=node(body,'button','sourceCheck','F '+pace.first+'–'+pace.last+' · largest three-step timing change '+
          (100*Math.abs(pace.localChange)).toFixed(1)+'% '+(pace.localChange>0?'longer':pace.localChange<0?'shorter':''));
        cue.dataset.safe=String(pace.safe);
        cue.onclick=()=>{video.pause();setRange(pace.first,pace.last);seek((pace.first+pace.last)/2)};
      }
    }
    const check=row.protection;
    if(check?.minimum){
      const sample=check.maximum.motion>1.38?check.maximum:check.minimum;
      const pct=Math.round(100*sample.motion);
      const label='F '+sample.first+'–'+sample.last+' · '+sample.region+' half · '+pct+'% of original motion';
      const cue=node(body,'button','sourceCheck',label);
      cue.title='Estimated movement from tracked features and frame differences. Select to inspect this interval.';
      cue.dataset.safe=String(check.safe);
      cue.onclick=()=>{video.pause();setRange(sample.first,sample.last);seek((sample.first+sample.last)/2)};
    }
    if(row.cleaned?.length)node(body,'p','','Cleaned detached contours at F '+row.cleaned.join(', ')+'.');
    if(row.recheck)node(body,'p','', 'Follow-up review · '+row.recheck);
  }
}
function showGazeChecks(checks,running){
  const panel=$('gazeChecks');
  // Older finished runs can contain a queued proposal that was never sent.
  if(!running && checks && Object.values(checks).every(s=>s==='waiting'))checks=null;
  panel.hidden=!checks;
  panel.replaceChildren();
  if(!checks)return;
  const labels={frames:'Close-up frames',closeVideo:'Close-up motion',
                fullFrames:'Full-shot frames',fullVideo:'Full-shot motion'};
  const states={waiting:'Waiting',running:'Reviewing…',passed:'Passed',
                flagged:'Needs review',failed:'Failed',cancelled:'Stopped'};
  for(const [key,label] of Object.entries(labels)){
    const row=node(panel,'div');
    node(row,'span','',label);
    const status=checks[key] || 'waiting';
    node(row,'b','',states[status]).dataset.state=status;
  }
}
function showPassChecks(job,trial){
  const caption=$('checkCaption');
  const checks=trial?trial.evidence?.checks:job?.mode==='gaze' && job.gazeChecks;
  const turn=trial?.turn || job?.turn;
  showGazeChecks(checks,job?.running);
  caption.hidden=!turn || (!trial && $('gazeChecks').hidden);
  caption.textContent=(trial?.previous?'Previous round · ':'')+'Pass '+turn+
    (trial && !checks?' · Incomplete review':job?.running?' · Live checks':' · Review checks');
}
function showRun(job){
  setupMarks(job);
  if(job.running && job.ranges?.length>1 && activeJob?.rangeIndex!==job.rangeIndex)
    setRange(job.start,job.end,false);
  showPassChecks(job);
  updateEditLog(job);
  activeJob=job;
  liveTrials(job);
  $('runPanel').hidden=false;
  $('stopRun').hidden=!job.running;
  const deliveries={pending:'Report will be queued in the linked Codex chat.',queued:'Report queued in Codex.',
    offline:'Local timing only. Results stay here.',
    conversation:'Started in chat. Results return there.',unlinked:'No linked conversation. Results stay here.',
    resume:'Report queued. Open the original Codex chat to resume.',unknown:'Chat delivery unconfirmed. Review the result here.',
    failed:'Could not queue the chat report. Review the result here.'};
  $('delivery').textContent=deliveries[job.delivery]||'';
  $('delivery').dataset.alert=String(['failed','resume','unknown','unlinked'].includes(job.delivery));
  $('finding').textContent=job.running?(job.finding||''):job.observations?.length?'':[job.finding,job.verdict].filter(Boolean).join(' ');
  reviewEvidence(job);
  const outcome=job.output && !job.kept
    ? job.message.replace('Export ready',job.exportKind || 'No new repairs')
    : job.message==='No safer improvement'?'Kept current repair':job.message;
  const multiple=job.ranges?.length>1;
  const scope=multiple ? job.ranges.length+' ranges' : 'F '+pad(job.start,4)+'–'+pad(job.end,4);
  for(const mark of marks)mark.link.disabled=job.running;
  $('progress').textContent=scope+' · '+outcome+
    ' · '+job.passes+(job.running && job.persistent===false?' of 4 passes used':job.passes===1?' pass':' passes')+
    ' · '+job.kept+(job.kept===1?' pose adjustment':' pose adjustments');
  if(job.baseTrial)$('progress').textContent+=' · Started from Pass '+job.baseTrial.turn;
  $('flags').replaceChildren();
  if(job.mode!=='local'){
    $('progress').textContent+=' · Section '+job.section+' of '+job.sections;
    if(job.samples)$('progress').textContent+=' · '+job.samples+' timed samples at '+Number(job.fps.toFixed(3))+' fps';
    for(const flag of job.flags || []){
      const frameNumber=flag.frame || flag.start;
      const label=flag.frame?'F '+flag.frame+' · '+clock(at(flag.frame)):'F '+flag.start+'–'+flag.end;
      const item=node($('flags'),'button','',label+' · '+(job.observations?.some(r=>r.reason && flag.reason.includes(r.reason))?'Inspect unresolved motion':flag.reason.replace('Needs visual input · '+job.finding,'Check motion')));
      item.onclick=()=>seek(frameNumber);
      if(flag.preview && /^trial\/[a-f0-9]{12}\/\d+\/[1-8]$/.test(flag.preview)){
        const link=node($('flags'),'a','','View unapproved trial · current on left, trial on right');
        link.href=flag.preview;
        link.target='_blank';
        link.rel='noopener';
      }
    }
  }
  for(const btn of all('#another,#persistent,#markIn,#markOut,.decision button'))btn.disabled=job.running;
  if(job.running)$('mode').disabled=true;
}
function reviewOptions(){
  const visual=$('reviewer').value!=='local';
  $('automatic').querySelector('.destination').hidden=!visual;
  const sequence=$('reviewer').value==='sequence';
  const gaze=$('reviewer').value==='gaze';
  $('gazeHelp').hidden=!gaze;
  for(const opt of $('limit').options)opt.hidden=opt.value==='8' && !sequence && !gaze;
  if(!sequence && !gaze && $('limit').value==='8')$('limit').value='2';
  $('poseHelp').hidden=sequence || gaze;
  $('sequenceHelp').hidden=!sequence;
  $('limitLabel').hidden=$('visionOptions').hidden=!visual;
  $('localHelp').hidden=visual;
  $('startRun').textContent=visual?'Start Astra review':'Start local review';
  const size=Math.min(sequence?(smooth?64:128):gaze?48:24,Math.floor(140000000/(project.width*project.height))-4);
  const length=Number($('autoLast').value)-Number($('autoFirst').value)+1;
  const sections=sequence?Math.ceil((length-2)/(size-2)):Math.ceil(length/size);
  const total=sections*Number($('limit').value);
  $('estimate').textContent=sections>0?sections+' section'+(sections===1?'':'s')+' · Up to '+total+
    ' passes and '+total+' redraws, plus close-ups and verification.':'';
  if(sequence)$('estimate').textContent=sections>0?sections+' section'+(sections===1?'':'s')+' · Up to '+total+' motion passes and '+sections+' possible redraw'+(sections===1?'':'s')+', plus video checks.':'';
  if(gaze)$('estimate').textContent=sections>0?'Up to '+total+' comparisons. Each checks individual frames and source-rate video in close-up and in the full shot.':'';
  $('autoError').textContent=gaze && (smooth || project.count<2 || size<2)?'Use the original frame rate with a clip of at least two frames.':
    sequence && (length<4 || size<4)?'Choose at least four frames at a supported resolution.':
    (!visual || smooth) && !project.canRender?'Install the local RIFE model for this mode.':
    visual && size<1?'Resolution exceeds the motion review limit.':
    sections<=0?'Choose a valid range.':'';
  $('startRun').disabled=!!$('autoError').textContent;
}
async function watchRun(version=watchVersion){
  if(version!==watchVersion)return;
  try{
    const job=await api('progress');
    if(version!==watchVersion)return;
    if(!job.job)throw Error('Review session ended. Reload the page.');
    if(job.job!==activeJob?.job){follow(job);return}
    showRun(job);
    if(job.running){setTimeout(()=>watchRun(version),job.mode==='gaze'?250:750);return}
    const old=project.revision;
    const next=await api('state');
    if(version!==watchVersion)return;
    if(next.session?.job && next.session.job!==job.job){follow(next.session);return}
    project=next;
    saving=false;
    const focus=job.kept && project.focus || Math.floor((job.start+job.end)/2);
    selected=editsAt(focus) || project.edits[0];
    images.clear();
    render();
    modes();
    if(trialOwner!==job.job || old!==project.revision)
      playback(project.smooth && (smooth || old!==project.revision),old!==project.revision?focus:current);
    const target=currentSelection().trial || job;
    setRange(target.start,target.end,false);
    setupTrials();
    setRange(range.start,range.end);
  }catch(err){
    if(version!==watchVersion)return;
    $('progress').textContent='Reconnecting to the local review… '+err.message;
    setTimeout(()=>watchRun(version),2500);
  }
}
function automatic(){
  if(saving)return;
  video.pause();
  $('autoFirst').value=range.start;
  $('autoLast').value=range.end;
  $('autoFirst').max=$('autoLast').max=project.count;

  reviewOptions();
  $('automatic').showModal();
}
async function startReview(event){
  event.preventDefault();
  if(saving)return;
  saving=true;
  try{
    const job=await api('persistent',{start:Number($('autoFirst').value),end:Number($('autoLast').value),smooth,
      mode:$('reviewer').value,limit:$('reviewer').value==='local'?8:Number($('limit').value),focus:$('reviewer').value!=='local'?$('focus').value:''});
    follow(job);
  }catch(err){saving=false;$('autoError').textContent=err.message}
}
async function init(){
  tabHeaders['X-Studio-Tab']=crypto.randomUUID();
  window.addEventListener('pageshow',event=>{if(event.persisted)location.reload()});
  window.addEventListener('pagehide',()=>{
    fetch('leave',{method:'POST',headers:tabHeaders,keepalive:true}).catch(()=>{});
  });
  project=await api('state');
  $('newRepair').href=project.home;
  const {width,height,fps,count,name,edits}=project;
  document.title=name+' · Animation Fix Studio';
  $('file').textContent=name;
  if(project.request){
    $('focus').value=project.request.focus;
    const refs=project.request.references;
    if(refs.length)all('.references').forEach(el=>{
      el.textContent='Also sends reference previews from '+refs.join(', ')+'. ';
    });
    if(count<4){
      $('reviewer').value='astra';
      $('limit').value='2';
    }
  }
  $('seek').max=count;
  const ticks=window.innerWidth<600?4:8;
  for(let i=0;i<=ticks;i++){
    const sec=count/fps*i/ticks;
    const label=node($('ruler'),'span','',count/fps<=12?sec.toFixed(2)+'s':stamp(sec));
    label.style.left=i/ticks*100+'%';
  }
  all('.meta').forEach(el=>el.textContent=width+' × '+height+'  /  '+Number(fps.toFixed(3))+' fps');
  canvases.forEach(c=>{
    c.width=Math.min(width,1440);
    c.height=Math.round(c.width*height/width);
    c.parentNode.style.maxWidth= Math.min(100,56*width/height)+'vh';
    bindPan(c);
  });
  selected=edits.find(e=>e.status==='pending') || editsAt(project.focus) || edits[0];
  setupMarks(project.session);
  bindRange();
  if(project.selection)setRange(project.selection.start,project.selection.end,false);
  else if(marks.length && (!project.session?.job || (project.session.ranges?.length>1 && !project.session.running)))
    setRange(marks[0].start,marks[0].end,false);
  else if(project.session?.job)setRange(project.session.start,project.session.end,false);
  else useEdit(selected,false);
  all('.destination').forEach(el=>el.textContent=project.chatLinked?
    'A completion report goes to the Codex chat that opened this player.':
    'No linked Codex chat. Results will appear here.');
  render();
  video.onloadedmetadata=()=>seek(startAt);
  video.onseeked=()=>draw(current);
  video.onloadeddata=()=>{if(!video.seeking)draw(current)};
  video.onerror=()=>message('Could not play the preview. This player requires H.264 support.');
  video.onplay=()=>{icon($('toggle'),'pause');$('toggle').setAttribute('aria-label','Pause')};
  video.onpause=()=>{
    icon($('toggle'),'play');
    $('toggle').setAttribute('aria-label','Play');
    if(!video.seeking)draw(current);
  };
  video.onended=()=>{if(loop){seek(loopStart);toggle()}};
  modes();
  const focus=selected && inEdit(selected,project.focus)?project.focus:selected?mid(selected):1;
  playback(project.smooth && project.selection?.smooth!==false,marks.length?range.start:focus);
  $('mode').onchange=async()=>{
    if($('mode').value!=='render'){playback($('mode').value==='smooth',current);setupTrials();setRange(range.start,range.end);return}
    video.pause();
    saving=true;
    $('mode').disabled=true;
    message('Rendering extra frames locally. This can take a few minutes.');
    try{
      await api('smooth',{});
      project=await api('state');
      modes();
      playback(project.smooth,current);
    }catch(err){message(err.message);modes()}
    finally{saving=false}
  };
  setTimeout(listen,2000);
  $('another').onclick=anotherPass;
  $('persistent').onclick=automatic;
  $('dismiss').onclick=()=>$('automatic').close();
  $('whole').onclick=()=>{$('autoFirst').value=1;$('autoLast').value=project.count;reviewOptions()};
  for(const id of ['reviewer','limit','autoFirst','autoLast'])$(id).oninput=reviewOptions;
  $('reviewer').oninput=()=>{
    $('limit').value=['sequence','gaze'].includes($('reviewer').value)?'8':'2';
    reviewOptions();
  };
  $('autoForm').onsubmit=startReview;
  $('stopRun').onclick=async()=>{
    const version=watchVersion;
    try{
      const stopped=await api('stop',{job:activeJob.job});
      if(version===watchVersion && activeJob.running && stopped.job===activeJob.job)showRun(stopped);
    }
    catch(err){message(err.message)}
  };
  if(project.session?.job && (project.session.running || project.session.revision===project.revision)){
    showRun(project.session);
    if(!project.session.running)setupTrials();
    if(project.session.running){saving=true;watchRun()}
  }else setupTrials();
  if(!project.selection)shareSelection();
  $('pass').oncancel=e=>{if(saving)e.preventDefault()};
  $('cancel').onclick=()=>$('pass').close();
  $('here').onclick=()=>{$('first').value=$('last').value=Math.floor(current);scope()};
  $('feedback').onsubmit=request;
  $('retime').onclick=timingPass;
  video.requestVideoFrameCallback(tick);
  $('toggle').onclick=toggle;
  $('back').onclick=()=>seek(current-step());
  $('forward').onclick=()=>seek(current+step());
  $('speed').onchange=()=>video.playbackRate=Number($('speed').value);
  $('muteBtn').onclick=()=>{video.muted=!video.muted;icon($('muteBtn'),video.muted?'mute':'volume')};
  $('repeat').onclick=()=>{
    loop=!loop;
    $('repeat').setAttribute('aria-pressed',loop);
    if(loop){seek(loopStart);toggle()}
  };
  $('crop').onclick=()=>{
    setZoom(zoom===1?(selected?'auto':2):1);
  };
  $('zoomLevel').onchange=event=>setZoom(event.target.value);
  $('seek').oninput=event=>seek(Number(event.target.value));
  $('timeline').onpointerdown=event=>{
    if(event.target.closest('button,input'))return;
    const rect=$('timeline').getBoundingClientRect();
    seek(1+Math.floor((event.clientX-rect.x)/rect.width*count));
  };
  document.onkeydown=event=>{
    if($('pass').open || $('automatic').open || event.target.matches('select,input,textarea') || event.metaKey || event.altKey || event.ctrlKey)return;
    if(event.code==='KeyI')$('markIn').click();
    if(event.code==='KeyO')$('markOut').click();
    if(event.code==='Space' && !event.target.matches('button')){event.preventDefault();toggle()}
    if(event.key==='ArrowLeft' || event.key==='ArrowRight'){
      event.preventDefault();
      seek(current+(event.key==='ArrowLeft'?-step():step()));
    }
  };
  $('export').onclick=exportCurrent;
}
init().catch(err=>message(err.message));
