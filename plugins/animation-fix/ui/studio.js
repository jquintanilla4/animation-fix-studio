'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const video = $('source');
const canvases = all('canvas');
const contexts = canvases.map(c => c.getContext('2d',{alpha:false}));
const colors = ['#ffbf67','#b99aff','#70caff','#53edcd','#ff93b5'];
const images = new Map();
let project, current=1, selected, zoom=false, loop=false, saving=false;
let smooth=false, paired=false, startAt=1;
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
  $('result').hidden=false;
  $('result').textContent=text;
}
async function api(route,body){
  const res=await fetch(route,body ? {method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({revision:project.revision,...body})} : {});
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
  if(!zoom || !selected)return [0,0,w,h];
  const [x,y,bw,bh]=selected.box;
  const k=Math.min(.72,1.25*Math.max(bw/w,bh/h));
  return [Math.max(0,Math.min(w-w*k,x+bw/2-w*k/2)),Math.max(0,Math.min(h-h*k,y+bh/2-h*k/2)),w*k,h*k];
}
function draw(n){
  if(video.readyState<2)return;
  current=frame(smooth?n:Math.floor(n));
  const e=editsAt(current);
  const [x,y,w,h]=region();
  const img=smooth||paired?null:patch(current);
  contexts.forEach((ctx,i)=>{
    const src=i && img?.naturalWidth ? img : video;
    const sw=(src.videoWidth || src.naturalWidth)/(smooth||paired?2:1);
    const k=sw/project.width;
    const v=(src.videoHeight || src.naturalHeight)/project.height;
    ctx.drawImage(src,x*k+(smooth||paired?i*sw:0),y*v,w*k,h*v,0,0,ctx.canvas.width,ctx.canvas.height);
    const mark=ctx.canvas.nextElementSibling;
    mark.hidden=!e || !video.paused || zoom;
    if(!mark.hidden){
      const [a,b,c,d]=e.box;
      Object.assign(mark.style,{left:a/w*100+'%',top:b/h*100+'%',width:c/w*100+'%',height:d/h*100+'%'});
    }
  });
  $('after').textContent=e?.status==='pending'?'Proposed':e?.status==='original'?'Original':'After';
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
const startLoop=()=>frame(range.start-Math.round(project.fps*.42));
const endLoop=()=>frame(range.end+Math.round(project.fps*.42));
function tick(t,metadata){
  if(!video.paused && !video.seeking){
    const n=frame(1+Math.floor(metadata.mediaTime*project.fps/step()+.01)*step());
    if(loop && n>endLoop())seek(startLoop(),false);
    else draw(n);
  }
  video.requestVideoFrameCallback(tick);
}
function toggle(){
  if(!video.paused){ video.pause(); return; }
  if(loop && (current<startLoop() || current>=endLoop()))seek(startLoop());
  else if(current>=project.count)seek(1);
  video.play().catch(err=>message(err.message));
}
function select(e){
  selected=e;
  if(!saving)useEdit(e);
  all('[data-edit]').forEach(el=>el.classList.toggle('chosen',el.dataset.edit===e.id));
  seek(mid(e));
}
function render(){
  const {edits,count,fps}=project;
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
  $('crop').disabled=!edits.length;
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
          select({...e,box:pose.box});
          if(pose.frame%1 && !smooth)playback(true,pose.frame);
          else seek(pose.frame);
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
    $('runPanel').hidden=true;
    selected=project.edits.find(item=>item.start<=e.end && item.end>=e.start) || project.edits[0];
    images.clear();
    render();
    modes();
    if(wasSmooth || paired || project.smooth)playback(project.smooth,selected?mid(selected):current);
    else select(selected);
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
  video.pause();
  smooth=useSmooth;
  startAt=smooth?n:Math.floor(n);
  $('seek').step=step();
  $('mode').value=smooth?'smooth':'base';
  paired=!smooth && !!project.paired;
  video.src=smooth?'comparison':paired?'paired/'+project.revision:'source';
  video.playbackRate=Number($('speed').value);
  $('result').hidden=true;
}
let range, drag, sync=Promise.resolve();
function setRange(start,end,share=true){
  range={start,end};
  $('rangeBand').style.left=position(start);
  $('rangeBand').style.width=100*(end-start+1)/project.count+'%';
  $('selection').textContent='F '+start+'–'+end+'  ·  '+clock(at(start))+' – '+clock(at(end));
  if(share && !saving){
    const body={...range,smooth,revision:project.revision};
    sync=sync.then(()=>api('selection',body)).catch(err=>message('Could not share this range with chat. '+err.message));
  }
}
function useEdit(edit,share=true){
  const halo=haloRows(edit);
  const bounds=halo.length && (edit.checks.outline || edit.checks.plan?.action==='halo')
    ? [halo[0].frame,halo.at(-1).frame] : edit?.checks?.sequence;
  setRange(bounds?.[0] || edit?.start || 1,bounds?.[1] || edit?.end || project.count,share);
}
function bindRange(){
  const track=$('rangeTrack');
  const locate=e=>{
    const box=track.getBoundingClientRect();
    return frame(1+Math.floor((e.clientX-box.left)*project.count/box.width));
  };
  track.onpointerdown=e=>{
    if(saving || e.button!==0 || drag)return;
    video.pause();
    track.setPointerCapture(e.pointerId);
    const edge=e.target.dataset.edge;
    drag={id:e.pointerId,original:range,anchor:edge==='start'?range.end:edge==='end'?range.start:locate(e)};
    if(!edge)setRange(drag.anchor,drag.anchor,false);
  };
  track.onpointermove=e=>{
    if(e.pointerId!==drag?.id)return;
    const n=locate(e);
    setRange(Math.min(n,drag.anchor),Math.max(n,drag.anchor),false);
    seek(n);
  };
  track.onpointerup=e=>{
    if(e.pointerId!==drag?.id)return;
    drag=null;
    setRange(range.start,range.end);
    seek(range.start);
  };
  track.onlostpointercapture=e=>{
    if(e.pointerId!==drag?.id)return;
    setRange(drag.original.start,drag.original.end,false);
    drag=null;
  };
  $('markIn').onclick=()=>{
    const n=Math.floor(current);
    setRange(n,Math.max(n,range.end));
  };
  $('markOut').onclick=()=>{
    const n=Math.floor(current);
    setRange(Math.min(n,range.start),n);
  };
}
function scope(){
  const {start,end}=span();
  const ok=Number.isInteger(start)&&Number.isInteger(end)&&start>=1&&end>=start&&end<=project.count;
  $('saveRequest').disabled=!ok;
  $('scope').textContent=ok?clock(at(start))+' – '+clock(at(end))+
    (end-start>=3?' · Sequence · Up to 8 passes per section':' · Pose · Up to 2 passes with GPT Image'):'Choose a valid range.';
  if(ok)setRange(start,end);
}
function anotherPass(){
  if(saving)return;
  video.pause();
  $('first').value=range.start;
  $('last').value=range.end;
  for(const id of ['first','last']){
    $(id).max=project.count;
    $(id).oninput=scope;
  }
  scope();
  $('passStatus').textContent='';
  $('local').hidden=!project.canRender;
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
    const job=await api('feedback',{...span(),note,smooth});
    $('note').value='';
    $('pass').close();
    follow(job);
  }catch(err){saving=false;$('passStatus').textContent=err.message}
  finally{$('saveRequest').disabled=false}
}
function follow(job){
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
      const job=await api('progress');
      if(!saving && job.job && job.job!==activeJob?.job &&
          (job.running || job.revision===project.revision || job.source==='chat'))follow(job);
    }
  }catch{/* Reconnect on the next poll. */}
  finally{setTimeout(listen,2000)}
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
    message(selected.prior?'New timing proposal. Apply it or return to the previous pass.':'New timing proposal. Apply it or keep the original.');
  }catch(err){$('passStatus').textContent=err.message}
  finally{
    saving=false;
    for(const id of ['retime','saveRequest','cancel'])$(id).disabled=false;
  }
}
let activeJob=null;
function downloads(file,double){
  message('Saved '+file);
  for(const [href,label] of [['movie','Download MP4'],['report','Edit log']]){
    const a=node($('result'),'a','',label);
    a.href=(double?'smooth-':'')+href;
    a.download='';
  }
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
    node(body,'p','explanation',row.reason);
    explainAgreement(body,row.approval);
    if(row.outcome==='Provisional'){
      node(body,'p','','Kept for refinement only. The export still uses the last approved cut.');
    }
    if(row.parentPass){
      const fixes=[];
      if(row.refinement?.projection)fixes.push('front-facing pace');
      if(row.refinement?.turnFrames?.length)fixes.push('shoulder turn');
      if(row.refinement?.haloFrames?.length)fixes.push('outline cleanup');
      if(row.refinement?.edgeFrames?.length)fixes.push('edge detail at F '+row.refinement.edgeFrames.join(', '));
      if(row.refinement?.jitterFrames?.length)fixes.push('local motion');
      node(body,'p','','Built on pass '+row.parentPass+(fixes.length?' to refine '+fixes.join(', '):'')+'.');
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
function showRun(job){
  activeJob=job;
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
  const outcome=job.message==='No safer improvement'?'Kept current repair':job.message;
  $('progress').textContent='F '+pad(job.start,4)+'–'+pad(job.end,4)+' · '+outcome+
    ' · '+job.passes+(job.passes===1?' pass':' passes')+
    ' · '+job.kept+(job.kept===1?' pose adjustment':' pose adjustments');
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
    if(job.output && !job.running)downloads(job.output,job.smooth);
  }
  for(const btn of all('#another,#persistent,#markIn,#markOut,#export,.decision button'))btn.disabled=job.running;
  if(job.running)$('mode').disabled=true;
}
function reviewOptions(){
  const visual=$('reviewer').value!=='local';
  $('automatic').querySelector('.destination').hidden=!visual;
  const sequence=$('reviewer').value==='sequence';
  $('limit').options[0].hidden=!sequence;
  if(!sequence && $('limit').value==='8')$('limit').value='2';
  $('poseHelp').hidden=sequence;
  $('sequenceHelp').hidden=!sequence;
  $('limitLabel').hidden=$('visionOptions').hidden=!visual;
  $('localHelp').hidden=visual;
  $('startRun').textContent=visual?'Start Astra review':'Start local review';
  const size=Math.min(sequence?(smooth?64:128):24,Math.floor(140000000/(project.width*project.height))-4);
  const length=Number($('autoLast').value)-Number($('autoFirst').value)+1;
  const sections=sequence?Math.ceil((length-2)/(size-2)):Math.ceil(length/size);
  const total=sections*Number($('limit').value);
  $('estimate').textContent=sections>0?sections+' section'+(sections===1?'':'s')+' · Up to '+total+
    ' passes and '+total+' redraws, plus close-ups and verification.':'';
  if(sequence)$('estimate').textContent=sections>0?sections+' section'+(sections===1?'':'s')+' · Up to '+total+' motion passes and '+sections+' possible redraws, plus video checks.':'';
  $('autoError').textContent=sequence && (length<4 || size<4)?'Choose at least four frames at a supported resolution.':
    (!visual || smooth) && !project.canRender?'Install the local RIFE model for this mode.':
    visual && size<1?'Resolution exceeds the motion review limit.':
    sections<=0?'Choose a valid range.':'';
  $('startRun').disabled=!!$('autoError').textContent;
}
async function watchRun(){
  try{
    const job=await api('progress');
    if(!job.job)throw Error('Review session ended. Reload the page.');
    showRun(job);
    if(job.running){setTimeout(watchRun,750);return}
    const old=project.revision;
    project=await api('state');
    saving=false;
    const focus=job.kept && project.focus || Math.floor((job.start+job.end)/2);
    selected=editsAt(focus) || project.edits[0];
    images.clear();
    render();
    modes();
    playback(project.smooth && (smooth || old!==project.revision),old!==project.revision?focus:current);
    setRange(job.start,job.end);
    if(job.output && job.revision===project.revision)downloads(job.output,job.smooth);
  }catch(err){
    $('progress').textContent='Reconnecting to the local review… '+err.message;
    setTimeout(watchRun,2500);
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
      mode:$('reviewer').value,limit:Number($('limit').value),focus:$('reviewer').value!=='local'?$('focus').value:''});
    follow(job);
  }catch(err){saving=false;$('autoError').textContent=err.message}
}
async function init(){
  project=await api('state');
  const {width,height,fps,count,name,edits}=project;
  document.title=name+' · Animation Fix Studio';
  $('file').textContent=name;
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
    c.onclick=toggle;
  });
  selected=edits.find(e=>e.status==='pending') || editsAt(project.focus) || edits[0];
  bindRange();
  if(project.selection)setRange(project.selection.start,project.selection.end,false);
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
  video.onended=()=>{if(loop){seek(startLoop());toggle()}};
  modes();
  playback(project.smooth && project.selection?.smooth!==false,selected && inEdit(selected,project.focus)?project.focus:selected?mid(selected):1);
  $('mode').onchange=async()=>{
    if($('mode').value!=='render'){playback($('mode').value==='smooth',current);setRange(range.start,range.end);return}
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
  if(!project.session?.running)setRange(range.start,range.end);
  setTimeout(listen,2000);
  $('another').onclick=anotherPass;
  $('persistent').onclick=automatic;
  $('dismiss').onclick=()=>$('automatic').close();
  $('whole').onclick=()=>{$('autoFirst').value=1;$('autoLast').value=project.count;reviewOptions()};
  for(const id of ['reviewer','limit','autoFirst','autoLast'])$(id).oninput=reviewOptions;
  $('reviewer').oninput=()=>{
    $('limit').value=$('reviewer').value==='sequence'?'8':'2';
    reviewOptions();
  };
  $('autoForm').onsubmit=startReview;
  $('stopRun').onclick=async()=>{
    try{showRun(await api('stop',{job:activeJob.job}))}
    catch(err){message(err.message)}
  };
  if(project.session?.job && (project.session.running || project.session.revision===project.revision)){
    showRun(project.session);
    if(project.session.running){saving=true;watchRun()}
  }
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
    if(loop){seek(startLoop());toggle()}
  };
  $('crop').onclick=()=>{
    zoom=!zoom;
    $('crop').setAttribute('aria-pressed',zoom);
    if(!inEdit(selected,current))select(selected);
    else draw(current);
  };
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
  $('export').onclick=async()=>{
    if(saving)return;
    saving=true;
    video.pause();
    $('export').disabled=true;
    message('Rendering the applied repairs…');
    try{
      const {file}=await api('export',{smooth});
      if(!smooth && !paired){
        project=await api('state');
        if(project.paired)playback(false,current);
      }
      downloads(file,smooth);
      if(project.edits.some(e=>e.status==='pending'))node($('result'),'span','','Pending edits stayed original.');
    }catch(err){ message(err.message) }
    finally{saving=false;$('export').disabled=false}
  };
}
init().catch(err=>message(err.message));
