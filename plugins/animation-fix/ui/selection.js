'use strict';

let trialFrames=null,trialVersion=0,trialOwner=null,displayedView=null;
let feedbackBase=null,exporting=false;
function hasProposal(){
  return project.edits.some(e=>e.status==='pending');
}
function hasApplied(){
  return project.edits.some(e=>e.status==='applied');
}
function defaultView(){
  return hasProposal()?'proposed':hasApplied()?'saved':'original';
}
// The menu requests a view. Feedback, rendering and export use this snapshot.
function currentSelection(){
  const view=smooth?(hasProposal()?'smooth-proposal':'smooth'):displayedView || defaultView();
  const trial=trialOwner && !smooth ? project.gazeTrials?.find(t=>t.url===view) : null;
  return {view,trial,ready:!trial || !!trialFrames,range};
}
function exportSelection(){
  const {view,trial,ready}=currentSelection();
  if(trial){
    const requested=!trial.previous && trial.turn===1 && (project.session.adjustment || project.session.baseTrial);
    const label=requested?'Requested':(trial.previous?'previous ':'')+'Pass '+trial.turn;
    return {view,label,ready,unapproved:true};
  }
  const label={original:'original',saved:'saved cut',proposed:'proposal',
    smooth: Number((project.fps*2).toFixed(2))+' fps','smooth-proposal':'smooth proposal'}[view];
  return {view,label,ready:!!label,unapproved:view==='proposed' || view==='smooth-proposal'};
}
function updateExport(){
  const {label,ready,unapproved}=exportSelection();
  const button=$('export');
  button.disabled=exporting || !ready;
  button.textContent=exporting?'Exporting…':'Export '+(label || 'MP4');
  button.title=ready?'Download the full '+label+' MP4'+(unapproved?' (unapproved)':''):'Loading the selected preview…';
}
async function exportCurrent(){
  const {view,label,ready,unapproved}=exportSelection();
  if(exporting || !ready)return;
  exporting=true;
  updateExport();
  video.pause();
  message('Preparing '+label+'…');
  try{
    const {file,url}=await api('export',{view});
    if(!url)throw Error('Reopen Studio with the updated player to export this view.');
    message(unapproved?'Unapproved preview exported.':'Export ready.');
    const link=node($('result'),'a','','Download '+label+' MP4');
    link.href=url;
    link.download=file;
    link.click();
  }catch(err){message(err.message)}
  finally{exporting=false;updateExport()}
}
function trialRequest(){
  const {trial,ready}=currentSelection();
  if(!ready)throw Error('Wait for the selected pass to load.');
  return trial?.url || '';
}
function clearTrial(){
  trialVersion++;
  trialOwner=null;
  displayedView=null;
  trialFrames=null;
  $('followLabel').hidden=true;
  $('followLatest').checked=true;
  $('trial').hidden=true;
  $('trialNotice').hidden=true;
  updateExport();
  $('mode').hidden=false;
  $('after').classList.remove('preview');
  $('after').textContent='Loading preview…';
}
function validating(t){
  return activeJob?.running && activeJob.job===trialOwner && activeJob.turn===t.turn &&
    activeJob.section===(t.section||1);
}
function trialNotice(t){
  if(!activeJob?.running)showPassChecks(activeJob,t);
  const name=t.previous?'Previous round · Pass '+t.turn:
    (project.session.adjustment || project.session.baseTrial) && t.turn===1?'Requested adjustment · Pass 1':'Pass '+t.turn;
  const state=validating(t)?'Unapproved · Validating':'Unapproved';
  const latest=project.gazeTrials.at(-1);
  const update=activeJob?.running && latest.url!==t.url?' Pass '+latest.turn+' is available.':'';
  const e=t.evidence;
  const why=t.recommended && e?' Recommended for review · '+e.motion+'/2 motion checks passed.'+
    (e.numeric===false?' Numerical checks flagged.':'')+(e.frames<2?' Frame review flagged.':''):'';
  $('trialNotice').textContent=state+' · '+name+' on the right for F'+t.start+'–'+t.end+
    '.'+(hasApplied()?' The saved cut excludes this preview.':'')+why+update;
}
function passOption(label,value,trial){
  const badges=[];
  if(trial.newest)badges.push(['newest','● Newest']);
  if(trial.recommended)badges.push(['recommended','★ Recommended for review']);
  if(trial.turn && validating(trial))badges.push(['validating','Validating']);
  // Native menus on older browsers expose only option text.
  const rich=typeof CSS!=='undefined' && CSS.supports('appearance','base-select');
  const text=[label,...badges.map(b=>b[1])].join('   ');
  const option=new Option(rich?label:text,value);
  if(rich){
    option.setAttribute('aria-label',text);
    for(const [kind,title] of badges)node(option,'span','passBadge '+kind,' '+title);
  }
  return option;
}
function setupTrials(){
  const list=$('trial');
  const same=trialOwner && trialOwner===project.session?.job;
  const choice=same?displayedView:null;
  if(!same)clearTrial();
  const trials=project.gazeTrials || [];
  const applied=hasApplied();
  const initial=defaultView();
  if(smooth || (!trials.length && initial==='original')){
    list.replaceChildren();
    if(same)clearTrial();
    if(!smooth && project.session?.mode==='gaze' && project.session.flags?.length && !project.session.kept){
      $('trialNotice').hidden=false;
      $('trialNotice').textContent='No playable trial for this run. Both panes show the original.';
    }
    draw(current);
    return;
  }
  trialOwner=trials.length?project.session.job:null;
  const follow=$('followLatest');
  $('followLabel').hidden=!trials.length || !project.session?.running;
  const saved=applied && project.savedNewest && !project.session?.running;
  list.replaceChildren();
  if(initial==='proposed')list.add(new Option('Proposed cut','proposed'));
  if(applied)list.add(passOption('Saved cut','saved',{newest:saved,recommended:saved}));
  if(initial==='original')list.add(new Option('Original','original'));
  list.hidden=false;
  for(const t of trials){
    const label=t.previous?'Previous · Pass '+t.turn:
      (project.session.adjustment || project.session.baseTrial) && t.turn===1?'Requested · 1':'Pass '+t.turn;
    list.add(passOption(label+' · F'+t.start+'–'+t.end,t.url,t));
  }
  if(initial!=='original')list.add(new Option('Original','original'));
  const display=async(automatic=false)=>{
    const version=++trialVersion;
    displayedView=list.value;
    const {trial}=currentSelection();
    trialFrames=null;
    $('mode').hidden=!!trial || (list.value==='original' && initial!=='original');
    $('trialNotice').hidden=false;
    updateExport();
    $('trialNotice').textContent=trial?'Loading pass '+trial.turn+'…':
      list.value==='original'?'Original selected. Both panes show the source.':
      list.value==='proposed'?'Unapproved proposal on the right.':
      'Showing the saved cut.';
    draw(current);
    if(!trial){showPassChecks(activeJob);return}
    const focus=Math.floor((trial.start+trial.end)/2);
    if(video.readyState<1)startAt=focus;
    else if(video.paused && (!automatic || !same) && !inEdit(trial,current))seek(focus);
    $('after').textContent='Loading trial…';
    try{
      const crops=await api(trial.url);
      const frames=new Map();
      for(const [n,[x,y,encoded]] of Object.entries(crops)){
        const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
        const bitmap=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
        if(version!==trialVersion)return;
        frames.set(Number(n),{x,y,bitmap});
      }
      if(version!==trialVersion)return;
      trialFrames=frames;
      updateExport();
      trialNotice(trial);
      draw(current);
      shareSelection();
    }catch(err){
      if(version!==trialVersion)return;
      list.value=initial;
      await display(true);
      shareSelection();
      message('Trial preview unavailable.');
    }
  };
  list.onchange=()=>{
    follow.checked=false;
    const trial=trials.find(t=>t.url===list.value);
    if(trial && !project.session.running && !saving)setRange(trial.start,trial.end,false);
    const loading=display();
    if(!trial)shareSelection();
    return loading;
  };
  if(!trials.length){list.value=initial;display(true);return}
  const latest=trials.at(-1).url;
  follow.onchange=()=>{
    if(follow.checked && list.value!==latest){list.value=latest;display()}
  };
  const tracking=project.session.running && follow.checked;
  if(same && (!tracking || choice===latest) && Array.from(list.children).some(option=>option.value===choice)){
    list.value=choice;
    updateExport();
    if(trialFrames){
      trialNotice(project.gazeTrials.find(t=>t.url===choice));
      draw(current);
    }
    return;
  }
  const parent=project.gazeTrials.find(t=>t.previous && t.turn===project.session.baseTrial?.turn && t.section===project.session.baseTrial.section);
  // Feedback stores an empty pass ID for the project's current baseline.
  const pinned=project.selection?.baseTrial===''?initial:project.selection?.baseTrial;
  const restore=!same && !project.session.running && (pinned===initial || project.gazeTrials.some(t=>t.url===pinned));
  list.value=restore?pinned:parent?parent.url:project.session.kept?initial:tracking?latest:(project.session.adjustment || project.session.baseTrial)?
    project.gazeTrials[0].url:latest;
  const preferred=trials.find(t=>t.url===list.value);
  if(preferred && range && !project.session.running && !containsRange(preferred,range)){
    if(project.selection || marks.length)
      list.value=trials.findLast(t=>containsRange(t,range))?.url || initial;
    else setRange(preferred.start,preferred.end,false);
  }
  display(true);
}
function liveTrials(job){
  if(!job.running || job.mode!=='gaze' || job.kept || job.revision!==project.revision ||
     job.job!==activeJob?.job || !job.gazeRenders?.length)return;
  if(smooth)playback(false,current);
  const changed=trialOwner!==job.job || project.gazeTrials?.at(-1)?.url!==job.gazeRenders.at(-1).url ||
    project.session?.turn!==job.turn;
  project.session=job;
  project.gazeTrials=job.gazeRenders;
  if(changed)setupTrials();
}

let range, drag, sync=Promise.resolve();
let marks=[];
const containsRange=(outer,inner)=>outer.start<=inner.start && inner.end<=outer.end;
const frameLabel=(start,end)=>'F '+start+(start===end?'':'–'+end);
function reviewMarks(job){
  // Intake marks survive later single-range feedback jobs. Automatic plans
  // can also contain disjoint intervals even when the user did not mark any.
  const requested=project.request?.ranges;
  const spans=requested?.length>1 ? requested.map(([start,end])=>({start,end})) : job?.ranges;
  return spans?.length>1 ? spans : [];
}
function setupMarks(job){
  const spans=reviewMarks(job);
  if(spans.length===marks.length && spans.every(({start,end},i)=>start===marks[i].start && end===marks[i].end))return;
  const links=$('reviewRanges'),track=$('rangeMarks');
  links.replaceChildren();
  track.replaceChildren();
  $('rangeLabel').textContent=spans.length?'Fix ranges':'Fix range';
  marks=spans.map(({start,end},i)=>{
    const label=frameLabel(start,end);
    const link=node(links,'button','',label);
    link.title='Select '+label;
    link.onclick=()=>chooseMark(i);
    const band=node(track,'span');
    band.dataset.mark=String(i);
    band.title=link.title;
    band.style.left=position(start);
    band.style.width=100*(end-start+1)/project.count+'%';
    return {start,end,link,band};
  });
  if(range)highlightMarks();
}
function highlightMarks(){
  const context=Math.round(project.fps*.42);
  loopStart=frame(range.start-context);
  loopEnd=frame(range.end+context);
  for(const mark of marks){
    mark.link.setAttribute('aria-pressed',String(containsRange(mark,range)));
    mark.band.hidden=mark.start===range.start && mark.end===range.end;
    if(mark.end<range.start)loopStart=Math.max(loopStart,mark.end+1);
    if(mark.start>range.end)loopEnd=Math.min(loopEnd,mark.start-1);
  }
}
function chooseMark(index){
  if(saving || drag)return;
  const {start,end}=marks[index];
  video.pause();
  setRange(start,end);
  seek(start);
}
function setRange(start,end,share=true){
  range={start,end};
  $('rangeBand').style.left=position(start);
  $('rangeBand').style.width=100*(end-start+1)/project.count+'%';
  $('selection').textContent=frameLabel(start,end);
  highlightMarks();
  if(share)shareSelection();
}
function shareSelection(){
  if(!range || saving || drag || project.session?.running)return;
  const {trial,ready}=currentSelection();
  if(trial && !containsRange(trial,range)){
    $('trial').value=defaultView();
    $('trial').onchange();
    return;
  }
  if(!ready)return;
  const body={...range,smooth,revision:project.revision};
  if(trialOwner)body.baseTrial=trial?.url || '';
  sync=sync.then(()=>api('selection',body)).catch(err=>message('Could not share this range with chat. '+err.message));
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
    if(e.target.dataset.mark!==undefined){chooseMark(Number(e.target.dataset.mark));return}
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
