'use strict';
const $ = id => document.getElementById(id);
const promptBox = $('prompt');
const fieldset = document.querySelector('fieldset');
const references = [];
const isVideo = file => /\.(mov|mp4|webm|m4v)$/i.test(file.name);
const statusText = text => { $('status').textContent = text };
let clip, recognition, prepared;
let speechFinished;

async function request(url, body) {
  const response = await fetch(url, body ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
  } : {});
  if (response.status === 404 && prepared && url === prepared.player+'state') {
    prepared = null;
    throw Error('The saved project is unavailable. Start again to upload the clip.');
  }
  if (!response.headers.get('Content-Type')?.includes('application/json'))
    throw Error('Reconnect to the latest Animation Fix Studio server.');
  const data = await response.json();
  if (!response.ok) throw Error(data.error);
  return data;
}

const recent = $('recent');
const recentList = $('recentList');
function recentMessage(text) {
  const message = document.createElement('p');
  message.textContent = text;
  recentList.replaceChildren(message);
}
recent.ontoggle = async () => {
  if (!recent.open) return;
  recentMessage('Loading repairs…');
  try {
    const projects = await request('recent');
    if (!projects.length) return recentMessage('Your saved repairs will appear here.');
    const buttons = projects.map(item => {
      const button = document.createElement('button');
      const name = document.createElement('span');
      const info = document.createElement('small');
      name.textContent = button.title = item.name;
      const date = new Date(item.updated).toLocaleString(undefined,{dateStyle:'medium',timeStyle:'short'});
      info.textContent = date + ' · ' + item.applied + (item.applied === 1 ? ' edit' : ' edits');
      button.append(name, info);
      button.onclick = async () => {
        try {
          const {player} = await request('reopen',{revision:item.revision});
          const job = await request(player+'progress');
          location.assign(player + (job.running ? 'new#processing' : ''));
        } catch (error) {
          recentMessage(error.message);
        }
      };
      return button;
    });
    recentList.replaceChildren(...buttons);
  } catch (error) {
    recentMessage(error.message);
  }
};
document.addEventListener('click', event => {
  if (!recent.contains(event.target)) recent.open = false;
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && recent.open) {
    recent.open = false;
    recent.querySelector('summary').focus();
  }
});

const scrubber = window.createScrubber?.($('preview'));
function selectClip(file) {
  const player = $('player');
  scrubber?.reset();
  player.pause();
  if (player.src) URL.revokeObjectURL(player.src);
  player.removeAttribute('src');
  clip = file;
  $('choose').hidden = !!clip;
  $('preview').hidden = !clip;
  $('clipName').textContent = clip?.name || '';
  $('clipName').title = clip?.name || '';
  if (clip) player.src = URL.createObjectURL(clip);
  player.load();
  if (clip) scrubber?.inspect(clip);
}
$('player').onerror = () => {
  if (clip && !fieldset.disabled) statusText('This browser cannot preview the video. You can still continue.');
};
$('replace').onclick = () => $('videoFile').click();
$('removeClip').onclick = () => {
  selectClip(null);
  statusText('');
  $('choose').focus();
};

function addReference(file) {
  const row = document.createElement('div');
  row.className = 'file';
  const preview = document.createElement(isVideo(file) ? 'video' : 'img');
  preview.setAttribute('aria-hidden', 'true');
  preview.src = URL.createObjectURL(file);
  const label = document.createElement('span');
  label.textContent = label.title = file.name;
  const remove = document.createElement('button');
  remove.type = 'button';
  remove.innerHTML = $('removeClip').innerHTML;
  remove.title = 'Remove ' + file.name;
  remove.setAttribute('aria-label', 'Remove ' + file.name);
  remove.onclick = () => {
    references.splice(references.indexOf(file), 1);
    URL.revokeObjectURL(preview.src);
    row.remove();
    $('add').hidden = false;
    $('add').focus();
    statusText('');
  };
  references.push(file);
  row.append(preview, label, remove);
  $('list').append(row);
  $('add').hidden = references.length === 4;
}

function picker(section, button, input, add) {
  $(button).onclick = () => $(input).click();
  const accept = files => {
    if (!files.length || fieldset.disabled) return;
    statusText('');
    if (section === 'clip') {
      if (files.length !== 1 || !isVideo(files[0])) return statusText('Choose one MP4, MOV or WebM video.');
    } else {
      if (references.length + files.length > 4) return statusText('Choose up to four references.');
      if (files.some(f => !isVideo(f) && !/\.(png|jpe?g|webp)$/i.test(f.name)))
        return statusText('Choose PNG, JPEG, WebP or a video for reference.');
    }
    files.forEach(add);
  };
  $(input).onchange = event => {
    accept([...event.target.files]);
    event.target.value = '';
  };
  $(section).ondragover = event => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    $(section).classList.add('over');
  };
  $(section).ondragleave = () => $(section).classList.remove('over');
  $(section).ondrop = event => {
    if (!event.dataTransfer.files.length) return;
    event.preventDefault();
    $(section).classList.remove('over');
    accept([...event.dataTransfer.files]);
  };
}
picker('clip', 'choose', 'videoFile', selectClip);
picker('refs', 'add', 'refFiles', addReference);

promptBox.oninput = () => { $('count').textContent = promptBox.value.length + ' / 400' };
const mic = $('mic');
function finishSpeech(message) {
  recognition = null;
  promptBox.readOnly = false;
  mic.setAttribute('aria-pressed','false');
  mic.querySelector('span').textContent = 'Dictate';
  mic.setAttribute('aria-label','Dictate');
  $('speech').textContent = message;
  promptBox.focus();
}
mic.onclick = () => {
  if (recognition) {
    recognition.stop();
    return;
  }
  const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
  const fallback = /Mac/.test(navigator.platform)
    ? 'Use macOS Dictation in the text box or type your note.'
    : 'Use keyboard dictation in the text box or type your note.';
  if (!Speech) return finishSpeech('Voice recognition is unavailable here. ' + fallback);
  const before = promptBox.value.trimEnd();
  if (before.length >= 399) return finishSpeech('Make space in your note first.');
  try {
    const session = recognition = new Speech();
    session.lang = navigator.language || 'en-US';
    session.interimResults = true;
    session.continuous = true;
    let message = '';
    session.onresult = event => {
      const text = Array.from(event.results, result => result[0].transcript.trim()).join(' ');
      const combined = [before,text].filter(Boolean).join(' ');
      promptBox.value = combined.slice(0,400);
      promptBox.oninput();
      if (combined.length >= 400) {
        message = 'Reached the 400 character limit.';
        session.stop();
      }
    };
    session.onerror = event => {
      message = event.error === 'not-allowed' ? 'Allow microphone access to dictate, or type your note.' : fallback;
    };
    speechFinished = new Promise(resolve => {
      session.onend = () => {
        if (!message && promptBox.value.trim() === before.trim())
          message = 'No speech detected. Try dictating again or type your note.';
        finishSpeech(message);
        resolve(!message);
      };
    });
    session.start();
    promptBox.readOnly = true;
    mic.setAttribute('aria-pressed','true');
    mic.querySelector('span').textContent = 'Stop';
    mic.setAttribute('aria-label','Stop dictation');
    $('speech').textContent = 'Listening…';
  } catch {
    finishSpeech(fallback);
  }
};
window.addEventListener('pagehide', () => recognition?.abort());

const processing = $('processing');
const steps = [...$('steps').children];
const countLabel = (n, unit) => n+' '+unit+(n === 1 ? '' : 's');
const activity = $('activity');
const clock = new Intl.DateTimeFormat(undefined,{hourCycle:'h23',hour:'2-digit',minute:'2-digit',second:'2-digit'});
let timer, timerOrigin, lastMessage;
let followLatest = true;

// Keep the newest step in view unless the reader scrolls back through earlier passes.
activity.onscroll = () => {
  followLatest = activity.scrollHeight - activity.clientHeight - activity.scrollTop < 8;
};
window.addEventListener('resize', () => {
  if (followLatest) activity.scrollTop = activity.scrollHeight;
});

function resetActivity() {
  clearInterval(timer);
  timer = timerOrigin = null;
  lastMessage = '';
  followLatest = true;
  $('elapsed').textContent = '';
  activity.replaceChildren();
}

function startTimer(time) {
  timerOrigin = time.getTime();
  const tick = () => {
    const seconds = Math.max(0, Math.floor((Date.now() - time) / 1000));
    $('elapsed').textContent = Math.floor(seconds / 60)+':'+String(seconds % 60).padStart(2,'0');
  };
  tick();
  timer = setInterval(tick,1000);
}

function logStep(text, time = new Date()) {
  if (!text || lastMessage === text) return;
  lastMessage = text;
  if (!timer) startTimer(time);
  const row = document.createElement('div');
  const stamp = document.createElement('time');
  stamp.dateTime = time.toISOString();
  stamp.textContent = clock.format(time);
  const message = document.createElement('span');
  message.textContent = text;
  row.append(stamp,message);
  activity.append(row);
  if (followLatest) activity.scrollTop = activity.scrollHeight;
}

function progress(step, detail = '') {
  processing.hidden = false;
  $('stop').hidden = step !== 2;
  steps.forEach((item, i) => {
    item.classList.toggle('done', i < step);
    if (i === step) item.setAttribute('aria-current','step');
    else item.removeAttribute('aria-current');
  });
  if ($('detail').textContent !== detail) $('detail').textContent = detail;
}

function fileSummary(state) {
  $('sent').textContent = countLabel(1 + (state.request?.references?.length || 0), 'file');
  $('frames').textContent = countLabel(state.count, 'frame');
}

function upload(body, files) {
  const total = countLabel(files.length, 'file');
  $('sent').textContent = '0%';
  $('steps').style.setProperty('--sent','0%');
  $('frames').textContent = $('sections').textContent = '';
  progress(0, files.map(file => file.name).join(' · '));
  logStep('Uploading '+total+' to the local project…');
  return new Promise((resolve, reject) => {
    // Upload events measure the request body. The server then scans the clip
    // and builds reference previews before it returns the project.
    const xhr = new XMLHttpRequest();
    xhr.open('POST','create');
    xhr.responseType = 'json';
    xhr.upload.onprogress = event => {
      const percent = Math.floor(100 * event.loaded / body.size)+'%';
      $('sent').textContent = percent;
      $('steps').style.setProperty('--sent',percent);
    };
    xhr.upload.onload = () => {
      $('sent').textContent = total;
      progress(1, total+' uploaded locally');
      logStep('Checking frame timing'+(files.length > 1 ? ' and preparing references' : '')+'…');
    };
    xhr.onload = () => {
      if (xhr.status === 201 && xhr.response?.player) resolve(xhr.response);
      else reject(Error(xhr.response?.error || 'Could not prepare the files. Try again.'));
    };
    xhr.onerror = xhr.onabort = () => reject(Error('Upload interrupted. Check the local server and try again.'));
    xhr.send(body);
  });
}

$('request').onsubmit = async event => {
  event.preventDefault();
  if (fieldset.disabled || $('continue').disabled) return;
  if (recognition) {
    $('continue').disabled = true;
    $('speech').textContent = 'Finishing dictation…';
    try {
      recognition.stop();
      if (!await speechFinished) return;
    } finally {
      $('continue').disabled = false;
    }
  }
  if (!clip) {
    $('choose').focus();
    return statusText('Choose the video you want to fix.');
  }
  const files = [clip, ...references];
  if (files.reduce((sum,f) => sum + f.size, 0) > 1024 ** 3) return statusText('Choose up to 1 GB of media.');
  $('player').pause();
  fieldset.disabled = true;
  statusText('');
  resetActivity();
  try {
    const focus = promptBox.value.trim();
    const ranges = scrubber?.selectedRanges();
    if (!prepared || prepared.focus !== focus || prepared.ranges !== ranges || files.length !== prepared.files.length ||
        files.some((file,i) => file !== prepared.files[i])) {
      const header = new TextEncoder().encode(JSON.stringify({
        focus, ranges, files: files.map(({name,size,lastModified}) => ({name,size,lastModified}))
      }));
      const size = new DataView(new ArrayBuffer(4));
      size.setUint32(0,header.length);
      const body = new Blob([size,header,...files], {type:'application/octet-stream'});
      const data = await upload(body, files);
      prepared = {player:data.player, files, focus, ranges};
    }
    const state = await request(prepared.player+'state');
    if (ranges?.length && !state.request?.ranges?.length)
      throw Error('This server cannot use the marked ranges. Open the latest Studio link to continue.');
    fileSummary(state);
    if (state.session.running) return follow(prepared.player, state.session, state.home);
    progress(1, $('sent').textContent+' uploaded · '+$('frames').textContent+' ready');
    logStep($('frames').textContent+' ready for review.');
    const job = await request(prepared.player+'repair', {revision:state.revision});
    follow(prepared.player, job, state.home);
  } catch (error) {
    processing.hidden = true;
    resetActivity();
    statusText(error.message);
  } finally {
    fieldset.disabled = !processing.hidden;
  }
};

function follow(player, job, home) {
  fieldset.disabled = true;
  let lastId = 0;
  function logUpdates(current) {
    for (const entry of current.activity || []) {
      if (entry.id <= lastId) continue;
      logStep(entry.text, new Date(entry.time));
      lastId = entry.id;
    }
    if (!current.activity?.length) logStep(current.message);
  }
  $('stop').disabled = false;
  $('stop').onclick = async () => {
    $('stop').disabled = true;
    statusText('');
    try {
      const stopped = await request(player+'stop',{job:job.job});
      if (stopped.running && stopped.job === job.job) logUpdates(stopped);
    } catch (error) {
      $('stop').disabled = false;
      statusText(error.message);
    }
  };
  function show(current) {
    if (job.job !== current.job) {
      resetActivity();
      lastId = 0;
      $('stop').disabled = false;
    }
    if (!lastId) {
      // Keep upload time across a refresh. A different job starts its own clock.
      const saved = history.state;
      const origin = saved?.job === current.job ? saved?.timerOrigin : null;
      if (!timer) startTimer(new Date(origin ?? current.created ?? Date.now()));
      history.replaceState({job:current.job,timerOrigin},'',player+'new#processing');
    }
    logUpdates(current);
    if (!current.running) {
      clearInterval(timer);
      if (current.message === 'Stopped' || current.message?.startsWith('Review stopped.')) {
        history.replaceState(null,'',home);
        fieldset.disabled = false;
        processing.hidden = true;
        if (!clip) selectClip(null);
        const reason = current.message === 'Stopped' ? 'Repair stopped.' : current.message;
        statusText(reason+' The saved project is in Recent repairs.');
        return;
      }
      $('sections').textContent = current.kept ? 'Complete' : 'No new edits';
      progress(3, current.message);
      logStep('Opening the comparison…');
      location.replace(player);
      return;
    }
    job = current;
    if (current.mode === 'auto') {
      progress(1, $('sent').textContent+' uploaded · '+$('frames').textContent+' ready');
      $('stop').hidden = false;
      setTimeout(poll,1000);
      return;
    }
    const multiple = current.ranges?.length > 1;
    $('sections').textContent = multiple ? 'Range '+(current.rangeIndex+1)+' of '+current.ranges.length
      : current.mode !== 'local' && current.sections > 1 ? 'Section '+current.section+' of '+current.sections : '';
    const range = current.start === current.end ? 'Frame '+current.start : 'Frames '+current.start+'–'+current.end;
    const detail = current.passes
      ? current.passes+(current.passes === 1 ? ' pass' : ' passes')+' completed · '+countLabel(current.kept,'edit')+' kept'
      : ({local:'Local timing', astra:'Checking individual drawings', sequence:'Checking motion', gaze:'Tracking gaze'})[current.mode];
    progress(2, range+' · '+detail);
    setTimeout(poll,1000);
  }
  async function poll() {
    try {
      const current = await request(player+'progress');
      if ($('status').textContent === 'Reconnecting to the repair…') statusText('');
      show(current);
    } catch {
      statusText('Reconnecting to the repair…');
      setTimeout(poll,2500);
    }
  }
  show(job);
}

if (location.hash === '#processing' && location.pathname.endsWith('/new')) {
  fieldset.disabled = true;
  $('choose').hidden = true;
  progress(2, 'Reconnecting to the repair…');
  $('stop').hidden = true;
  const player = new URL('./',location.href).pathname;
  request(player+'state').then(state => {
    fileSummary(state);
    $('preview').hidden = false;
    $('player').src = player+'source';
    $('clipName').textContent = state.name;
    follow(player,state.session,state.home);
  }).catch(error => {
    processing.hidden = true;
    selectClip(null);
    fieldset.disabled = false;
    statusText(error.message);
  });
}
