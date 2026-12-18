'use strict';

// The preview and the review player use the same one-based source frame numbers.
function createScrubber(preview) {
  const get = id => preview.querySelector('#'+id);
  const video = get('player');
  const controls = get('scrubber');
  const slider = get('frameSeek');
  const info = get('frameInfo');
  const bands = get('markedBands');
  const list = get('rangeList');
  const draft = document.createElement('i');
  draft.className = 'draft';
  const play = get('playClip');
  const sound = get('sound');
  const pad = (value, width = 2) => String(value).padStart(width,'0');
  let timing, pending, callback, current = 1, ranges = [], anchor = null;

  function reset() {
    pending?.abort();
    pending = null;
    if (callback != null) video.cancelVideoFrameCallback(callback);
    callback = null;
    timing = null;
    ranges = [];
    anchor = null;
    drawRanges();
    current = 1;
    controls.hidden = true;
    video.controls = true;
    info.textContent = get('frameTime').textContent = '';
  }

  function render(frame) {
    current = Math.max(1, Math.min(timing.count,frame));
    slider.value = current;
    if (anchor !== null) drawDraft();
    slider.setAttribute('aria-valuetext','Frame '+current+' of '+timing.count);
    get('frameNow').textContent = 'F '+pad(current,4);
    const ms = Math.floor((current-1)*1000/timing.fps);
    get('frameTime').textContent = pad(Math.floor(ms/60000))+':'+pad(Math.floor(ms/1000)%60)+'.'+pad(ms%1000,3);
    get('prevFrame').disabled = current === 1;
    get('nextFrame').disabled = current === timing.count;
    controls.style.setProperty('--position',100*(current-1)/(timing.count-1)+'%');
  }
  function showTime(time) {
    const n = Math.floor((time-timing.first)*timing.fps + .001)+1;
    if (n !== current) render(n);
  }
  function seek(frame) {
    video.pause();
    render(frame);
    // Seek inside the exposure so fractional rates and rounded timestamps do
    // not land one frame early at an exact boundary.
    video.currentTime = timing.first+(current-1+.35)/timing.fps;
  }
  function tick(now, metadata) {
    if (!timing) return;
    if (!video.paused && !video.seeking) showTime(metadata.mediaTime);
    callback = video.requestVideoFrameCallback(tick);
  }
  function playback() {
    if (!timing) return;
    play.setAttribute('aria-label',video.paused ? 'Play' : 'Pause');
    if (video.ended) render(timing.count);
    else if (video.paused && !video.seeking) showTime(video.currentTime);
  }
  video.addEventListener('play',playback);
  video.addEventListener('pause',playback);
  video.addEventListener('ended',playback);
  video.addEventListener('timeupdate',() => {
    if (timing && !video.requestVideoFrameCallback && !video.paused) showTime(video.currentTime);
  });

  const label = ([a,b]) => 'F '+a+(a === b ? '' : '–'+b);
  const selection = () => [Math.min(anchor,current),Math.max(anchor,current)];
  function position(band,[a,b]) {
    band.style.left = 100*(a-1)/(timing.count-1)+'%';
    band.style.width = 100*(b-a)/(timing.count-1)+'%';
  }
  function drawDraft() {
    position(draft,selection());
    get('draftRange').textContent = label(selection());
  }
  function drawRanges() {
    const marking = anchor !== null;
    get('ranges').hidden = !marking && !ranges.length;
    get('markIn').hidden = marking;
    get('markOut').hidden = get('cancelRange').hidden = get('draftRange').hidden = !marking;
    get('clearRanges').hidden = ranges.length < 2;
    bands.replaceChildren();
    list.replaceChildren();
    for (const span of ranges) {
      const band = document.createElement('i');
      position(band,span);
      bands.append(band);
      const chip = document.createElement('span');
      const jump = document.createElement('button');
      const remove = document.createElement('button');
      jump.type = remove.type = 'button';
      jump.textContent = label(span);
      jump.title = 'Go to frame '+span[0];
      jump.onclick = () => seek(span[0]);
      remove.innerHTML = get('removeClip').innerHTML;
      remove.title = 'Remove '+label(span);
      remove.setAttribute('aria-label',remove.title);
      remove.onclick = () => {
        ranges = ranges.filter(other => other !== span);
        drawRanges();
        slider.focus();
      };
      chip.append(jump,remove);
      list.append(chip);
    }
    if (marking) {
      bands.append(draft);
      drawDraft();
    }
  }
  function startRange() {
    video.pause();
    anchor = current;
    drawRanges();
    slider.focus({preventScroll:true});
  }
  function finishRange(save) {
    if (anchor === null) return;
    video.pause();
    if (save) {
      const span = selection();
      if (!ranges.some(([a,b]) => a === span[0] && b === span[1]))
        ranges = [...ranges,span].sort((a,b) => a[0]-b[0]);
    }
    anchor = null;
    drawRanges();
    slider.focus({preventScroll:true});
  }
  get('markIn').onclick = startRange;
  get('markOut').onclick = () => finishRange(true);
  get('cancelRange').onclick = () => finishRange(false);
  get('clearRanges').onclick = () => {
    ranges = [];
    anchor = null;
    drawRanges();
    slider.focus();
  };
  slider.oninput = () => seek(slider.valueAsNumber);
  slider.onpointerdown = () => video.pause();
  get('prevFrame').onclick = () => seek(current-1);
  get('nextFrame').onclick = () => seek(current+1);
  play.onclick = () => {
    if (!video.paused) return video.pause();
    if (current === timing.count) seek(1);
    video.play().catch(() => playback());
  };
  video.onclick = () => { if (timing) play.click() };
  sound.onclick = () => {
    video.muted = !video.muted;
    sound.setAttribute('aria-label',video.muted ? 'Unmute' : 'Mute');
  };
  get('expand').hidden = !document.fullscreenEnabled;
  get('expand').onclick = () => document.fullscreenElement ? document.exitFullscreen() : preview.requestFullscreen();
  document.addEventListener('keydown',event => {
    if (!timing || slider.matches(':disabled') || event.defaultPrevented ||
        event.ctrlKey || event.metaKey || event.altKey || event.shiftKey ||
        event.target.matches('textarea,select,input:not([type=range]),[contenteditable],summary') ||
        event.target.closest('details')) return;
    if (event.key === 'ArrowLeft') seek(current-1);
    else if (event.key === 'ArrowRight') seek(current+1);
    else if (event.key.toLowerCase() === 'i') startRange();
    else if (event.key.toLowerCase() === 'o') finishRange(true);
    else if (event.key === 'Escape' && anchor !== null) finishRange(false);
    else if (event.code === 'Space' && (!event.target.closest('button') || controls.contains(event.target))) play.click();
    else return;
    event.preventDefault();
  });

  async function inspect(file) {
    if (file.size > 1024**3) {
      info.textContent = 'Choose a video up to 1 GB.';
      return;
    }
    const controller = pending = new AbortController();
    info.textContent = 'Reading frames…';
    try {
      const response = await fetch('timing',{method:'POST',body:file,signal:controller.signal,
        headers:{'Content-Type':'application/octet-stream'}});
      const data = await response.json();
      if (controller.signal.aborted) return;
      if (!response.ok) {
        info.textContent = data.error || 'Frame timing unavailable';
        return;
      }
      timing = data;
      timing.first = Math.max(0,timing.first);
      slider.max = timing.count;
      info.textContent = Number(timing.fps.toFixed(3))+' fps';
      get('frameTotal').textContent = pad(timing.count,4);
      video.controls = false;
      controls.hidden = false;
      drawRanges();
      render(1);
      showTime(video.currentTime);
      playback();
      if (video.requestVideoFrameCallback) callback = video.requestVideoFrameCallback(tick);
    } catch {
      if (!controller.signal.aborted) info.textContent = 'Frame timing unavailable';
    }
  }
  video.addEventListener('error',reset);
  return {reset,inspect,selectedRanges() {
    // Include the highlighted frames if Start repair is clicked mid-selection.
    finishRange(true);
    return ranges;
  }};
}
