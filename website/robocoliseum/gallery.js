'use strict';
const $ = id => document.getElementById(id);
const video = $('video');
const sampleRate = 2;
const state = { group: '', camera: 'main', items: [], groups: {}, active: null, attempt: null };
const latest = ep => ep.attempts[ep.attempts.length - 1];
const outcome = a => a.success ? 'Success' : 'Failure';
const score = n => (n * 100).toFixed(1);
const norm = s => s.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim();
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function filters() {
  for (const [key, title] of Object.entries({'': 'All episodes', ...state.groups})) {
    const b = el('button', title);
    b.dataset.group = key;
    b.append(el('span', state.items.filter(x => !key || x.group === key).length));
    b.onclick = () => {
      state.group = key;
      refresh();
    };
    $('filters').append(b);
  }
  for (const robot of [...new Set(state.items.map(x => x.robot))].sort()) {
    $('platform').add(new Option(robot,robot));
  }
  $('query').oninput = $('platform').onchange = $('outcome').onchange = refresh;
}
function refresh() {
  for (const b of $('filters').children) b.setAttribute('aria-pressed', b.dataset.group === state.group);
  const words = norm($('query').value).split(' ');
  const items = state.items.filter(x => {
    const text = norm([x.title,x.id,x.robot,state.groups[x.group],latest(x).prompt].join(' '));
    return (!state.group || state.group === x.group) &&
      (!$('platform').value || $('platform').value === x.robot) &&
      (!$('outcome').value || $('outcome').value === String(latest(x).success)) &&
      words.every(w => text.includes(w));
  });
  $('list').replaceChildren();
  $('count').textContent = items.length + ' of ' + state.items.length;
  for (const x of items) {
    const b = el('button',null,'entry');
    b.dataset.id = x.id;
    const img = el('img');
    img.alt = '';
    img.loading = 'lazy';
    img.src = 'media/' + x.id + '.jpg';
    const label = el('span');
    const meta = el('small', x.robot + ' · Ep. ' + x.number);
    meta.append(el('em', outcome(latest(x)), latest(x).success ? 'yes' : 'no'));
    label.append(el('b',x.title),meta);
    b.append(img,label);
    b.onclick = () => {
      select(x);
      if (matchMedia('(max-width:800px)').matches) $('watch').scrollIntoView({block:'start'});
    };
    $('list').append(b);
  }
  $('list').scrollTop = 0;
  if (!items.length) {
    const p = el('p','No matching episodes. ');
    const reset = el('button','Clear filters');
    reset.onclick = () => {
      $('platform').value = $('outcome').value = $('query').value = state.group = '';
      refresh();
    };
    p.append(reset); $('list').append(p);
  } else if (!items.includes(state.active)) select(items[0]);
  highlight();
}
function highlight() {
  for (const b of $('list').querySelectorAll('button.entry')) {
    if (b.dataset.id === state.active.id) b.setAttribute('aria-current','true');
    else b.removeAttribute('aria-current');
  }
}
function select(x, index = x.attempts.length - 1) {
  state.active = x;
  const a = x.attempts[index];
  state.attempt = a;
  history.replaceState(null,'','#' + x.id + (a === latest(x) ? '' : '~' + (index+1)));
  $('robot').textContent = x.robot;
  $('episode').textContent = 'Episode ' + x.number + ' · ' + state.groups[x.group];
  $('title').textContent = x.title;
  $('prompt').textContent = a.prompt;
  $('badge').className = a.success ? 'yes' : 'no';
  $('badge').textContent = outcome(a);
  $('stage').textContent = score(a.stage);
  $('weighted').textContent = score(a.weighted);
  $('attempt').replaceChildren();
  x.attempts.forEach((t,i) => {
    const name = (i + 1) + ' · ' + outcome(t) + (t === latest(x) ? ' (latest)' : '');
    $('attempt').add(new Option(name,i));
  });
  $('attempt').value = index;
  $('attempt').disabled = x.attempts.length === 1;
  $('revision').hidden = !x.revised;
  $('setup').textContent = [
    a.dual ? 'Dual-arm control' : 'Right arm only',
    a.hz ? '1 Hz main-view history' : 'Decision views only',
    'Finish hold of ' + a.hold + (a.hold === 1 ? ' step' : ' steps')
  ].join(' · ');
  $('observer').hidden = !a.observer;
  if (a.observer) $('observer').textContent = 'Observer · ' + a.observer.fps + ' fps';
  changeView(a.observer ? 'observer' : state.camera === 'observer' ? 'main' : state.camera, true);
  highlight();
}
function changeView(mode, reset = false) {
  const a = state.attempt;
  const native = mode === 'observer';
  if (native && !a.observer) return;
  const reload = reset || native !== (state.camera === 'observer');
  state.camera = $('screen').dataset.mode = mode;
  for (const b of $('views').children) b.setAttribute('aria-pressed', b.dataset.mode === mode);
  if (!reload) return draw();
  const clip = native ? a.observer : a;
  state.rate = native ? clip.fps : sampleRate;
  state.frames = clip.frames;
  $('sampling').textContent = native ? 'Continuous simulator recording · ' + clip.fps + ' fps. Switching to sampled camera views restarts playback.' : a.frames + ' saved frames · ' + a.observations.length + ' three-camera observations.' +
    (a.terminal ? '' : ' The last saved view precedes the final score.');
  $('error').hidden = true;
  $('screen').style.setProperty('--h',clip.height);
  $('download').href = 'media/' + clip.video;
  $('seek').max = clip.frames - 1;
  video.pause();
  video.src = $('download').href;
  video.setAttribute('aria-label', state.active.robot + ' · ' + state.active.title + ' · Attempt ' + (state.active.attempts.indexOf(a) + 1));
  video.preload = 'auto';
  video.load();
  video.playbackRate = Number($('speed').value);
  draw(0);
}
function current() {
  return Math.min(state.frames-1,Math.floor(video.currentTime * state.rate + .0001));
}
function draw(i = current()) {
  const a = state.attempt;
  const native = state.camera === 'observer';
  const headOnly = !native && !a.observations.includes(i);
  $('frame').textContent = (i+1) + ' / ' + state.frames;
  $('seek').value = i;
  $('seek').setAttribute('aria-valuetext', 'Frame ' + (i+1) + ' of ' + state.frames);
  $('sample').textContent = native ? 'Observer · ' + state.rate + ' fps' : headOnly ? '1 Hz main sample' : 'Three-camera observation';
  $('held').hidden = !headOnly || state.camera === 'main';
  $('back').disabled = i === 0;
  $('forward').disabled = i === state.frames - 1;
}
function seek(i) {
  video.pause();
  i = Math.max(0,Math.min(state.frames-1,i));
  video.currentTime = (i + .02) / state.rate;
  draw(i);
}
function playStatus() {
  const stopped = video.paused;
  $('overlay').hidden = !stopped;
  $('play').setAttribute('aria-label',stopped ? 'Play' : 'Pause');
  $('play').querySelector('path').setAttribute('d',stopped ? 'M6 3v18l15-9z' : 'M5 4h5v16H5zm9 0h5v16h-5z');
}
function toggle() {
  if (!video.paused) { video.pause(); return; }
  if (video.ended) video.currentTime = 0;
  video.play().catch(err => { if (err.name !== 'AbortError') showError(); });
}
function showError() {
  $('error').hidden = false;
  $('error').textContent = 'Could not play this recording. Try the MP4 link below.';
}
function controls() {
  $('attempt').onchange = () => select(state.active,Number($('attempt').value));
  $('views').onclick = ev => {
    const mode = ev.target.closest('[data-mode]')?.dataset.mode;
    if (!mode) return;
    changeView(mode);
  };
  $('screen').onclick = $('play').onclick = toggle;
  $('speed').onchange = () => { video.playbackRate = Number($('speed').value); };
  $('seek').oninput = () => seek(Number($('seek').value));
  $('back').onclick = () => seek(current()-1);
  $('forward').onclick = () => seek(current()+1);
  video.onplay = video.onpause = video.onended = playStatus;
  video.onerror = showError;
  video.ontimeupdate = video.onseeked = () => draw();
  $('expand').onclick = async () => {
    const p = $('player');
    if (document.fullscreenElement) return document.exitFullscreen();
    if (!p.classList.contains('large') && p.requestFullscreen) {
      try { await p.requestFullscreen(); return; } catch {}
    }
    p.classList.toggle('large');
  };
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') $('player').classList.remove('large');
    if (/INPUT|SELECT|BUTTON|A/.test(e.target.tagName) || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowRight') seek(current()+1);
    else if (e.key === 'ArrowLeft') seek(current()-1);
    else if (e.code === 'Space') toggle();
    else return;
    e.preventDefault();
  });
}
async function init() {
  const response = await fetch('episodes.json?v=2');
  if (!response.ok) throw Error(response.status);
  const catalog = await response.json();
  state.items = catalog.episodes;
  state.groups = catalog.groups;
  const [id, n] = location.hash.slice(1).split('~');
  const ep = state.items.find(x=>x.id===id) || state.items[0];
  state.active = ep;
  controls();
  filters();
  $('gallery').hidden = false;
  $('loading').hidden = true;
  refresh();
  select(ep,Number(n)>0 && ep.attempts[Number(n)-1] ? Number(n)-1 : undefined);
  const currentRow = $('list').querySelector('[aria-current]');
  if (currentRow) $('list').scrollTop = currentRow.offsetTop - $('list').firstElementChild.offsetTop;
}
init().catch(error => {
  $('loading').hidden = false;
  $('loading').textContent = 'Replays could not load. Please refresh this page.';
  console.error(error);
});
