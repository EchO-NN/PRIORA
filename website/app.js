'use strict';
const $ = (id) => document.getElementById(id);
const make = (tag, className, text) => {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
};
const dimensions = ['Generalization', 'Precision', 'Long-Horizon', 'Memory', 'Open'];
const modes = { wall: 'WALL', edit: 'GPT edit', eef: 'GPT takeover', unknown: 'Unrecorded' };
const state = {
  dimension: '',
  page: 0,
  statsSort: 'avg',
  statsDesc: true,
  heatSort: 'task',
  heatDesc: false,
  level: 'family',
  viewerRows: [],
  selected: null,
  request: 0,
  trace: null,
};
let data, methods, groups, families;
const pct = (v) => (Number.isFinite(v) ? v.toFixed(2) : '—');
function button(label, handler, cls, pressed) {
  const b = make('button', cls, label);
  b.type = 'button';
  b.onclick = handler;
  if (pressed !== undefined) b.setAttribute('aria-pressed', String(pressed));
  return b;
}
function safeLink(label, url) {
  const a = make('a', '', label);
  a.href = url;
  return a;
}
function outcomeBadge(ep) {
  if (typeof ep.success !== 'boolean') return make('span', 'status', 'Outcome unavailable');
  return make(
    'span',
    ep.success ? 'status s-ok' : 'status s-fail',
    ep.success ? 'Success' : 'Failure',
  );
}
function taskRate(group) {
  return Number.isFinite(group.rate)
    ? 'Success rate: ' + Number(group.rate.toFixed(2)) + '%'
    : 'Success rate unavailable';
}
function methodLabel(method) {
  const label = document.createDocumentFragment();
  label.append(method.name);
  if (method.adaptations?.length) {
    const mark = make('sup', 'method-star', '*');
    mark.title = method.adaptations
      .map((a) => (a === 'skills' ? 'Task-specific skills' : 'Recursive self-improvement (RSI)'))
      .join(' and ');
    mark.setAttribute('aria-label', mark.title);
    label.append(mark);
  }
  return label;
}
function order(list, key, desc, get) {
  return [...list].sort((a, b) => {
    const x = get(a, key),
      y = get(b, key);
    if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1;
    return (typeof x === 'string' ? x.localeCompare(y) : x - y) * (desc ? -1 : 1);
  });
}
const gallerySize = 12;
const normalize = (s) => s.trim().toLowerCase().replace(/[-_\s]+/g, ' ');
const labelFor = (v) => v ? v[0].toUpperCase() + v.slice(1) : 'All';
const countLabel = (n, noun) => n + ' ' + noun + (n === 1 ? '' : 's');

function renderPager(n) {
  const el = $('gallery-pager');
  el.replaceChildren();
  const pages = Math.ceil(n / gallerySize);
  if (pages <= 1) return;
  function go(page) {
    state.page = page;
    renderGallery();
    $('gallery-grid').firstElementChild.focus({ preventScroll: true });
    $('gallery').scrollIntoView({ block: 'start' });
  }
  const prev = button('Previous', () => go(state.page - 1));
  prev.disabled = state.page === 0;
  el.append(prev);
  for (let i = 0; i < pages; i++) {
    const b = button(String(i + 1), () => go(i));
    b.setAttribute('aria-label', 'Page ' + (i + 1));
    if (i === state.page) b.setAttribute('aria-current', 'page');
    el.append(b);
  }
  const next = button('Next', () => go(state.page + 1));
  next.disabled = state.page === pages - 1;
  el.append(next);
}

function taskCard(g) {
  const b = button('', () => openGroup(g.id), 'task');
  const frame = make('span', 'poster');
  const img = make('img', 'photo');
  img.alt = '';
  img.loading = 'lazy';
  img.width = 640;
  img.height = 360;
  img.src = g.rows[0].poster;
  img.onerror = () => img.replaceWith(make('span', 'blankphoto', 'Preview unavailable'));
  frame.append(img, make('span', 'play-icon'), make('span', 'episode-count', countLabel(g.rows.length, 'episode')));
  const caption = make('span', 'task-body');
  const info = make('span', 'task-info');
  info.append(make('strong', 'task-name', g.name), make('span', 'dimension', g.dimension));
  const rate = make('span', 'task-rate');
  rate.append(make('b', '', Number(g.rate.toFixed(2)) + '%'), make('span', '', 'success'));
  caption.append(info, rate);
  b.append(frame, caption);
  return b;
}

function renderGallery() {
  const search = normalize($('search').value);
  const variant = $('variant').value;
  const list = variant ? groups.filter((g) => g.variant === variant) : families;
  const filtered = list.filter((g) =>
    (!state.dimension || g.dimension === state.dimension) &&
    (!search || [g.name, g.id].some((x) => normalize(x).includes(search)))
  );
  const grid = $('gallery-grid');
  const total = filtered.reduce((sum, g) => sum + g.rows.length, 0);
  $('gallery-count').textContent =
    countLabel(filtered.length, 'task') + ' · ' + countLabel(total, 'episode');
  const start = state.page * gallerySize;
  grid.replaceChildren(...filtered.slice(start, start + gallerySize).map(taskCard));
  if (!filtered.length) {
    const empty = make('div', 'empty');
    empty.append(make('p', '', 'No tasks match these filters.'), button('Clear filters', () => {
      $('search').value = $('variant').value = '';
      $('dimension-filters').firstElementChild.click();
      $('search').focus();
    }));
    grid.append(empty);
  }
  renderPager(filtered.length);
}

function initGallery() {
  function resetPage() {
    state.page = 0;
    renderGallery();
  }
  const c = $('dimension-filters');
  for (const d of ['', ...dimensions]) {
    const b = button(d || 'All tasks', () => {
      state.dimension = d;
      for (const child of c.children) child.setAttribute('aria-pressed', String(child === b));
      resetPage();
    }, '', !d);
    c.append(b);
  }
  $('search').oninput = resetPage;
  $('variant').onchange = resetPage;
}

function initPreviews() {
  const toggle = $('preview-toggle');
  const demos = [...document.querySelectorAll('.demo')];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let playing = !reduced.matches && !window.navigator?.connection?.saveData;
  const visible = new Set();
  const observer = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) visible.add(e.target);
      else visible.delete(e.target);
    }
    sync();
  }, { threshold: 0.25 });

  function sync() {
    for (const demo of demos) {
      const video = demo.querySelector('video');
      if (!visible.has(demo) || !playing || document.hidden || $('viewer').open) {
        video.pause();
        continue;
      }
      if (!video.src) {
        video.src = demo.dataset.video;
        video.muted = true;
        video.playbackRate = 2;
      }
      video.play().catch((err) => {
        if (err.name === 'NotAllowedError') setPlaying(false);
      });
    }
  }
  function setPlaying(value) {
    playing = value;
    toggle.querySelector('span').textContent = playing ? 'Pause previews · 2×' : 'Play previews · 2×';
    toggle.querySelector('use').setAttribute('href', playing ? '#pause' : '#play');
    sync();
  }
  for (const demo of demos) {
    const g = families.find((f) => f.id === demo.dataset.task);
    if (!g) continue;
    demo.dataset.video = g.rows[0].video;
    demo.disabled = false;
    demo.onclick = () => {
      openGroup(g.id);
      sync();
    };
    observer.observe(demo);
  }
  toggle.hidden = false;
  toggle.onclick = () => setPlaying(!playing);
  setPlaying(playing);
  reduced.addEventListener('change', () => { if (reduced.matches) setPlaying(false); });
  document.addEventListener('visibilitychange', sync);
  $('viewer').addEventListener('close', sync);
}

function initNavigation() {
  const links = [...document.querySelectorAll('.navlinks a')];
  const sections = links.map((a) => $(a.getAttribute('href').slice(1)));
  function update() {
    const current = sections.filter((section) => section.getBoundingClientRect().top <= 130).pop();
    links.forEach((link, i) => {
      if (sections[i] === (current || sections[0])) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', update, { passive: true });
  window.addEventListener('resize', update);
  update();
}

function header(thead, cols, active, desc, change) {
  const row = make('tr');
  for (const [key, label] of cols) {
    const th = make('th');
    th.scope = 'col';
    if (active === key) th.setAttribute('aria-sort', desc ? 'descending' : 'ascending');
    const b = button('', () => change(key));
    b.append(label, make('span', 'arrow', active === key ? (desc ? '▾' : '▴') : '↕'));
    th.append(b);
    row.append(th);
  }
  thead.append(row);
}
function renderStats() {
  methods = data.methods;
  const t = $('summary');
  t.replaceChildren(t.querySelector('caption'));
  const head = t.createTHead();
  const cols = [['name', 'Method'], ['avg', 'Five-dim. mean'], ...dimensions.map((d) => [d, d])],
    get = (m, k) => (k === 'name' ? m.name : k === 'avg' ? m.avg : m.dims[k]);
  header(head, cols, state.statsSort, state.statsDesc, (k) => {
    state.statsDesc = k === state.statsSort ? !state.statsDesc : k !== 'name';
    state.statsSort = k;
    renderStats();
  });
  const body = t.createTBody(),
    best = {};
  for (const [k] of cols.slice(1))
    best[k] = Math.max(...methods.map((m) => get(m, k)).filter(Number.isFinite));
  for (const m of order(methods, state.statsSort, state.statsDesc, get)) {
    const row = body.insertRow();
    if (m.id === 'priora') row.className = 'ours';
    const th = make('th');
    th.append(methodLabel(m));
    th.scope = 'row';
    row.append(th);
    for (const [k] of cols.slice(1)) {
      const v = get(m, k);
      row.append(make('td', v != null && Math.abs(v - best[k]) < 0.005 ? 'best' : '', pct(v)));
    }
  }
  $('stats-note').textContent =
    'PRIORA pools the final outcome for each evaluated layout, including designated reruns and adjudicated outcomes. Each dimension averages its task-family rates. The five-dimension mean weights dimensions equally.';
  renderMatrix();
}
const heatStops = [
  [244, 247, 252],
  [204, 222, 244],
  [145, 183, 230],
  [80, 126, 196],
  [36, 61, 135],
];
function tint(v) {
  const k = Math.min(4, Math.max(0, v / 25)),
    lo = Math.floor(k),
    hi = Math.min(4, lo + 1);
  return heatStops[lo].map((c, i) => Math.round(c + (heatStops[hi][i] - c) * (k - lo)));
}
function renderMatrix() {
  const table = $('matrix');
  table.replaceChildren(table.querySelector('caption'));
  const head = table.createTHead();
  const cols = [['task', 'Task'], ...methods.map((m) => [m.id, methodLabel(m)])];
  header(head, cols, state.heatSort, state.heatDesc, (k) => {
    state.heatDesc = k === state.heatSort ? !state.heatDesc : k !== 'task';
    state.heatSort = k;
    renderMatrix();
  });
  const level = state.level,
    which = $('heat-dimension').value;
  const list =
    level === 'family'
      ? data.families.map((f) => ({ key: f.id, id: f.id, name: f.name, dimension: f.dimension }))
      : groups.map((g) => ({ ...g, key: g.id }));
  const lookup = (r, k) =>
    k === 'task'
      ? r.name + (r.variant || '')
      : (methods.find((m) => m.id === k)?.[level]?.[r.key] ?? null);
  const body = table.createTBody();
  for (const r of order(
    list.filter((r) => !which || r.dimension === which),
    state.heatSort,
    state.heatDesc,
    lookup,
  )) {
    const row = body.insertRow(),
      th = make('th');
    th.scope = 'row';
    const link = button(r.name, () => openGroup(r.key), 'row-link');
    th.append(link);
    if (r.variant) th.append(make('span', 'variant', r.variant));
    row.append(th);
    for (const m of methods) {
      const v = lookup(r, m.id),
        td = make(
          'td',
          v == null ? 'missing' : '',
          v == null ? '—' : Number(v.toFixed(1)).toString(),
        );
      if (v != null) {
        const c = tint(v);
        td.style.backgroundColor = 'rgb(' + c.join(',') + ')';
        td.style.color = c[1] < 145 ? 'white' : '#172744';
      }
      td.title =
        m.name +
        ' · ' +
        r.name +
        (r.variant ? ' · ' + r.variant : '') +
        ' · ' +
        (v == null ? 'Not reported' : pct(v) + '%');
      row.append(td);
    }
  }
}
function renderSources() {
  const list = make('dl');
  function entry(label, desc, url) {
    const row = make('div'),
      dt = make('dt');
    const title = url ? safeLink('', url) : dt;
    title.append(label);
    if (url) dt.append(title);
    row.append(dt, make('dd', '', desc));
    list.append(row);
  }
  entry(
    'PRIORA',
    'Final outcomes on ' + data.date + '. Other methods use the 25 November 2026 comparison snapshot.',
    'https://github.com/EchO-NN/PRIORA',
  );
  for (const m of data.methods.filter((m) => m.id !== 'priora')) {
    entry(methodLabel(m), m.protocol, m.url);
    for (const source of m.sources.filter((s) => s.url !== m.url)) {
      const dd = list.lastElementChild.querySelector('dd');
      dd.append(' · ', safeLink(source.label, source.url));
    }
  }
  $('source-list').replaceChildren(list);
}
function openGroup(key) {
  const g = [...families, ...groups].find((item) => item.id === key);
  if (!g?.rows.length) return;
  state.viewerRows = g.rows;
  $('viewer-title').textContent = g.name;
  $('viewer-dim').textContent = g.dimension;
  $('viewer-rate').textContent = taskRate(g) + ' · ' + countLabel(g.rows.length, 'episode');
  const variants = $('viewer-variants');
  const task = g.task || g.id;
  const options = [families.find((f) => f.id === task), ...groups.filter((v) => v.task === task)];
  variants.hidden = options.length < 3;
  variants.replaceChildren(...options.map((item) =>
    button(labelFor(item.variant), () => openGroup(item.id), '', item.id === g.id)
  ));
  if (!$('viewer').open) $('viewer').showModal();
  chooseEpisode(g.rows[0]);
}

function episodeName(ep) {
  return labelFor(ep.variant) + ' ' + ep.number;
}

function renderEpisodeList() {
  const list = $('episode-list');
  list.replaceChildren();
  for (const ep of state.viewerRows) {
    const b = button('', () => chooseEpisode(ep), 'episode', state.selected?.id === ep.id);
    const img = make('img');
    img.loading = 'lazy';
    img.alt = '';
    img.src = ep.poster;
    const caption = make('span', 'example-caption');
    caption.append(make('b', '', episodeName(ep)), outcomeBadge(ep));
    b.append(img, caption);
    list.append(b);
  }
}
const cameraNames = { main: 'Main', left: 'Left wrist', right: 'Right wrist', all: 'Three views' };
function applySpeed(player) {
  const rate = Number($('playback-speed').value);
  player.defaultPlaybackRate = rate;
  player.playbackRate = rate;
}
let stopWristRefresh;
function refreshWristViews() {
  stopWristRefresh?.();
  stopWristRefresh = undefined;
  const p = $('player');
  if ($('wrist-pair').hidden || !state.selected || p.readyState < 2) return;
  const width = p.videoWidth / 3;
  const canvases = $('wrist-pair').querySelectorAll('canvas');
  canvases.forEach((canvas, index) => {
    canvas
      .getContext('2d')
      .drawImage(
        p,
        (index + 1) * width,
        0,
        width,
        p.videoHeight,
        0,
        0,
        canvas.width,
        canvas.height,
      );
  });
  if (p.paused || p.ended) return;
  if (p.requestVideoFrameCallback) {
    const id = p.requestVideoFrameCallback(refreshWristViews);
    stopWristRefresh = () => p.cancelVideoFrameCallback(id);
  } else {
    const id = requestAnimationFrame(refreshWristViews);
    stopWristRefresh = () => cancelAnimationFrame(id);
  }
}
function selectCamera(camera) {
  const stage = $('video-stage');
  stage.dataset.camera = camera;
  $('wrist-pair').hidden = camera !== 'all';
  refreshWristViews();
  $('player').setAttribute('aria-label', 'Recorded robot simulation, ' + cameraNames[camera]);
  for (const b of document.querySelectorAll('.camera-controls button'))
    b.setAttribute('aria-pressed', String(b.dataset.camera === camera));
}
function timelineSeconds() {
  return state.trace?.steps * state.trace?.controlDt || $('player').duration;
}
function seekTime(seconds) {
  const p = $('player');
  if (!Number.isFinite(seconds)) return;
  p.currentTime = Math.max(
    0,
    Number.isFinite(p.duration) ? Math.min(p.duration - 0.001, seconds) : seconds,
  );
  updateTrace();
}
function updateTrace() {
  const p = $('player'),
    t = state.trace;
  if (!state.selected) return;
  const duration = timelineSeconds();
  const ratio = duration > 0 ? Math.max(0, Math.min(1, p.currentTime / duration)) : 0;
  const observed = t?.steps
    ? Math.max(0, Math.min(t.steps, Math.floor(p.currentTime / t.controlDt + 1e-6)))
    : 0;
  const panel = $('timeline');
  panel.setAttribute('aria-valuenow', String(Math.round(ratio * 100)));
  $('cursor').style.left = ratio * 100 + '%';
  if (!t || !t.steps || !t.segments.length) {
    $('current-step').textContent = '';
    $('current-mode').textContent = 'Unrecorded';
    $('subtask').textContent = 'No matched action trace for this recording.';
    return;
  }
  $('current-step').textContent = 'Step ' + observed + ' / ' + t.steps;
  if (!observed) {
    $('current-mode').textContent = t.excerpt ? 'Clip start' : 'Initial observation';
    $('subtask').textContent = t.subtasks[t.segments[0][3]] || 'Subtask not recorded';
    return;
  }
  const position = Math.min(observed, t.steps - 1);
  const seg = t.segments.find((s) => s[0] <= position && position < s[1]);
  $('current-mode').textContent = modes[seg?.[2]] || modes.unknown;
  $('subtask').textContent =
    (seg?.[3] != null ? t.subtasks[seg[3]] : null) || 'Subtask not recorded';
}
function drawSubtaskMarkers(trace) {
  const track = $('subtask-markers'),
    detail = $('switch-detail');
  track.replaceChildren();
  detail.hidden = true;
  const segments = trace?.segments ?? [];
  const switches = [];
  for (let i = 1; i < segments.length; i++) {
    const prev = segments[i - 1],
      next = segments[i];
    const from = trace.subtasks[prev[3]],
      to = trace.subtasks[next[3]];
    if (prev[1] === next[0] && from && to && from !== to)
      switches.push({ step: next[0], from, to });
  }
  track.hidden = $('switch-key').hidden = switches.length === 0;
  for (const [i, change] of switches.entries()) {
    const { step, from, to } = change;
    const seconds = step * trace.controlDt;
    const heading = 'Subtask switch at step ' + step + ' (' + seconds.toFixed(2) + ' s)';
    const label = heading + '\nFrom: ' + from + '\nTo: ' + to;
    const marker = button(
      '',
      () => {
        seekTime(seconds);
        detail.replaceChildren(
          make('strong', '', heading),
          make('span', '', 'From: ' + from),
          make('span', '', 'To: ' + to),
        );
        detail.hidden = false;
      },
      'subtask-marker',
    );
    marker.title = label;
    marker.setAttribute('aria-label', label);
    marker.style.left = (100 * step) / trace.steps + '%';
    // Keep closely spaced switches individually reachable on a narrow screen.
    const gap = Math.min(
      step - (switches[i - 1]?.step ?? 0),
      (switches[i + 1]?.step ?? trace.steps) - step,
    );
    marker.style.width = 'min(26px, ' + (100 * gap) / trace.steps + '%)';
    track.append(marker);
  }
}
function drawTrace(t) {
  state.trace = t;
  const box = $('segments');
  box.replaceChildren();
  drawSubtaskMarkers(t);
  if (t?.steps) {
    let at = 0;
    function add(w, mode) {
      if (w <= 0) return;
      const i = make('i', mode);
      i.style.width = (100 * w) / t.steps + '%';
      box.append(i);
    }
    for (const s of t.segments) {
      add(s[0] - at, 'unknown');
      add(s[1] - s[0], s[2]);
      at = s[1];
    }
    add(t.steps - at, 'unknown');
  }
  updateTrace();
}
async function chooseEpisode(ep) {
  const key = ++state.request,
    p = $('player');
  state.selected = ep;
  const note = $('judgment-note');
  note.hidden = true;
  note.textContent = '';
  selectCamera('main');
  const u = $('unavailable');
  $('buffering').hidden = true;
  p.pause();
  p.removeAttribute('src');
  p.removeAttribute('poster');
  p.load();
  const available = !!ep.video;
  p.hidden = !available;
  u.hidden = available;
  u.textContent = available ? '' : 'Recording unavailable for this example.';
  if (available) {
    p.poster = ep.poster;
    p.src = ep.video;
    p.load();
    applySpeed(p);
    p.play().catch(() => {
      // Native controls remain available when autoplay is restricted.
    });
  }
  const meta = $('episode-meta');
  meta.replaceChildren(make('b', '', episodeName(ep)), outcomeBadge(ep));
  renderEpisodeList();
  drawTrace(null);
  if (!ep.trace) return;
  try {
    const res = await fetch(ep.trace);
    if (!res.ok) throw Error(res.status);
    const t = await res.json();
    if (state.request === key) {
      drawTrace(t);
      meta.append(make('span', '', t.score + ' / 100'));
      if (t.judgmentNote) {
        note.textContent = t.judgmentNote;
        note.hidden = false;
      }
      if (t.excerpt || t.partial)
        meta.append(make('span', '', t.partial ? 'Partial recording' : 'Rollout excerpt'));
    }
  } catch {
    if (state.request === key) drawTrace(null);
  }
}
function initViewer() {
  const d = $('viewer'),
    p = $('player'),
    tl = $('timeline');
  for (const b of document.querySelectorAll('.camera-controls button'))
    b.onclick = () => selectCamera(b.dataset.camera);
  const speed = $('playback-speed');
  speed.onchange = () => applySpeed(p);
  p.addEventListener('ratechange', () => {
    if (
      state.selected &&
      [...speed.options].some((option) => Number(option.value) === p.playbackRate)
    )
      speed.value = String(p.playbackRate);
  });
  for (const event of ['waiting', 'stalled', 'playing', 'canplay', 'pause', 'ended'])
    p.addEventListener(event, () => {
      $('buffering').hidden = !(state.selected && !p.paused && !p.ended && p.readyState < 3);
    });
  $('close-viewer').onclick = () => d.close();
  d.onclick = (e) => {
    if (e.target === d) {
      const r = d.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
        d.close();
    }
  };
  d.addEventListener('close', () => {
    ++state.request;
    state.selected = null;
    p.removeAttribute('poster');
    refreshWristViews();
    p.pause();
    p.removeAttribute('src');
    p.load();
  });
  for (const name of ['timeupdate', 'loadedmetadata', 'seeking', 'seeked'])
    p.addEventListener(name, updateTrace);
  for (const name of ['play', 'pause', 'loadeddata', 'seeked'])
    p.addEventListener(name, refreshWristViews);
  p.addEventListener('error', () => {
    if (!state.selected?.video) return;
    $('unavailable').hidden = false;
    $('unavailable').textContent =
      'Video could not load. Check your connection or select another recording.';
  });
  const move = (e) => {
    const r = tl.getBoundingClientRect();
    seekTime(((e.clientX - r.left) / r.width) * timelineSeconds());
  };
  tl.onpointerdown = (e) => {
    tl.setPointerCapture(e.pointerId);
    move(e);
  };
  tl.onpointermove = (e) => {
    if (tl.hasPointerCapture(e.pointerId)) move(e);
  };
  tl.onkeydown = (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    if (Number.isFinite(p.duration))
      seekTime(
        e.key === 'Home'
          ? 0
          : e.key === 'End'
            ? p.duration
            : p.currentTime + (e.key === 'ArrowLeft' ? -1 : 1),
      );
  };
}
async function main() {
  const r = await fetch('data/catalog.json?v=dec210-20261213');
  if (!r.ok) throw Error(r.status);
  data = await r.json();
  const rates = data.methods.find((m) => m.id === 'priora').variant;
  groups = data.families.flatMap((f) =>
    f.variants.map((v) => ({
      id: f.id + '__' + v,
      task: f.id,
      name: f.name,
      dimension: f.dimension,
      rate: rates[f.id + '__' + v],
      variant: v,
      rows: data.exampleOutcomes[f.id + '__' + v].map((success, i) => {
        const number = i + 1,
          id = f.id + '--' + v + '--' + number;
        return {
          id,
          number,
          variant: v,
          success,
          video: 'media/examples/' + id + '.mp4?v=dec210-20261213',
          poster: 'media/posters/' + id + '.jpg?v=dec210-20261213',
          trace: 'data/examples/' + id + '.json?v=dec210-20261213',
        };
      }),
    })),
  );
  // A family pools all layouts. Variant filters use the separately published rates.
  const familyRates = data.methods.find((m) => m.id === 'priora').family;
  const featured = [
    'build_tower', 'play_Xylophone', 'fold_clothes', 'play_tic_tac_toe',
    'hang_mugs', 'press_by_number', 'solve_equation', 'pour_liquid_into_cup',
    'organize_table', 'stack_bowls', 'insert_tubes', 'play_stacking_toy',
  ];
  const rank = (id) => featured.includes(id) ? featured.indexOf(id) : featured.length;
  families = data.families.map((f) => ({
    ...f,
    rate: familyRates[f.id],
    rows: groups.filter((g) => g.task === f.id).flatMap((g) => g.rows),
  })).sort((a, b) => rank(a.id) - rank(b.id));
  initGallery();
  initViewer();
  for (const d of ['', ...dimensions])
    $('heat-dimension').add(new Option(d || 'All dimensions', d));
  $('heat-dimension').onchange = renderMatrix;
  $('granularity').onclick = (e) => {
    const b = e.target.closest('button[data-level]');
    if (!b) return;
    state.level = b.dataset.level;
    for (const child of $('granularity').children)
      child.setAttribute('aria-pressed', String(child === b));
    renderMatrix();
  };
  renderGallery();
  renderStats();
  renderSources();
  initNavigation();
  initPreviews();
  // The tables and gallery insert content above these anchors after the first paint.
  if (['#results', '#heatmap'].includes(location.hash)) {
    $(location.hash.slice(1)).scrollIntoView({ behavior: 'instant' });
  }
}
main().catch(() => {
  const e = $('load-error');
  e.hidden = false;
  e.textContent = 'The evaluation data could not be loaded. Please reload this page.';
});
