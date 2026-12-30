// One page owns navigation, featured replays and the searchable library.
// Each archive provides its own task groups, player and evaluation protocol.
import { initDojo } from './app.js?v=shared2';
import { initColiseum } from './robocoliseum/gallery.js?v=b1k1';
import { initTaskScores } from './robocoliseum/tasks.js?v=official50';
import { initBehavior } from './behavior/results.js?v=b1k1';

import { initReplay } from './replay.js?v=b1k1';

const $ = id => document.getElementById(id);
const names = { dojo: 'RoboDojo', coliseum: 'RoboColiseum II', behavior: 'BEHAVIOR-1K' };
const archives = {};
const pageSize = 12;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const nav = [...document.querySelectorAll('.pr-links a')];
const sections = nav.map(link => document.querySelector(link.hash));
const galleryLink = document.querySelector('.pr-links [href="#gallery"]');
const resultsLink = document.querySelector('.pr-links [href="#results"]');

// A repeated click on the current hash does not fire a hashchange event.
for (const [link, target] of [[galleryLink, $('gallery')], [resultsLink, $('results')]]) {
  link.addEventListener('click', event => {
    if (link.hash === location.hash && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
      event.preventDefault();
      target.scrollIntoView();
    }
  });
}

function markSection() {
  const index = sections.findLastIndex(s => s.getBoundingClientRect().top < 125);
  nav.forEach((link, i) => {
    if (i === Math.max(0, index)) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', markSection, { passive: true });
window.addEventListener('resize', markSection);

function showPipeline(open) {
  $('pipeline').hidden = !open;
  $('show-pipeline').setAttribute('aria-expanded', String(open));
}
$('show-pipeline').onclick = () => {
  showPipeline($('pipeline').hidden);
  if (!$('pipeline').hidden) $('pipeline').scrollIntoView({ block: 'nearest' });
  else if (location.hash === '#pipeline') history.replaceState(null, '', '#overview');
};

function setScope(group, scope) {
  for (const b of $(group).children) {
    b.setAttribute('aria-pressed', String(b.dataset.scope === scope));
  }
}

function showResults(scope) {
  if (scope !== 'behavior' && !archives[scope]) return;
  setScope('result-filter', scope);
  $('dojo-results').hidden = scope !== 'dojo';
  $('coliseum-results').hidden = scope !== 'coliseum';
  $('behavior').hidden = scope !== 'behavior';
  resultsLink.setAttribute('href', { dojo: '#results', coliseum: '#summary', behavior: '#behavior' }[scope]);
}
for (const b of $('result-filter').children) {
  b.onclick = () => {
    showResults(b.dataset.scope);
    history.replaceState(null, '', resultsLink.hash);
  };
}

function interleave(...lists) {
  const mixed = [];
  for (let i = 0; i < Math.max(...lists.map(list => list.length)); i++) {
    for (const list of lists) if (list[i]) mixed.push(list[i]);
  }
  return mixed;
}

function element(tag, cls, text) {
  const el = document.createElement(tag);
  el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}

function initPreviews() {
  const reel = $('reel');
  const toggle = $('preview-toggle');
  const prev = $('previous-preview');
  const next = $('next-preview');
  const visible = new Set();
  let playing;

  // Large three-camera videos are fetched only when visible and playing.
  function sync() {
    const active = playing && !document.hidden && !document.querySelector('dialog[open]');
    for (const video of reel.querySelectorAll('video')) {
      if (!active || !visible.has(video)) {
        video.pause();
        continue;
      }
      if (!video.src) {
        video.src = video.dataset.src;
        video.muted = true;
        video.playbackRate = 2;
      }
      video.play().catch(error => {
        if (error.name === 'NotAllowedError') setPlaying(false);
      });
    }
  }
  function setPlaying(value) {
    playing = value;
    const label = value ? 'Pause' : 'Play';
    toggle.querySelector('span').textContent = label + ' · 2×';
    toggle.setAttribute('aria-label', label + ' previews at 2× speed');
    toggle.querySelector('use').setAttribute('href', value ? '#pr-pause' : '#pr-play');
    sync();
  }
  const observer = new IntersectionObserver(entries => {
    for (const e of entries) {
      if (e.intersectionRatio >= 0.4) visible.add(e.target);
      else visible.delete(e.target);
    }
    sync();
  }, { threshold: 0.4 });

  const clips = scope => (archives[scope]?.demos || []).map(clip => ({ ...clip, scope }));
  for (const clip of interleave(...Object.keys(names).map(clips))) {
    const button = element('button', 'demo');
    button.dataset.scope = clip.scope;
    button.setAttribute('aria-label', 'Watch ' + clip.name + ' from ' + names[clip.scope]);
    button.innerHTML = `<video muted playsinline loop preload="none" aria-hidden="true"></video>
      <span class="demo-caption"><span><small></small><strong></strong></span>
      <svg class="icon" aria-hidden="true"><use href="#pr-expand"/></svg></span>`;
    button.querySelector('small').textContent = names[clip.scope];
    button.querySelector('strong').textContent = clip.name;
    const video = button.querySelector('video');
    video.poster = clip.poster;
    video.dataset.src = clip.video;
    button.onclick = clip.open;
    reel.append(button);
    observer.observe(video);
  }

  function updateArrows() {
    prev.disabled = reel.scrollLeft < 2;
    next.disabled = reel.scrollLeft + reel.clientWidth >= reel.scrollWidth - 2;
  }
  function step(direction) {
    const width = reel.children[1].offsetLeft - reel.children[0].offsetLeft;
    reel.scrollBy({ left: direction * width, behavior: reduced.matches ? 'instant' : 'smooth' });
  }
  prev.onclick = () => step(-1);
  next.onclick = () => step(1);
  reel.addEventListener('scroll', updateArrows, { passive: true });
  new ResizeObserver(updateArrows).observe(reel);
  toggle.onclick = () => setPlaying(!playing);
  setPlaying(!reduced.matches && !navigator.connection?.saveData);
  reduced.addEventListener('change', () => { if (reduced.matches) setPlaying(false); });
  document.addEventListener('visibilitychange', sync);
  const dialogs = new MutationObserver(sync);
  for (const d of document.querySelectorAll('dialog')) {
    dialogs.observe(d, { attributes: true, attributeFilter: ['open'] });
  }
}

let scope = 'all';
let dimension = '';
const normalize = value => value.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
const countLabel = (n, noun) => n + ' ' + noun + (n === 1 ? '' : 's');

function taskCard(task) {
  const card = element('button', 'task');
  const poster = element('span', 'poster');
  if (task.poster) {
    const img = element('img', 'photo');
    img.alt = '';
    img.loading = 'lazy';
    img.src = task.poster;
    img.onerror = () => img.replaceWith(element('span', 'blankphoto', 'Preview unavailable'));
    poster.append(img, element('span', 'play-icon'));
  } else {
    poster.append(element('span', 'unrecorded', 'Scores only'));
  }
  poster.append(element('span', 'episode-count', countLabel(task.count, 'replay')));
  if (scope === 'all') poster.append(element('span', 'archive', names[task.scope]));
  const body = element('span', 'task-body');
  const info = element('span', 'task-info');
  info.append(element('strong', 'task-name', task.name), element('span', 'dimension', task.detail));
  body.append(info);
  // Show rates with their protocol notes only in the individual archive views.
  if (scope !== 'all') {
    const rate = element('span', 'task-rate');
    rate.title = task.rateLabel;
    rate.append(element('b', '', Number(task.rate.toFixed(2)) + '%'), element('span', '', 'success'));
    body.append(rate);
  }
  card.append(poster, body);
  card.onclick = task.open;
  return card;
}

function renderPager(page, pages) {
  const pager = $('gallery-pager');
  pager.replaceChildren();
  if (pages <= 1) return;
  function add(label, to) {
    const b = element('button', '', label);
    b.disabled = to < 0 || to >= pages;
    if (typeof label === 'number') b.setAttribute('aria-label', 'Page ' + label);
    if (to === page) b.setAttribute('aria-current', 'page');
    b.onclick = () => {
      renderGallery(to);
      $('gallery-grid').firstElementChild.focus({ preventScroll: true });
      $('gallery').scrollIntoView();
    };
    pager.append(b);
  }
  add('Previous', page - 1);
  for (let i = 0; i < pages; i++) {
    if (pages <= 7 || i === 0 || i === pages - 1 || Math.abs(page - i) <= 1) add(i + 1, i);
    else if (i === page - 2 || i === page + 2) pager.append(element('span', '', '…'));
  }
  add('Next', page + 1);
}

function renderGallery(page = 0) {
  const words = normalize($('search').value).split(' ');
  const matches = (...fields) => {
    const text = normalize(fields.join(' '));
    return words.every(word => text.includes(word));
  };
  function tasksFor(key) {
    const archive = archives[key];
    if (!archive) return [];
    const tasks = archive.tasks(matches, scope === key);
    if (scope === 'all') {
      // Start the library with examples that aren't already in the filmstrip.
      const featured = new Set(archive.demos.map(clip => clip.name));
      tasks.sort((a, b) => featured.has(a.name) - featured.has(b.name));
    }
    return tasks.map(task => ({ ...task, scope: key }));
  }
  const tasks = scope === 'all' ? interleave(...Object.keys(names).map(tasksFor)) : tasksFor(scope);
  for (const filter of $('dimension-filters').children) {
    const d = filter.dataset.dimension;
    filter.querySelector('span').textContent = tasks.filter(t => !d || t.dimension === d).length;
    filter.setAttribute('aria-pressed', String(d === dimension));
  }
  const filtered = tasks.filter(t => !dimension || t.dimension === dimension);
  const total = filtered.reduce((n, task) => n + task.count, 0);
  const noun = scope !== 'coliseum' ? 'task' : $('grouping').value === 'name' ? 'task name' : 'task–robot pair';
  $('gallery-count').textContent = scope === 'all'
    ? countLabel(total, 'development replay')
    : countLabel(filtered.length, noun) + ' · ' + countLabel(total, 'replay');
  const start = page * pageSize;
  const grid = $('gallery-grid');
  grid.replaceChildren(...filtered.slice(start, start + pageSize).map(taskCard));
  if (!filtered.length) {
    const empty = element('div', 'empty');
    const clear = element('button', '', 'Clear filters');
    clear.onclick = () => {
      $('search').value = '';
      archives[scope]?.reset?.();
      dimension = '';
      renderGallery();
      $('search').focus();
    };
    empty.append(element('p', '', 'No tasks match these filters.'), clear);
    grid.append(empty);
  }
  renderPager(page, Math.ceil(filtered.length / pageSize));
}

function showGallery(key) {
  scope = archives[key] ? key : 'all';
  dimension = '';
  galleryLink.setAttribute('href', scope === 'all' ? '#gallery' : '#gallery-' + scope);
  setScope('benchmark-filter', scope);
  showResults(scope === 'all' ? (archives.dojo ? 'dojo' : archives.coliseum ? 'coliseum' : 'behavior') : scope);
  for (const id of Object.keys(names)) {
    const tools = $(id + '-tools');
    if (tools) tools.hidden = scope !== id;
    $(id + '-note').hidden = scope !== id;
  }
  $('replay-options').hidden = scope !== 'coliseum' || $('more-filters').getAttribute('aria-expanded') !== 'true';
  const filters = $('dimension-filters');
  filters.hidden = scope === 'all';
  filters.replaceChildren();
  if (archives[scope]) {
    for (const d of ['', ...archives[scope].dimensions]) {
      const b = element('button', '', d || 'All tasks');
      b.dataset.dimension = d;
      b.append(element('span', ''));
      b.onclick = () => { dimension = d; renderGallery(); };
      filters.append(b);
    }
  }
  renderGallery();
}

// Keep old links to result subsections and individual RoboColiseum episodes.
function followHash() {
  const id = location.hash === '#tasks' ? 'rc-heatmap' : location.hash.slice(1);
  let target = $(id);
  if (id === 'pipeline') showPipeline(true);
  if (target?.closest('#behavior')) {
    showResults('behavior');
    if (id === 'behavior') target = $('results');
  } else if (id === 'summary' || target?.closest('#coliseum-results')) {
    showResults('coliseum');
    if (id === 'summary') target = $('results');
  } else if (id === 'results' || target?.closest('#dojo-results')) {
    showResults('dojo');
  } else if (['gallery-dojo', 'gallery-coliseum', 'gallery-behavior', 'gallery'].includes(id)) {
    const key = id.split('-')[1] || 'all';
    if (key !== scope) showGallery(key);
    target = $('gallery');
  } else if (id && !target) {
    const key = id.startsWith('b1k-') ? 'behavior' : 'coliseum';
    if (archives[key]?.openEpisode(id)) {
      showGallery(key);
      target = $('gallery');
    }
  }
  if (target) target.scrollIntoView({ behavior: 'instant' });
  markSection();
}

async function init() {
  initTaskScores().catch(error => {
    console.error(error);
    $('official-count').textContent = 'Could not load the table. Download the CSV above. ';
    $('official-table').hidden = true;
  });
  initReplay();
  const refresh = () => renderGallery();
  await Promise.all(Object.entries({ dojo: initDojo, coliseum: initColiseum, behavior: initBehavior }).map(async ([key, load]) => {
    try {
      archives[key] = await load(refresh);
    } catch (error) {
      console.error(error);
      $('load-error').hidden = false;
      $('load-error').textContent += names[key] + ' could not load. Refresh to retry. ';
      if (key === 'behavior' && !$('b1k-metrics').childElementCount) $('b1k-error').hidden = false;
      document.querySelectorAll('button[data-scope="' + key + '"]').forEach(b => {
        if (key !== 'behavior' || b.closest('#benchmark-filter')) b.disabled = true;
      });
    }
  }));
  if (!Object.keys(archives).length) {
    for (const id of ['benchmarks', 'gallery']) $(id).hidden = true;
    showResults('behavior');
    return;
  }
  if (!archives.dojo) showResults('coliseum');
  initPreviews();
  for (const b of $('benchmark-filter').children) {
    b.onclick = () => {
      showGallery(b.dataset.scope);
      history.replaceState(null, '', galleryLink.hash);
    };
  }
  $('search').oninput = refresh;
  showGallery('all');
  await document.fonts.ready;
  window.addEventListener('hashchange', followHash);
  followHash();
}
init();
