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
  withOpen: false,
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
let data, paper, methods, groups, families;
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
function methodLabel(method, compact = false, markAdaptations = true) {
  const label = document.createDocumentFragment();
  const parts = compact && method.name.match(/^(.+) \((.+)\)$/);
  label.append(parts ? parts[1] : method.name);
  if (markAdaptations && method.adaptations?.length) {
    const mark = make('sup', 'method-star', '*');
    mark.title = method.adaptations
      .map((a) => (a === 'RSI' ? 'Recursive self-improvement (RSI)' : 'Task-specific guidance or skills'))
      .join(' and ');
    mark.setAttribute('aria-label', mark.title);
    label.append(mark);
  }
  if (parts) label.append(make('span', 'configuration', ' ' + parts[2]));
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
// Keep each score paired with the cost and timing from the same evaluation.
const astra = 'GPT-6 Astra';
function manipISA(model, cps, successes, scores, labelPosition) {
  // Table 1 reports total token spend per success and an episode-weighted score.
  // Reconstruct cost per attempt and the equally weighted mean used here.
  return {
    model, cost: cps * successes / 126,
    score: scores.reduce((sum, score) => sum + score, 0) / scores.length,
    labelPosition,
  };
}
const otherAgentRuns = [
  {
    name: 'KARD', rsi: true,
    runs: [{ model: astra, cost: (55 * 10 + 1643) / 270 + 0.0517 * 50, score: 87.60, labelPosition: 'above-right' }],
    url: 'https://arxiv.org/html/2612.01893v1',
    note: 'KnowinAgent with RSI. Table 5 reports $1.53 at the authors’ rates. We reprice 55M uncached and 1,643M cached tokens across 270 episodes, plus 51.7k output tokens per episode, at standard rates.',
  },
  {
    name: 'ManipISA',
    runs: [
      manipISA(astra, 17.8981, 72, [66.67, 41.88, 67.50, 66.67, 62.50], 'above'),
      manipISA('Claude Fable 5.2', 11.0996, 69, [60.83, 76.88, 55.62, 50, 62.50], 'above'),
      manipISA('Qwen3.8-Flash-Next', 0.6509, 31, [18.06, 24.82, 33.70, 52.78, 31.25], 'above-right'),
    ],
    url: 'https://arxiv.org/html/2612.05002v1#S4.T1',
    note: '126 episodes per model. We multiply cost per success by the number of successes and divide by 126 (Table 1, Eq. 5). We average the five reported dimension scores.',
  },
  {
    name: 'PyRUA-Lean',
    runs: [{ model: astra, cost: 2.40, score: 58.20, labelPosition: 'right',
      runtime: 12.7, approximate: true, timePosition: 'below-right', zoomPosition: 'below' }],
    url: 'https://arxiv.org/pdf/2610.01939#page=11',
    timeNote: 'RGB only, no RSI. Section 4.3 reports about 12.7 minutes per episode across 2,100 episodes. Table 7 reports the score.',
    note: 'RGB only, 2,100 episodes. The authors estimate the cost at their model gateway in Section 4.3. Table 7 gives the score.',
  },
  {
    name: 'Agent-as-Policy',
    runs: [{ model: astra, score: 63.63, runtime: 8.6, approximate: true, timePosition: 'callout', zoomPosition: 'below' }],
    url: 'https://yifank.github.io/post-astra-robotics/',
    timeNote: 'Figure 7 reports about 8.6 minutes of wall time per episode across the 2,100 seed-0 episodes. The released logs exclude simulator startup.',
    scoreUrl: 'https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/blob/robodojo-seed0-v1/results/seed0/_summary.md',
  },
  {
    name: 'uni-robot-agent',
    runs: [
      { model: astra, cost: 21.292319, score: 51.90, labelPosition: 'above' },
      { model: 'Qwen3.8-Flash-Next', cost: 1.090718, score: 31.39, labelPosition: 'below-right' },
      { model: 'DeepSeek-V4.1-Flash', cost: 0.942606, score: 27.11, labelPosition: 'below-right' },
    ],
    url: 'https://openrua.ai/uni-robot-agent',
    note: '252 episodes per model. Figure 13 gives token costs at reference API prices and the five-dimension scores from Table 1.',
  },
  {
    name: 'The Harness',
    runs: [{ model: 'DeepSeek V4.1 Flash', cost: 0.006, score: 39.59, labelPosition: 'above-right' }],
    url: 'https://web.eecs.umich.edu/~stellayu/publication/doc/2026harnessCoRLL.pdf#page=2',
    note: 'The Harness with Simate-beta, 2,100 episodes. Table 1 reports the language model cost. It excludes the local VLA.',
  },
  {
    name: 'EmbodiedEvo', rsi: true,
    runs: [{ model: astra, cost: 5.732, score: 38.64, labelPosition: 'right' }],
    url: 'https://arxiv.org/pdf/2610.18867#page=17',
    note: 'Skills and Lessons, 210 development episodes. Table 8 reports the cost of test execution, including failures. The full leaderboard run uses different layouts.',
  },
];

// Table 3 is a separate evaluation, including for methods in the cost chart.
function aogDevelopment(name, runtime, score, timePosition, rsi, label) {
  return {
    name, label, rsi, cohort: 'AoG dev',
    runs: [{ model: astra, runtime, score, timePosition }],
    url: 'https://arxiv.org/html/2611.30101v1#S4.T3',
    sourceGroup: 'AoG dev',
    timeNote: 'Agent on Guard, Table 3 compares AoG, EmbodiedEvo, PhysicalRSI 1.0 and GPT-6 Astra on the same 210 development episodes. Times exclude RSI training.',
  };
}

const timingStudies = [
  {
    name: 'Kinex',
    runs: [
      { model: 'GPT-6.2 Astra', score: 67.916667, runtime: 10.304474, timePosition: 'above' },
      { model: astra, score: 46.375, runtime: 9.993691, timePosition: 'right', zoomPosition: 'below' },
    ],
    url: 'https://huggingface.co/datasets/stacx-lab/kinex-benchmark-robodojo-robocasa/blob/main/v10/robodojo-v114-seed0/presentation/data.json',
    timeNote: 'We averaged wall time across the v10 logs and gave each of the five dimensions equal weight for score. Both runs used medium reasoning effort. GPT-6.2 used kinex-sim (84 episodes) and GPT-6 used rosbridge (42 episodes).',
  },
  {
    name: 'Auriga',
    runs: [{ model: astra, score: 64, runtime: 18.8, timePosition: 'right', zoomPosition: 'above-right' }],
    url: 'https://arxiv.org/html/2611.01112v1',
    timeNote: 'Tables 4, 11 and 16 report the score and average wall time over 6,299 scored episodes on 42 tasks.',
  },
  aogDevelopment('Agent on Guard', 20.2, 58.92, 'right', true, 'AoG'),
  {
    name: 'StageCraft', cohort: 'mini',
    runs: [{ model: astra, score: 53.91, runtime: 5336.4 / 46, timePosition: 'left' }],
    url: 'https://arxiv.org/html/2612.04330v1',
    timeNote: 'Mini evaluation on 34 non-Open tasks, one layout and one seed. We averaged the 46 durations in Appendix A, Table 4, including tools, simulation and waiting. Table 1 gives the four-dimension mean score.',
  },
  aogDevelopment('EmbodiedEvo', 83.9, 44.52, 'above', true),
  aogDevelopment('PhysicalRSI 1.0', 60.1, 36.37, 'above', true),
  {
    name: 'Astra (Zhou et al.)', label: 'Astra · Zhou',
    runs: [{ model: astra, score: 35.17, runtime: 28.43, timePosition: 'below', zoomPosition: 'left' }],
    url: 'https://arxiv.org/html/2610.28259v1',
    timeNote: 'Zhou et al. report the RoboDojo score in Figure 8e and the average execution time in Figure 15. Their evaluation covers 42 tasks with 10 trials each.',
  },
  aogDevelopment('Astra (AoG)', 103, 29.03, 'left', false, 'Astra · AoG'),
];

// Both plots use the same two 170-episode PRIORA runs, regardless of the task selector.
function agentStudies() {
  const priora = (key, name, labelPosition, timePosition, zoomPosition) => {
    const sample = data.runs[key][0];
    const usage = paper.usage.find(r => r.system === name);
    return {
      name, key, url: 'data/usage.csv',
      runs: [{ model: 'GPT-6.3 Astra', cost: Number(usage.mean_gpt_usd), score: sample.meanScore,
        labelPosition, runtime: Number(usage.adjusted_minutes), timePosition, zoomPosition }],
      timeNote: usage.episodes + ' episodes on 34 tasks. Unadjusted control time averaged ' +
        (sample.meanRuntimeSeconds / 60).toFixed(2) + ' minutes. The chart uses adjusted time.',
      note: usage.episodes + ' episodes on 34 tasks. The estimate covers GPT inference for the selected attempts.',
    };
  };
  // Cache hits are included in the input total. Missing attempts stay outside the estimate.
  const [input, cached, output, episodes] = [988910406, 922633856, 946660, 85];
  const just = {
    name: 'JustRUA', lowerBound: true,
    runs: [{ model: astra, score: 49.84375, cost: ((input - cached) * 10 + cached + output * 50) / 1e6 / episodes,
      labelPosition: 'left' }],
    url: 'https://github.com/ZefanW/robodojo-l3-dashboard',
    note: 'P50_111 coordinate solving, 85 episodes. The recorded cache hits give a lower bound. ' +
      '20 attempts have no token counts. The paper’s $12.53 estimate covers only the first round and assumes full cache reuse.',
  };
  return [
    priora('full', 'PRIORA-Full', 'above-right', 'above-right', 'above-left'),
    priora('track', 'PRIORA-RGB', 'below', 'below-right', 'below-left'),
    {
      name: 'HexaShell',
      runs: [
        { model: 'GPT-6.2 Astra', score: 89.0, runtime: 1056 / 60, timePosition: 'below', zoomPosition: 'left',
          cost: 1.115 * (0.79 * 8 + 0.21 * 0.4) + 0.006668 * 40, labelPosition: 'below-right' },
        { model: astra, score: 79.0, runtime: 1414 / 60, timePosition: 'right', zoomPosition: 'below-left' },
      ],
      url: 'https://github.com/HexaFuture/HexaShell/blob/7988c6a321778d7b22c32c79ce22443964425926/hexashell_paper.pdf#page=46',
      timeNote: 'Agent Track runs without skills on 34 tasks. Tables 1 and 24 report 1,056 seconds for GPT-6.2 Astra and 1,414 seconds for GPT-6 Astra. Both means include failed requests and retry waits.',
      note: 'Author evaluation without skills, 34 tasks. Tables 1 and 24 report the score and the average usage per episode (1.115M input tokens, 21% cached, and 6,668 output tokens). The separate leaderboard score of 89.80 has no matching token report.',
    },
    ...otherAgentRuns,
    just,
  ];
}

function renderAgentChart(metric, studies) {
  const timing = metric === 'runtime';
  const plot = $(metric + '-plot');
  const rows = $(metric + '-rows');
  const references = $(metric + '-references');
  plot.replaceChildren();
  rows.replaceChildren();
  references.replaceChildren();
  let maxX = timing ? 120 : 25;
  const minScore = timing ? 20 : 0;
  const xPosition = value => 100 * value / maxX + '%';
  const scorePosition = score => 100 * (score - minScore) / (100 - minScore) + '%';
  for (let tick = minScore; tick <= 100; tick += timing ? 10 : 20) {
    const line = make('span', 'score-tick');
    line.style.bottom = scorePosition(tick);
    line.append(make('span', '', String(tick)));
    plot.append(line);
  }
  const ticks = [];
  const positionPoints = [];
  const intervals = timing ? 6 : 5;
  for (let i = 0; i <= intervals; i++) {
    const line = make('span', 'agent-tick');
    line.style.left = (100 * i / intervals) + '%';
    const tick = make('span');
    ticks.push(tick);
    line.append(tick);
    plot.append(line);
  }

  const cited = new Set();
  for (const study of studies) {
    const runs = study.runs.filter(run => Number.isFinite(run[metric]));
    if (!runs.length) continue;
    const { name, key, url, rsi } = study;
    const lowerBound = !timing && study.lowerBound;
    const point = make('span', 'agent-point');
    point.append(make('span', '', study.label || name));
    plot.append(point);
    const row = rows.insertRow();
    if (key) {
      point.classList.add(key);
      row.classList.add(key);
    }
    if (lowerBound) point.classList.add('lower-bound');
    const th = make('th');
    th.scope = 'row';
    const symbol = make('i', 'agent-marker' + (lowerBound ? ' lower-bound' : ''));
    symbol.setAttribute('aria-hidden', 'true');
    th.append(symbol, name);
    if (rsi) th.append(' ', make('b', 'flag rsi', 'RSI'));
    const value = make('td');
    const score = make('td');
    row.append(th, value, score);
    const sourceName = study.sourceGroup || name;
    if (!cited.has(sourceName)) {
      const source = make('dt');
      source.append(safeLink(sourceName + ' ↗', url));
      const description = make('dd', '', timing ? study.timeNote : study.note);
      if (study.scoreUrl) description.append(' ', safeLink('Score report ↗', study.scoreUrl));
      references.append(source, description);
      cited.add(sourceName);
    }

    let current = runs[0];
    function position() {
      const zoom = timing && maxX === 30;
      point.hidden = row.hidden = current[metric] > maxX;
      point.dataset.position = timing
        ? (zoom && current.zoomPosition) || current.timePosition
        : current.labelPosition;
      point.style.left = xPosition(current[metric]);
      point.style.bottom = scorePosition(current.score);
    }
    positionPoints.push(position);
    function show(run) {
      current = run;
      value.textContent = timing
        ? (run.approximate ? '≈ ' + run.runtime.toFixed(1) : run.runtime.toFixed(2))
        : (lowerBound ? '≥ $' : '$') + run.cost.toFixed(run.cost < 0.01 ? 3 : 2);
      score.textContent = pct(run.score);
      position();
      const unit = timing ? ' min per episode' : ' per episode';
      point.title = [name, run.model, value.textContent + unit, score.textContent + ' / 100'].join(' · ');
    }
    if (runs.length > 1) {
      const select = make('select');
      select.setAttribute('aria-label', name + ' model');
      runs.forEach((run, i) => select.add(new Option(run.model, String(i))));
      select.onchange = () => show(runs[select.selectedIndex]);
      th.append(select);
    } else {
      th.append(make('span', '', [runs[0].model, study.cohort].filter(Boolean).join(' · ')));
    }
    show(runs[0]);
    function highlight(active) {
      point.classList.toggle('highlight', active);
      row.classList.toggle('highlight', active);
    }
    for (const element of [point, row]) {
      element.onpointerenter = () => highlight(true);
      element.onpointerleave = () => highlight(false);
    }
    th.onfocusin = () => highlight(true);
    th.onfocusout = () => highlight(false);
  }
  function setRange(limit) {
    maxX = limit;
    ticks.forEach((tick, i) => { tick.textContent = (timing ? '' : '$') + i * maxX / intervals; });
    positionPoints.forEach(position => position());
    if (timing) {
      for (const button of $('runtime-range').children) {
        button.setAttribute('aria-pressed', String(Number(button.value) === maxX));
      }
    }
  }
  if (timing) {
    for (const button of $('runtime-range').children) button.onclick = () => setRange(Number(button.value));
  }
  setRange(maxX);
}

const resultDimensions = () => state.withOpen ? dimensions : dimensions.slice(0, 4);
const isOurs = m => m.id === 'priora' || m.id === 'priora-track';

function meanSR(m, dims) {
  if (dims.some(d => !Number.isFinite(m.dims[d]))) return null;
  // Prefer a published aggregate when its component rates have been rounded.
  const published = dims.includes('Open') ? m.avg : m.trackSR;
  return published ?? dims.reduce((sum, d) => sum + m.dims[d], 0) / dims.length;
}

function renderRuns() {
  const cards = $('run-summary');
  cards.replaceChildren();
  const withOpen = state.withOpen;
  $('selection-count').textContent = (withOpen ? '42 tasks · 5' : '34 tasks · 4') + ' dimensions · 15 episodes per task';
  for (const [key, label, description] of [
    ['full', 'PRIORA-Full', 'RGB-D · fingertip forces'],
    ['rgb', 'PRIORA-RGB', 'RGB · FT7 · seed 2'],
  ]) {
    const run = paper.runs[key][Number(withOpen)];
    if (!run) continue;
    const card = make('div', 'run-card ' + key);
    const title = make('div', 'run-title');
    title.append(make('strong', '', label), make('span', '', description));
    const metrics = make('dl');
    for (const [name, value] of [
      ['Mean SR', pct(run.meanSR) + '%'], ['Pooled SR', pct(100 * run.successes / run.episodes) + '%'],
      ['Successes', run.successes + ' / ' + run.episodes],
    ]) {
      const metric = make('div');
      metric.append(make('dt', '', name), make('dd', '', value));
      metrics.append(metric);
    }
    card.append(title, metrics);
    cards.append(card);
  }
  $('run-note').textContent = (withOpen
    ? 'Only PRIORA-Full covers Open. '
    : 'Both configurations use GPT-6.3 Astra and WALL-OSS 1.0 Lite. Including Open, PRIORA-Full averages 85.28% across five dimensions. ')
    + 'Mean success rate (SR) weights dimensions equally. Pooled SR counts each episode equally. Both evaluations are local.';
}

function renderPaperTables() {
  for (const dimension of [...dimensions.slice(0, 4), 'Non-Open']) {
    const row = $('seed-rows').insertRow();
    row.append(make('th', '', dimension));
    for (const scope of ['main', 'all_completed']) {
      const item = paper.seed2.find(r => r.dimension === dimension && r.scope === scope);
      row.append(make('td', '', item.successes + ' / ' + item.episodes),
        make('td', '', item.mean_sr_pct + '%'), make('td', '', item.mean_score));
    }
  }
  for (const usage of paper.usage) {
    const row = $('usage-rows').insertRow();
    row.append(make('th', '', usage.system), make('td', '', usage.mean_gpt_calls),
      make('td', '', Number(usage.mean_total_tokens).toLocaleString('en-US')),
      make('td', '', '$' + usage.mean_gpt_usd), make('td', '', usage.adjusted_minutes + ' min'));
  }
}

function initResults() {
  const switches = document.querySelectorAll('.result-scope');
  function update() {
    for (const group of switches)
      for (const b of group.children)
        b.setAttribute('aria-pressed', String(b.dataset.open === String(state.withOpen)));
    renderRuns();
    renderStats();
  }
  for (const group of switches) {
    for (const withOpen of [false, true]) {
      const b = button(withOpen ? 'With Open' : 'w/o Open', () => {
        if (state.withOpen === withOpen) return;
        const before = group.getBoundingClientRect().top;
        state.withOpen = withOpen;
        if (state.statsSort === 'Open' && !withOpen) {
          state.statsSort = 'avg';
          state.statsDesc = true;
        }
        update();
        // Keep the control under the pointer when the result cards above it change height.
        const delta = group.getBoundingClientRect().top - before;
        if (delta) window.scrollBy({ top: delta, behavior: 'instant' });
      });
      b.dataset.open = String(withOpen);
      group.append(b);
    }
  }
  update();
}

function renderStats() {
  const t = $('summary');
  t.replaceChildren(t.querySelector('caption'));
  const dims = resultDimensions();
  const rows = paper.methods.map(m => ({ ...m, avg: meanSR(m, dims) }));
  const metrics = [['avg', 'Mean SR'], ...dims.map(d => [d, d])];
  const cols = [['name', 'Method'], ['type', 'Type'], ['model', 'Model'], ...metrics];
  const get = (m, k) => dims.includes(k) ? m.dims[k] : m[k];
  const head = t.createTHead();
  header(head, cols, state.statsSort, state.statsDesc, k => {
    state.statsDesc = k === state.statsSort ? !state.statsDesc : metrics.some(([key]) => key === k);
    state.statsSort = k;
    renderStats();
    t.querySelector('th[aria-sort] button').focus({ preventScroll: true });
  });
  const body = t.createTBody(), best = {};
  for (const [k] of metrics)
    best[k] = Math.max(...rows.map(m => get(m, k)).filter(Number.isFinite));
  for (const m of order(rows, state.statsSort, state.statsDesc, get)) {
    const row = body.insertRow();
    row.dataset.method = m.id;
    if (isOurs(m)) row.className = 'ours';
    const th = make('th');
    th.scope = 'row';
    const name = make('span', 'method-name');
    name.append(methodLabel(m, true, false));
    th.append(name);
    if (m.independent) name.append(make('sup', '', 'p'));
    if (m.rsi === '✓') th.append(make('span', 'flag rsi', 'RSI'));
    if (m.rule.includes('✓')) th.append(make('span', 'flag notes', m.rule));
    const kind = make('td', 'method-type');
    kind.append(make('span', 'kind', m.type));
    kind.dataset.type = m.type;
    row.append(th, kind, make('td', 'model-name', m.model));
    for (const [k] of metrics) {
      const v = get(m, k);
      const winner = Number.isFinite(v) && v === best[k];
      const cell = make('td', winner ? 'best' : '');
      if (winner) cell.setAttribute('aria-label', pct(v) + '%, highest in column');
      if (!Number.isFinite(v)) cell.setAttribute('aria-label', 'Not reported');
      if (k === 'avg' && Number.isFinite(v)) {
        const track = make('span', 'mean-track');
        track.style.setProperty('--rate', v + '%');
        track.setAttribute('aria-hidden', 'true');
        cell.append(track);
      }
      cell.append(make('span', 'rate-value', pct(v)));
      row.append(cell);
    }
  }
  $('method-count').textContent = 'Success rate (%) · ' + countLabel(rows.length, 'method') + ' · ' +
    (state.withOpen ? '42 tasks · 5 dimensions' : '34 tasks · 4 dimensions');
  $('stats-note').textContent = 'Mean SR weights dimensions equally. Dashes indicate unreported results. ' +
    'The comparison uses the 14 December 2026 leaderboard and independent reports listed in Appendix C.4.';
}

// The legend and the cells use the same absolute scale for every dimension.
const heatStops = [
  [236, 241, 248],
  [188, 224, 240],
  [109, 193, 220],
  [54, 154, 209],
  [37, 102, 192],
  [29, 59, 148],
];
function tint(v) {
  const last = heatStops.length - 1,
    k = Math.min(last, Math.max(0, v * last / 100)),
    lo = Math.floor(k),
    hi = Math.min(last, lo + 1);
  return heatStops[lo].map((c, i) => Math.round(c + (heatStops[hi][i] - c) * (k - lo)));
}
function heatLegend() {
  const legend = make('div', 'heat-scale');
  legend.setAttribute('aria-hidden', 'true');
  const ramp = make('i');
  ramp.style.background = 'linear-gradient(to right, ' + heatStops.map(c => 'rgb(' + c + ')').join(',') + ')';
  legend.append(ramp, make('span', '', '0%'), make('span', '', '50%'), make('span', '', '100%'));
  legend.append(make('span', 'missing-key', 'Not reported'));
  return legend;
}
function heatCell(method, task) {
  const value = method[state.level][task.id];
  const cell = make('td');
  const rate = Number.isFinite(value) ? pct(value) + '%' : 'Not reported';
  const name = task.name + (task.variant ? ' · ' + labelFor(task.variant) : '');
  cell.setAttribute('aria-label', name + '\n' + method.name + ' · ' + rate);
  cell.tabIndex = -1;
  if (Number.isFinite(value)) {
    const rgb = tint(value);
    cell.style.backgroundColor = 'rgb(' + rgb + ')';
    cell.style.color = rgb[1] < 121 ? 'white' : 'black';
    cell.append(make('span', '', String(Number(value.toFixed(1)))));
  } else {
    cell.className = 'missing';
    cell.textContent = '—';
  }
  return cell;
}
function renderMatrix() {
  const table = $('matrix');
  table.replaceChildren(table.querySelector('caption'));
  table.parentElement.scrollTop = 0;
  // Only task-level releases belong in this matrix. Keep both PRIORA runs together.
  const available = methods.filter(m => m.family && !m.legacy);
  const ours = state.level === 'family' ? paper.methods : available;
  const columns = [ours.find(m => m.id === 'priora'), ours.find(m => m.id === 'priora-track'),
    ...order(available.filter(m => !isOurs(m)), 'avg', true, m => meanSR(m, dimensions.slice(0, 4)))];
  table.style.setProperty('--references', columns.length - 1);
  const head = table.createTHead();
  const cols = [['task', 'Task'], ...columns.map((m) => [m.id, methodLabel(m, true)])];
  header(head, cols, state.heatSort, state.heatDesc, (k) => {
    state.heatDesc = k === state.heatSort ? !state.heatDesc : k !== 'task';
    state.heatSort = k;
    renderMatrix();
    table.querySelector('th[aria-sort] button').focus({ preventScroll: true });
  });
  head.querySelector('th').prepend(heatLegend());
  const which = $('heat-dimension').value;
  const list = state.level === 'family' ? data.families : groups;
  const noun = state.level === 'family' ? 'task' : 'variant';
  const sortMethod = columns.find(m => m.id === state.heatSort);
  const lookup = r => sortMethod ? sortMethod[state.level][r.id] : r.name;
  let total = 0;
  for (const dimension of which ? [which] : dimensions) {
    const tasks = list.filter(r => r.dimension === dimension);
    total += tasks.length;
    const body = table.createTBody();
    const label = make('th');
    label.scope = 'rowgroup';
    label.colSpan = cols.length;
    const title = make('span', '', dimension);
    title.append(make('small', '', countLabel(tasks.length, noun)));
    label.append(title);
    body.insertRow().append(label);
    for (const task of order(tasks, state.heatSort, state.heatDesc, lookup)) {
      const row = body.insertRow();
      const th = make('th');
      th.scope = 'row';
      const link = button(task.name, () => openGroup(task.id), 'row-link');
      if (task.variant) link.append(make('span', 'variant', labelFor(task.variant)));
      th.append(link);
      row.append(th, ...columns.map(m => heatCell(m, task)));
    }
  }
  $('heat-count').textContent = (state.level === 'family' ? 'PRIORA · 15 episodes per task · ' : 'Archive · 5 layouts per task · ') + countLabel(total, noun) + ' · ' + countLabel(columns.length, 'method');
  table.querySelector('td').tabIndex = 0;
}

function initMatrix() {
  const table = $('matrix');
  const tip = make('div', 'heat-tip');
  tip.hidden = true;
  tip.setAttribute('aria-hidden', 'true');
  $('heatmap').append(tip);
  let active;
  function clear() {
    if (!active) return;
    active.classList.remove('pointed');
    table.querySelector('th.pointed')?.classList.remove('pointed');
    tip.hidden = true;
    active = null;
  }
  function inspect(cell) {
    if (cell === active) return;
    clear();
    if (!cell) return;
    active = cell;
    cell.classList.add('pointed');
    table.tHead.rows[0].cells[cell.cellIndex].classList.add('pointed');
    tip.textContent = cell.getAttribute('aria-label');
    tip.hidden = false;
    const rect = cell.getBoundingClientRect();
    const x = rect.left + (rect.width - tip.offsetWidth) / 2;
    tip.style.left = Math.max(8, Math.min(x, innerWidth - tip.offsetWidth - 8)) + 'px';
    tip.style.top = (rect.bottom + tip.offsetHeight + 8 < innerHeight
      ? rect.bottom + 5 : rect.top - tip.offsetHeight - 5) + 'px';
  }
  table.onpointerover = e => inspect(e.target.closest('td'));
  table.onpointerleave = e => { if (e.pointerType !== 'touch') clear(); };
  table.onfocusin = event => {
    const cell = event.target.closest('td');
    if (cell && cell.tabIndex === -1) {
      table.querySelector('td[tabindex="0"]').tabIndex = -1;
      cell.tabIndex = 0;
    }
    // Keyboard focus can scroll both the matrix and the page before the next paint.
    if (cell) requestAnimationFrame(() => {
      if (document.activeElement === cell) inspect(cell);
    });
  };
  table.onfocusout = clear;
  table.parentElement.onscroll = clear;
  window.addEventListener('scroll', clear, { passive: true });
  window.addEventListener('resize', clear);
  document.addEventListener('pointerdown', e => { if (!e.target.closest('#matrix td')) clear(); });
  table.onkeydown = e => {
    if (e.key === 'Escape') return clear();
    const cell = e.target.closest('td');
    if (!cell || !e.key.startsWith('Arrow')) return;
    e.preventDefault();
    const rows = [...table.querySelectorAll('tbody tr')].filter(r => r.cells.length > 1);
    const y = rows.indexOf(cell.parentElement) + (e.key === 'ArrowDown') - (e.key === 'ArrowUp');
    const x = cell.cellIndex + (e.key === 'ArrowRight') - (e.key === 'ArrowLeft');
    const next = rows[y]?.cells[x];
    if (!next || !x) return;
    next.focus();
  };
  $('heat-values').onchange = () => table.classList.toggle('show-values', $('heat-values').checked);
  $('heat-values').onchange();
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
  renderMatrix();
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
    'PRIORA · arXiv:2612.22936',
    'Tables 3–8 report success rates, usage, control allocation and additional RGB evaluations.',
    paper.source,
  );
  entry(
    'Development archive',
    'The 210 Full recordings and historical comparisons below use separate evaluation protocols.',
    'https://github.com/EchO-NN/PRIORA',
  );
  for (const m of data.methods.filter((m) => m.id !== 'priora' && !m.legacy)) {
    entry(methodLabel(m), m.protocol, m.url);
    for (const source of (m.sources || []).filter((s) => s.url !== m.url)) {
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
  async function load(name) {
    const response = await fetch('data/' + name + '.json?v=paper-v1');
    if (!response.ok) throw Error(name + ' ' + response.status);
    return response.json();
  }
  [data, paper] = await Promise.all([load('catalog'), load('paper')]);
  methods = data.methods;
  const rates = methods.find((m) => m.id === 'priora').variant;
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
  renderGallery();
  renderPaperTables();
  initResults();
  const studies = agentStudies();
  renderAgentChart('cost', studies);
  renderAgentChart('runtime', [...studies, ...timingStudies].sort((a, b) => b.runs[0].score - a.runs[0].score));
  initMatrix();
  renderSources();
  initNavigation();
  initPreviews();
  // The tables and gallery insert content above these anchors after the first paint.
  if (['#results', '#agent-cost', '#agent-runtime', '#comparison', '#heatmap'].includes(location.hash)) {
    const anchor = location.hash;
    await document.fonts?.ready;
    if (location.hash === anchor) $(anchor.slice(1)).scrollIntoView({ behavior: 'instant' });
  }
}
main().catch(() => {
  const e = $('load-error');
  e.hidden = false;
  e.textContent = 'The evaluation data could not be loaded. Please reload this page.';
});
