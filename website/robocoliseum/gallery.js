'use strict';
const $ = id => document.getElementById(id);
const video = $('video');
const state = {active:null};
const outcome = a => a.success ? 'Success' : 'Failure';
const mean = (a,key) => a.length ? a.reduce((n,x) => n + Number(x[key]),0)/a.length : null;
const score = n => n == null ? '—' : (n*100).toFixed(2);
const pct = n => n == null ? '—' : score(n)+'%';
const won = rows => rows.filter(x => x.success).length;
const replayCount = rows => rows.filter(x => x.video).length;
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
// Local scores come from the same episode groups as the results table.
// The public snapshot retains the board's published rounding and missing values.
function compareAgents(snapshot, groups, report) {
  const table = $('rc-comparison');
  const columns = { name: 'Agent', overall: 'Overall', ...state.groups, setup: 'Model / harness' };
  const metrics = ['overall', ...Object.keys(state.groups)];
  const best = Object.fromEntries(metrics.map(key =>
    [key, Math.max(...snapshot.agents.map(a => a[key]).filter(Number.isFinite))]));
  const local = {
    name: 'PRIORA', setup: 'GPT-6.3 Astra', overall: 100 * mean(groups, 'weighted'),
    ...Object.fromEntries(groups.map(g => [g.key, 100 * g.weighted])),
  };

  const official = report && {
    name: 'PRIORA', setup: 'GPT-6.3 Astra',
    ...Object.fromEntries(metrics.map(k => [k, report.scores[k] * 100])),
  };

  function row(agent) {
    const tr = el('tr');
    const name = el('th', agent.name);
    name.scope = 'row';
    if (agent === official) name.append(el('span', 'Official · pending', 'flag rc-local'));
    if (agent === local) name.append(el('span', 'Local', 'flag rc-local'));
    if (agent.ranked === false) name.append(el('span', 'Unranked', 'flag rc-unranked'));
    if (agent.rsi) name.append(el('span', agent.rsi === 'assisted' ? 'RSI†' : 'RSI', 'flag rsi'));
    if (agent.skills) name.append(el('span', 'Skills', 'flag notes'));
    tr.append(name);
    for (const key of metrics) {
      const value = agent[key];
      const td = el('td');
      const bar = el('span', value == null ? '—' : value.toFixed(2), 'rc-number');
      if (agent !== official && agent !== local && value === best[key]) {
        bar.classList.add('rc-best');
        bar.append(el('span', ' (highest public score)', 'sr-only'));
      }
      if (key === 'overall') bar.style.setProperty('--score', value + '%');
      td.append(bar);
      tr.append(td);
    }
    tr.append(el('td', agent.setup || '—', 'rc-setup'));
    return tr;
  }

  table.tBodies[0].replaceChildren(...[official, local].filter(Boolean).map(row));
  const head = table.tHead.insertRow();
  let sortBy, direction;
  function sort(key) {
    direction = key === sortBy ? -direction : metrics.includes(key) ? -1 : 1;
    sortBy = key;
    for (const th of head.cells) {
      if (th.dataset.key === key) {
        th.setAttribute('aria-sort', direction === 1 ? 'ascending' : 'descending');
        th.querySelector('.arrow').textContent = direction === 1 ? '↑' : '↓';
      } else {
        th.removeAttribute('aria-sort');
        th.querySelector('.arrow').textContent = '↕';
      }
    }
    const ordered = [...snapshot.agents].sort((a, b) => {
      const x = a[key], y = b[key];
      if (x == null || y == null) return Number(x == null) - Number(y == null);
      return direction * (typeof x === 'string' ? x.localeCompare(y, 'en') : x - y);
    });
    table.tBodies[1].replaceChildren(...ordered.map(row));
  }
  for (const [key, label] of Object.entries(columns)) {
    const th = el('th');
    th.scope = 'col';
    th.dataset.key = key;
    const btn = el('button', label);
    btn.type = 'button';
    const arrow = el('span', '', 'arrow');
    arrow.setAttribute('aria-hidden', 'true');
    btn.append(arrow);
    btn.onclick = () => sort(key);
    th.append(btn);
    head.append(th);
  }
  sort('overall');
}

function summary(snapshot, report) {
  if (report) {
    const labels = { overall: 'Overall', dexmanip: 'Dexterous manipulation', finemanip: 'Precision manipulation',
      wbc: 'Whole-body coordination', crsemb: 'Cross-embodiment transfer' };
    $('official-scores').replaceChildren(...Object.entries(labels).map(([key, label]) => {
      const cell = el('div');
      cell.append(el('span', label), el('b', score(report.scores[key])));
      return cell;
    }));
  } else {
    $('official-scores').textContent = 'See the linked report for dimension scores.';
  }
  const rows = state.all;
  const taskCount = new Set(rows.map(x => x.task)).size;
  const table = $('dimensions');
  const groups = Object.entries(state.groups).map(([key,label])=>{
    const subset = rows.filter(x => x.group===key);
    return {key, label, n:subset.length, videos:replayCount(subset), success:mean(subset,'success'),
      stage:mean(subset,'stage'),weighted:mean(subset,'weighted')};
  });
  const macro = key => groups.every(x=>x.n) ? mean(groups,key) : null;
  function summaryRow(g) {
    const tr=el('tr');
    const sr=el('td'), bar=el('span',pct(g.success),'measure');
    bar.style.setProperty('--value', (100*g.success)+'%');
    sr.append(bar);
    tr.append(el('th',g.label),el('td',g.n),sr,el('td',score(g.weighted)),el('td',score(g.stage)),el('td',g.videos));
    return tr;
  }
  table.tBodies[0].replaceChildren(...groups.map(summaryRow));
  table.tFoot.replaceChildren(summaryRow({label:'Four-dimension mean',n:'—',videos:'—',success:macro('success'),stage:macro('stage'),weighted:macro('weighted')}));
  const cards=[
    ['Four-dimension score',score(macro('weighted')),'Equal dimension weights'],
    ['Episode success',pct(mean(rows,'success')),won(rows)+' of '+rows.length+' successful'],
    ['Scored episodes',rows.length,taskCount+' tasks · '+(rows.length/taskCount)+' episodes each'],
    ['Execution replays',replayCount(rows),'30 fps · Both outcomes']
  ];
  $('metrics').replaceChildren(...cards.map(([label,value,detail])=>{
    const card=el('div');
    card.append(el('span',label),el('b',value),el('small',detail));
    return card;
  }));
  if (snapshot) compareAgents(snapshot, groups, report);
  else {
    $('rc-comparison').parentElement.hidden = true;
    $('rc-agent-error').hidden = false;
  }
  $('stamp').textContent=state.snapshot.slice(0,16)+' CST';
  heatmap();
}
function heatmap() {
  const dimension = $('rc-dimension').value;
  const rows = state.all.filter(x => !dimension || x.group === dimension);
  const tasks = groupRows(rows, false);
  const order = $('rc-order').value;
  const dims = Object.keys(state.groups);
  if (order === 'group') tasks.sort(([a],[b]) => dims.indexOf(a.group) - dims.indexOf(b.group));
  if (order === 'success' || order === 'weighted') {
    tasks.sort((a,b) => mean(b,order) - mean(a,order) || mean(b,'weighted') - mean(a,'weighted'));
  }
  const mode = state.color || 'success';
  $('rc-count').textContent = tasks.length + ' tasks · ' + won(rows) + ' of ' + rows.length +
    ' successful · ' + pct(mean(rows,'success'));
  const legend = $('rc-legend');
  if (mode === 'success') {
    legend.replaceChildren(el('span','Success','rc-win'), el('span','Failure','rc-loss'));
  } else {
    legend.replaceChildren(el('span','0'), el('i',null,'rc-ramp'), el('span','100'));
  }
  const grid = $('rc-grid');
  const head = el('tr');
  for (const label of ['Task / Robot','Success','Score']) head.append(el('th',label));
  for (const x of [...tasks[0]].sort((a,b)=>a.number-b.number)) {
    const th = el('th','E'+x.number);
    th.title = 'Episode ' + x.number;
    head.append(th);
  }
  grid.tHead.replaceChildren(head);
  const body = document.createDocumentFragment();
  let lastGroup;
  for (const task of tasks) {
    task.sort((a,b)=>a.number-b.number);
    const sample = task[0];
    if (order === 'group' && lastGroup !== sample.group) {
      const band = el('tr',null,'rc-band');
      const label = el('th',state.groups[sample.group]);
      label.colSpan = head.childElementCount;
      band.append(label);
      body.append(band);
      lastGroup = sample.group;
    }
    const row = el('tr');
    const name = el('th',sample.title);
    name.scope = 'row';
    name.append(el('small', sample.robot + (order === 'group' ? '' : ' · '+state.groups[sample.group])));
    row.append(name, el('td', pct(mean(task,'success'))), el('td',score(mean(task,'weighted'))));
    for (const x of task) {
      const td = el('td');
      const cell = el('button',String(Math.round(100*x.weighted)), x.success ? 'rc-hit' : '');
      const desc = x.title+' · '+x.robot+' · Episode '+x.number+' · '+outcome(x)+' · Score '+score(x.weighted);
      cell.type = 'button';
      cell.title = desc;
      cell.setAttribute('aria-label','Watch '+desc);
      cell.dataset.episode = x.id;
      cell.onclick = () => openTask(task,x,'#rc-heatmap');
      if (mode === 'weighted') {
        const step = Math.round(x.weighted * 100);
        cell.style.background = 'hsl(218 74% ' + (97 - step * .56) + '%)';
        cell.style.color = step >= 64 ? '#fff' : '#0d2452';
      }
      td.append(cell);
      row.append(td);
    }
    body.append(row);
  }
  grid.tBodies[0].replaceChildren(body);
}
function heatmapControls() {
  for (const [key,label] of Object.entries(state.groups)) $('rc-dimension').add(new Option(label,key));
  $('rc-dimension').onchange = $('rc-order').onchange = heatmap;
  const modes = document.querySelectorAll('#rc-heatmap [data-view]');
  for (const button of modes) button.onclick = () => {
    state.color = button.dataset.view;
    for (const b of modes) b.setAttribute('aria-pressed',String(b === button));
    heatmap();
  };
}

function groupRows(rows, byTitle) {
  const map=new Map();
  for(const x of rows) {
    const key=byTitle ? x.title : x.task;
    if(!map.has(key)) map.set(key,[]);
    map.get(key).push(x);
  }
  return [...map.values()].sort(([a],[b])=>a.title.localeCompare(b.title)||a.robot.localeCompare(b.robot));
}
function clearFilters() {
  $('grouping').value = 'task';
  $('platform').value = $('outcome').value = '';
}
function filters(refresh) {
  for(const robot of [...new Set(state.all.map(x=>x.robot))].sort()) $('platform').add(new Option(robot,robot));
  $('more-filters').onclick = () => {
    const options = $('replay-options');
    options.hidden = !options.hidden;
    $('more-filters').setAttribute('aria-expanded', String(!options.hidden));
  };
  $('platform').onchange=$('outcome').onchange=$('grouping').onchange=()=>refresh();
  $('close-watch').onclick=()=>$('watch').close();
  $('watch').addEventListener('click',e=>{
    if(e.target!==$('watch'))return;
    const box=e.target.getBoundingClientRect();
    if(e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom) $('watch').close();
  });
  $('revision').querySelector('a').onclick=e=>{
    e.preventDefault();
    $('watch').close();
    location.hash = 'notes';
  };
  $('watch').onclose=()=>{
    video.pause();video.removeAttribute('src');video.load();
    $('watch-player').classList.remove('large');
    document.documentElement.classList.remove('viewing');
    if (location.hash === '#' + state.active?.id) history.replaceState(null, '', state.returnHash);
    state.active=null;
  };
}
function preview(rows) {
  return rows.find(x=>x.video && !x.video.dimPreview) || rows.find(x=>x.video) || rows[0];
}
function replaySource(clip) {
  return clip.host === 'pages' ? 'robocoliseum/media/' + clip.file
    : 'https://github.com/EchO-NN/PRIORA/releases/download/robocoliseum-ii-500-20261223/' + clip.file;
}
function featuredReplays() {
  return [
    'g2crsbwuji-stack-bowls-3',
    'arxone-write-uppercase-letter-with-pen-5',
    'g2crsb90d-insert-building-block-3',
  ].map(id => state.all.find(ep => ep.id === id))
    .filter(ep => ep?.video)
    .map(ep => ({
      name: ep.title, poster: 'robocoliseum/media/' + ep.id + '.jpg?v=rc500', video: replaySource(ep.video),
      open: () => openTask(state.all.filter(row => row.task === ep.task), ep, '#benchmarks'),
    }));
}
function galleryTasks(matches, filtered) {
  const robot = filtered && $('platform').value;
  const outcomeFilter = filtered && $('outcome').value;
  const byTitle = filtered && $('grouping').value === 'name';
  const count = [robot, outcomeFilter, byTitle].filter(Boolean).length;
  $('more-filters').querySelector('span').textContent = count || '';
  $('more-filters').classList.toggle('active', count > 0);
  const scored = state.all;
  const rows = scored.filter(x =>
    (!robot || robot === x.robot) &&
    (!outcomeFilter || (x.video && outcomeFilter === String(x.success))) &&
    matches(x.title, x.id, x.robot, state.groups[x.group], x.prompt, 'RoboColiseum II')
  );
  return groupRows(rows, byTitle).map(group => {
    const head = group[0], clip = preview(group);
    const robots = new Set(group.map(x => x.robot));
    const label = robots.size === 1 ? head.robot : robots.size + ' robots';
    // Rate always includes all ten episodes per task, even when filtered by outcome.
    const tasks = new Set(group.map(x => x.task));
    const all = scored.filter(x => tasks.has(x.task));
    return {
      name: head.title,
      dimension: state.groups[head.group],
      detail: label + ' · ' + state.groups[head.group],
      count: replayCount(group),
      poster: clip.video ? 'robocoliseum/media/' + clip.id + '.jpg?v=rc500' : null,
      rate: mean(all, 'success') * 100,
      rateLabel: won(all) + ' of ' + all.length + ' scored episodes',
      open: () => openTask(group),
    };
  });
}
function openTask(rows,initial,returnHash) {
  const dialog=$('watch');
  state.returnHash = returnHash || location.hash || '#gallery';
  state.family=rows;
  const x=initial||preview(rows);
  const robots=[...new Set(rows.map(y=>y.robot))].sort();
  $('embodiments').replaceChildren();
  $('embodiments').hidden=robots.length===1;
  for(const robot of robots){
    const b=el('button',robot);
    b.onclick=()=>{
      const examples=rows.filter(y=>y.robot===robot);
      pickRobot(preview(examples));
    };
    $('embodiments').append(b);
  }
  document.documentElement.classList.add('viewing');
  dialog.showModal();
  dialog.scrollTop=0;
  pickRobot(x);
}
function pickRobot(x) {
  for(const b of $('embodiments').children)b.setAttribute('aria-pressed',b.textContent===x.robot);
  const examples=state.family.filter(y=>y.task===x.task).sort((a,b)=>a.number-b.number);
  const list=$('examples');
  list.replaceChildren(...examples.map(e => {
    const button = el('button',null,'example');
    button.dataset.id = e.id;
    button.title = 'Episode '+e.number+' · '+outcome(e);
    button.append(el('span','Ep. '+e.number),el('span',outcome(e),e.success?'yes':'no'));
    button.onclick = () => select(e);
    return button;
  }));
  select(x);
}
function highlight() {
  for(const b of $('examples').querySelectorAll('button')){
    if(b.dataset.id===state.active.id)b.setAttribute('aria-current','true');
    else b.removeAttribute('aria-current');
  }
}
function select(x, link=true) {
  state.active=x;
  const clip=x.video;
  if (link) history.replaceState(null,'','#'+x.id);
  $('robot').textContent='RoboColiseum II · ' + x.robot;
  $('episode').textContent='Episode '+x.number+' · '+state.groups[x.group];
  $('title').textContent=x.title;
  $('prompt').textContent=x.prompt;
  $('badge').className=x.success?'yes':'no';
  $('badge').textContent=outcome(x);
  $('rc-calls').textContent=String(x.dispatches);
  $('rc-attempts').textContent = 'Stage scores · ' + x.attempts + (x.attempts === 1 ? ' attempt' : ' attempts');
  $('rc-stages').replaceChildren(...x.stages.map((s, i) => {
    const line = el('li');
    const name = s.name.replace(/_/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2');
    line.append(el('span', (i+1)+'. '+name), el('b',score(s.score)));
    return line;
  }));
  $('rc-history').hidden = !x.priorOutcomes;
  $('rc-history').textContent = x.priorOutcomes
    ? 'Earlier attempts in order · ' + x.priorOutcomes.join(' → ') : '';
  $('stage').textContent=score(x.stage);
  $('weighted').textContent=score(x.weighted);
  $('steps').textContent=x.steps.toLocaleString('en-US');
  $('revision').hidden=!x.revised;
  $('watch').classList.toggle('score-only',!clip);
  if(!clip) {
    video.pause();
    highlight();
    return;
  }
  state.rate=clip.fps;
  state.frames=clip.frames;
  makeTrace(clip);
  $('error').hidden=true;
  $('screen').style.setProperty('--h',clip.height);
  $('sample').textContent=clip.camera+' · '+clip.fps+' fps · '+clip.frames.toLocaleString('en-US')+' frames';
  const src=replaySource(clip);
  $('download').href=src;
  $('seek').max=clip.frames-1;
  video.pause();
  video.poster='robocoliseum/media/'+x.id+'.jpg?v=rc500';
  video.src=src;
  video.setAttribute('aria-label',x.robot+' · '+x.title+' · Episode '+x.number);
  video.load();
  video.playbackRate=Number($('speed').value);
  playStatus(); draw(0); highlight();
}
const clock = t => Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
function current() {
  return Math.min(state.frames-1,Math.floor(video.currentTime*state.rate+.0001));
}
function draw(i=current()) {
  paintTrace(i);
  $('frame').textContent=clock(i/state.rate)+' / '+clock(state.frames/state.rate);
  $('seek').value=i;
  $('seek').setAttribute('aria-valuetext','Frame '+(i+1)+' of '+state.frames);
  $('back').disabled=i===0;
  $('forward').disabled=i===state.frames-1;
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
const kinds = {left:'Left arm',right:'Right arm',both:'Both arms',hand:'Hand command',body:'Upper body',base:'Base',combined:'Coordinated',settle:'Final hold'};
const modes = {eef:'End-effector targets',joint:'Joint targets',base:'Base motion',hold:'Stabilization'};
const stamp = frame => (frame/state.rate).toFixed(2)+' s';
function actionAt(frame) {
  return Math.max(0,state.moves.findLastIndex(a=>a.frame<=frame));
}
function gotoAction(index) {
  const move=state.moves[index];
  if (move) seek(move.frame);
}
function makeTrace(clip) {
  state.moves=clip.timeline;
  state.move=-1;
  const strip=$('strip'), list=$('moves'), legend=$('legend');
  strip.replaceChildren();list.replaceChildren();legend.replaceChildren();
  $('hint').hidden=true;
  strip.setAttribute('aria-valuemax',state.moves.length);
  const seen=new Set();
  let steps=0;
  state.moves.forEach((a,i)=>{
    a.from=steps+1;
    if(a.kind!=='settle') steps+=a.steps;
    a.to=steps;
    const end=state.moves[i+1]?.frame ?? state.frames;
    const segment=el('i');
    segment.dataset.kind=a.kind;
    segment.style.width=(end-a.frame)/state.frames*100+'%';
    strip.append(segment);
    const item=el('button');
    item.type='button';
    item.dataset.kind=a.kind;
    item.append(el('span',String(i+1).padStart(2,'0')),el('strong',a.label),el('small',stamp(a.frame)));
    item.onclick=()=>gotoAction(i);
    list.append(item);
    if(!seen.has(a.kind)){
      seen.add(a.kind);
      const label=el('span',kinds[a.kind]);
      label.dataset.kind=a.kind;
      legend.append(label);
    }
  });
}
function paintTrace(frame) {
  if (!state.moves) return;
  const i=actionAt(frame), a=state.moves[i];
  $('playhead').style.left=(frame/Math.max(1,state.frames-1)*100)+'%';
  if (i===state.move) return;
  const list=$('moves');
  const last=list.children[state.move];
  if(last) last.removeAttribute('aria-current');
  state.move=i;
  const selected=list.children[i];
  selected.setAttribute('aria-current','step');
  const top=selected.offsetTop;
  if(top<list.scrollTop||top+selected.offsetHeight>list.scrollTop+list.clientHeight)
    list.scrollTop=top-list.clientHeight/2+selected.offsetHeight/2;
  $('now').textContent=a.label;
  $('now').dataset.kind=a.kind;
  $('step-index').textContent=a.kind==='settle'?'After execution':('Steps '+a.from+'–'+a.to);
  $('mode').textContent=modes[a.mode]+(a.points?' · '+a.points+' waypoint'+(a.points===1?'':'s'):'');
  $('prev-action').disabled=i===0;
  $('next-action').disabled=i===state.moves.length-1;
  $('block-count').textContent=(i+1)+' / '+state.moves.length;
  $('strip').setAttribute('aria-valuenow',i+1);
  $('strip').setAttribute('aria-valuetext','Action '+(i+1)+' · '+a.label);
}
function traceControls() {
  const strip=$('strip'), hint=$('hint');
  const fraction=e=>Math.max(0,Math.min(1,(e.clientX-strip.getBoundingClientRect().left)/strip.clientWidth));
  const index=e=>actionAt(Math.floor(fraction(e)*state.frames));
  strip.onpointermove=e=>{
    const i=index(e), a=state.moves[i];
    hint.textContent=stamp(a.frame)+' · '+a.label;
    hint.hidden=false;
    const margin=Math.min(strip.clientWidth/2,hint.offsetWidth/2);
    hint.style.left=Math.max(margin,Math.min(strip.clientWidth-margin,fraction(e)*strip.clientWidth))+'px';
  };
  strip.onpointerleave=strip.onpointercancel=()=>{hint.hidden=true;};
  strip.onclick=e=>{hint.hidden=true;gotoAction(index(e));};
  $('prev-action').onclick=()=>gotoAction(state.move-1);
  $('next-action').onclick=()=>gotoAction(state.move+1);
  strip.onkeydown=e=>{
    const actions={ArrowLeft:state.move-1,ArrowRight:state.move+1,Home:0,End:state.moves.length-1};
    if (Object.hasOwn(actions,e.key)) {e.stopPropagation();e.preventDefault();gotoAction(actions[e.key]);}
  };
  let raf;
  function tick(){draw();if(!video.paused)raf=requestAnimationFrame(tick);}
  video.addEventListener('playing',()=>{cancelAnimationFrame(raf);tick();});
  video.addEventListener('pause',()=>{cancelAnimationFrame(raf);draw();});
}
function controls() {
  traceControls();
  $('screen').onclick = $('play').onclick = toggle;
  $('speed').onchange = () => { video.playbackRate = Number($('speed').value); };
  $('seek').oninput = () => seek(Number($('seek').value));
  $('back').onclick = () => seek(current()-1);
  $('forward').onclick = () => seek(current()+1);
  video.onplay = video.onpause = video.onended = playStatus;
  video.onerror = showError;
  video.ontimeupdate = video.onseeked = () => draw();
  $('expand').onclick = async () => {
    const p = $('watch-player');
    if (document.fullscreenElement) return document.exitFullscreen();
    if (!p.classList.contains('large') && p.requestFullscreen) {
      try { await p.requestFullscreen(); return; } catch {}
    }
    p.classList.toggle('large');
  };
  document.addEventListener('keydown', e => {
    if (!$('watch').open||!state.active?.video) return;
    if (e.key === 'Escape' && $('watch-player').classList.contains('large')) {
      e.preventDefault();$('watch-player').classList.remove('large');return;
    }
    if (/INPUT|SELECT|BUTTON|A/.test(e.target.tagName) || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowRight') seek(current()+1);
    else if (e.key === 'ArrowLeft') seek(current()-1);
    else if (e.code === 'Space') toggle();
    else return;
    e.preventDefault();
  });
}
function openEpisode(id) {
  const ep = state.all.find(x => x.id === id.split('~')[0]);
  if (!ep) return false;
  openTask(state.all.filter(x => x.task === ep.task), ep, '#gallery-coliseum');
  return true;
}

export async function initColiseum(refresh) {
  async function load(file) {
    const response = await fetch('robocoliseum/' + file);
    if (!response.ok) throw Error(response.status);
    return response.json();
  }
  const [catalog, snapshot, report] = await Promise.all([
    load('episodes.json?v=rc500all'),
    load('agents.json?v=20261223').catch(() => null),
    load('official.json?v=20261229').catch(() => null),
  ]);
  state.all = catalog.episodes;
  state.groups = catalog.groups;
  state.snapshot = catalog.snapshot;
  controls();
  filters(refresh);
  heatmapControls();
  summary(snapshot, report);
  return {
    dimensions: Object.values(state.groups),
    tasks: galleryTasks,
    demos: featuredReplays(),
    openEpisode,
    reset: clearFilters,
  };
}
