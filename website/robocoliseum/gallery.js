'use strict';
const $ = id => document.getElementById(id);
const video = $('video');
const state = {group:'', batch:0, active:null};
const outcome = a => a.success ? 'Success' : 'Failure';
const norm = s => s.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim();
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
function summary() {
  const rows = state.all.filter(x => !state.batch || x.batch === state.batch);
  const planned = state.batches.filter(x => !state.batch || state.batch===x.batch).reduce((s,x)=>s+x.planned,0);
  const table = $('dimensions');
  const groups = Object.entries(state.groups).map(([key,label])=>{
    const subset = rows.filter(x => x.group===key);
    return {label, n:subset.length, videos:replayCount(subset), success:mean(subset,'success'),
      stage:mean(subset,'stage'),weighted:mean(subset,'weighted')};
  });
  const macro = key => groups.every(x=>x.n) ? mean(groups,key) : null;
  function summaryRow(g) {
    const tr=el('tr');
    const sr=el('td'), bar=el('span',pct(g.success),'measure');
    bar.style.setProperty('--value', (100*g.success)+'%');
    sr.append(bar);
    tr.append(el('th',g.label),el('td',g.n),sr,el('td',score(g.stage)),el('td',score(g.weighted)),el('td',g.videos));
    return tr;
  }
  table.tBodies[0].replaceChildren(...groups.map(summaryRow));
  table.tFoot.replaceChildren(summaryRow({label:'Four-dimension mean',n:'—',videos:'—',success:macro('success'),stage:macro('stage'),weighted:macro('weighted')}));
  const cards=[
    ['Four-dimension score',score(macro('stage')),'Equal dimension weights'],
    ['Episode success',pct(mean(rows,'success')),won(rows)+' of '+rows.length+' successful'],
    ['Scored episodes',rows.length,planned+' planned · '+new Set(rows.map(x=>x.task)).size+' tasks scored'],
    ['Execution replays',replayCount(rows),'30 fps · Both outcomes']
  ];
  $('metrics').replaceChildren(...cards.map(([label,value,detail])=>{
    const card=el('div');
    card.append(el('span',label),el('b',value),el('small',detail));
    return card;
  }));
  for (const b of $('batches').children) b.setAttribute('aria-pressed',Number(b.dataset.batch)===state.batch);
  $('stamp').textContent=state.batches.filter(x=>!state.batch||x.batch===state.batch).map(x=>x.snapshot.slice(0,16)).sort().at(-1)+' CST';
  state.scored=rows;
  $('series').value=String(state.batch);
}
function comparison() {
  const dim=$('task-group').value;
  const rows=state.all.filter(x=>!dim||x.group===dim);
  const tasks=new Map();
  for (const row of rows) {
    if (!tasks.has(row.task)) tasks.set(row.task,[]);
    tasks.get(row.task).push(row);
  }
  const table=$('comparison');
  const ordered=[...tasks.values()].sort(([a],[b])=>a.title.localeCompare(b.title)||a.robot.localeCompare(b.robot));
  const paired=ordered.filter(a=>a.some(x=>x.batch===1)&&a.some(x=>x.batch===2));
  function render(a,isTotal=false) {
    const tr=el('tr');
    const th=el('th',isTotal?'Shared tasks · pooled':a[0].title);
    if (!isTotal) th.append(el('small',a[0].robot+' · '+state.groups[a[0].group]));
    tr.append(th);
    const scores=[];
    for (const batch of [1,2]) {
      const r=a.filter(x=>x.batch===batch);
      const flag=el('td',r.length?won(r)+' / '+r.length:'—');
      flag.title=pct(mean(r,'success'));
      const s=mean(r,'stage');
      scores.push(s);
      tr.append(flag,el('td',score(s)));
    }
    const diff=scores.includes(null)?null:100*(scores[1]-scores[0]);
    tr.append(el('td',diff==null?'—':(diff>0?'+':'')+diff.toFixed(2),diff>0?'up':diff<0?'down':''));
    const cell=el('td');
    const videos=a.filter(x=>x.video);
    if (!isTotal && videos.length) {
      const button=el('button','Play · '+videos.length);
      button.onclick=()=> {
        openTask(a);
      };
      cell.append(button);
    } else cell.textContent='—';
    tr.append(cell);
    return tr;
  }
  table.tBodies[0].replaceChildren(...ordered.map(a=>render(a)));
  table.tFoot.replaceChildren(...(paired.length?[render(paired.flat(),true)]:[]));
  $('paired').textContent='Success shows wins / scored episodes. The last row pools episodes across the '+paired.length+' tasks scored in both batches. Stage Δ is the change from Batch 1 to Batch 2.';
}
function groupRows(rows) {
  const byTitle=$('grouping').value==='name';
  const map=new Map();
  for(const x of rows) {
    const key=byTitle ? x.title : x.task;
    if(!map.has(key)) map.set(key,[]);
    map.get(key).push(x);
  }
  return [...map.values()].sort(([a],[b])=>a.title.localeCompare(b.title)||a.robot.localeCompare(b.robot));
}
function clearFilters() {
  $('grouping').value='task';
  $('platform').value=$('outcome').value=$('query').value=state.group='';
}
function filters() {
  for(const [key,title] of Object.entries({'':'All tasks',...state.groups})) {
    const b=el('button',title);
    b.dataset.group=key;
    b.append(el('span'));
    b.onclick=()=>{state.group=key;refresh();};
    $('filters').append(b);
    if(key) $('task-group').add(new Option(title,key));
  }
  $('task-group').onchange=comparison;
  for(const robot of [...new Set(state.all.map(x=>x.robot))].sort()) $('platform').add(new Option(robot,robot));
  $('more-filters').onclick = () => {
    const options = $('replay-options');
    options.hidden = !options.hidden;
    $('more-filters').setAttribute('aria-expanded', String(!options.hidden));
  };
  $('query').oninput=$('platform').onchange=$('outcome').onchange=$('grouping').onchange=()=>refresh();
  function changeBatch(batch) {
    state.batch=Number(batch);
    summary(); refresh();
  }
  for(const b of $('batches').children) b.onclick=()=>changeBatch(b.dataset.batch);
  $('series').onchange=()=>changeBatch($('series').value);
  $('close-viewer').onclick=()=>$('watch').close();
  $('watch').addEventListener('click',e=>{
    if(e.target!==$('watch'))return;
    const box=e.target.getBoundingClientRect();
    if(e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom) $('watch').close();
  });
  $('revision').querySelector('a').onclick=e=>{
    e.preventDefault();
    state.returnHash='#notes';
    $('watch').close();
    $('notes').scrollIntoView({block:'start'});
  };
  $('watch').onclose=()=>{
    video.pause();video.removeAttribute('src');video.load();
    $('player').classList.remove('large');
    document.documentElement.classList.remove('viewing');
    history.replaceState(null,'',state.returnHash||'#gallery');
    state.active=null;
  };
}
const perPage=12;
function preview(rows) {
  return rows.find(x=>x.video && !x.video.dimPreview) || rows.find(x=>x.video) || rows[0];
}
function replaySource(clip) {
  return clip.host === 'pages' ? 'media/' + clip.file
    : 'https://raw.githubusercontent.com/EchO-NN/PRIORA/main/recordings/robocoliseum/' + clip.file;
}
function initPreviews() {
  const demos = [
    'g2crsbwuji-stack-bowls-3',
    'arxone-write-uppercase-letter-with-pen-5',
    'g2crsb90d-insert-building-block-3',
  ].map(id => state.all.find(ep => ep.id === id))
    .filter(ep => ep?.video)
    .map(ep => ({
      name: ep.title, poster: 'media/' + ep.id + '.jpg?v=cut2', video: replaySource(ep.video),
      open: () => openTask(state.all.filter(row => row.task === ep.task), ep, '#benchmarks'),
    }));
  window.initFeaturedReplays(demos, replayCount(state.all), $('watch'));
}
function taskCard(rows) {
  const head=rows[0], clip=preview(rows);
  const b=el('button',null,'task');
  b.dataset.task=head.task;
  const cover=el('span',null,'poster');
  if(clip.video){
    const img=el('img',null,'photo');
    img.alt='';img.loading='lazy';img.src='media/'+clip.id+'.jpg?v=cut2';
    cover.append(img,el('span',null,'play-icon'));
  }else{
    cover.append(el('span','Scores only','unrecorded'));
  }
  const n=replayCount(rows);
  cover.append(el('span',n===1?'1 replay':n+' replays','episode-count'));
  const footer=el('span',null,'task-body');
  const about=el('span',null,'task-info');
  const robots=new Set(rows.map(x=>x.robot));
  const robot=robots.size===1?head.robot:robots.size+' robots';
  about.append(el('strong',head.title,'task-name'),el('span',robot+' · '+state.groups[head.group],'dimension'));
  const rate=el('span',null,'task-rate');
  const all=state.scored.filter(x=>rows.some(y=>y.task===x.task));
  rate.append(el('b',Number((mean(all,'success')*100).toFixed(2))+'%'),el('span','success'));
  rate.title=won(all)+' of '+all.length+' scored episodes';
  footer.append(about,rate);
  b.append(cover,footer);
  b.onclick=()=>openTask(rows);
  return b;
}
function refresh(page=0) {
  const count = [$('platform').value, $('outcome').value, $('grouping').value === 'name'].filter(Boolean).length;
  $('more-filters').querySelector('span').textContent = count || '';
  $('more-filters').classList.toggle('active', count > 0);
  const words=norm($('query').value).split(' ');
  const matches=state.scored.filter(x=>{
    const text=norm([x.title,x.id,x.robot,state.groups[x.group],x.prompt].join(' '));
    return (!$('platform').value||$('platform').value===x.robot) &&
      (!$('outcome').value||(x.video && $('outcome').value===String(x.success))) &&
      words.every(w=>text.includes(w));
  });
  for(const b of $('filters').children) {
    b.setAttribute('aria-pressed',b.dataset.group===state.group);
    b.querySelector('span').textContent=groupRows(matches.filter(x=>!b.dataset.group||x.group===b.dataset.group)).length;
  }
  const items=matches.filter(x=>!state.group||x.group===state.group);
  const groups=groupRows(items);
  const noun = $('grouping').value === 'name' ? 'task name' : 'task';
  const n = replayCount(items);
  $('count').textContent = groups.length + ' ' + noun + (groups.length === 1 ? '' : 's')
    + ' · ' + n + (n === 1 ? ' replay' : ' replays');
  const first=page*perPage;
  $('list').replaceChildren(...groups.slice(first,first+perPage).map(taskCard));
  const pager=$('gallery-pager');
  pager.replaceChildren();
  if(!groups.length){
    const p=el('p','No tasks match your filters. ');
    const reset=el('button','Clear filters');
    reset.onclick=()=>{clearFilters();refresh();};
    p.append(reset);$('list').append(p);
  }
  const pages=Math.ceil(groups.length/perPage);
  if(pages<=1)return;
  function add(label,to,current=false) {
    const b=el('button',label);
    b.disabled=to<0||to>=pages;
    if(/^\d+$/.test(label))b.setAttribute('aria-label','Page '+label);
    if(current)b.setAttribute('aria-current','page');
    b.onclick=()=>{
      refresh(to);
      $('list').firstElementChild.focus({preventScroll:true});
      $('gallery').scrollIntoView({block:'start'});
    };
    pager.append(b);
  }
  add('Previous',page-1);
  for(let i=0;i<pages;i++)add(String(i+1),i,i===page);
  add('Next',page+1);
}
function openTask(rows,initial,returnHash) {
  const dialog=$('watch');
  state.returnHash=returnHash || (initial?'#gallery':location.hash||'#gallery');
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
  list.replaceChildren();
  for(const batch of [1,2]) {
    const rows=examples.filter(y=>y.batch===batch);
    if(!rows.length)continue;
    const row=el('div',null,'batch-line');
    row.append(el('strong','Batch '+batch));
    for(const e of rows) {
      const b=el('button',null,'example');
      b.dataset.id=e.id;
      b.title='Episode '+e.number+' · '+outcome(e)+(e.video?'':' · Scores only');
      b.append(el('span','Ep. '+e.number),el('span',outcome(e),e.success?'yes':'no'));
      if(!e.video)b.append(el('small','Scores only'));
      b.onclick=()=>select(e);
      row.append(b);
    }
    list.append(row);
  }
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
  $('robot').textContent=x.robot;
  $('episode').textContent='Batch '+x.batch+' · Ep. '+x.number+' · '+state.groups[x.group];
  $('title').textContent=x.title;
  $('prompt').textContent=x.prompt;
  $('badge').className=x.success?'yes':'no';
  $('badge').textContent=outcome(x);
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
  video.poster='media/'+x.id+'.jpg?v=cut2';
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
    const p = $('player');
    if (document.fullscreenElement) return document.exitFullscreen();
    if (!p.classList.contains('large') && p.requestFullscreen) {
      try { await p.requestFullscreen(); return; } catch {}
    }
    p.classList.toggle('large');
  };
  document.addEventListener('keydown', e => {
    if (!$('watch').open||!state.active?.video) return;
    if (e.key === 'Escape' && $('player').classList.contains('large')) {
      e.preventDefault();$('player').classList.remove('large');return;
    }
    if (/INPUT|SELECT|BUTTON|A/.test(e.target.tagName) || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowRight') seek(current()+1);
    else if (e.key === 'ArrowLeft') seek(current()-1);
    else if (e.code === 'Space') toggle();
    else return;
    e.preventDefault();
  });
}
async function init() {
  const response=await fetch('episodes.json?v=tasks3');
  if(!response.ok) throw Error(response.status);
  const catalog=await response.json();
  state.all=catalog.episodes;
  state.groups=catalog.groups;
  state.batches=catalog.batches;
  const id=location.hash.slice(1).split('~')[0];
  controls(); filters(); summary(); comparison();
  $('summary').hidden=$('gallery').hidden=false;
  $('loading').hidden=true;
  refresh();
  initPreviews();
  const ep=state.all.find(x=>x.id===id);
  if(ep) openTask(state.all.filter(x=>x.task===ep.task),ep);
  else if(['tasks','notes','summary','gallery','benchmarks'].includes(id)) {
    await document.fonts.ready;
    if(location.hash === '#' + id) $(id).scrollIntoView({block:'start',behavior:'instant'});
  }
}
init().catch(error=>{
  $('loading').hidden=false;
  $('loading').textContent='Could not load the snapshot. Refresh this page to retry.';
  console.error(error);
});
