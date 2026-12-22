'use strict';
const $ = id => document.getElementById(id);
const video = $('video');
const state = {group:'', batch:0, task:'', active:null};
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
    ['Continuous replays',replayCount(rows),'30 fps · Both outcomes']
  ];
  $('metrics').replaceChildren(...cards.map(([label,value,detail])=>{
    const card=el('div');
    card.append(el('span',label),el('b',value),el('small',detail));
    return card;
  }));
  for (const b of $('batches').children) b.setAttribute('aria-pressed',Number(b.dataset.batch)===state.batch);
  $('stamp').textContent=state.batches.filter(x=>!state.batch||x.batch===state.batch).map(x=>x.snapshot.slice(0,16)).sort().at(-1)+' CST';
  state.items = rows.filter(x=>x.video);
  for (const b of $('filters').children) b.querySelector('span').textContent=state.items.filter(x=>!b.dataset.group||x.group===b.dataset.group).length;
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
        state.batch=0;
        clearFilters();
        state.task=a[0].task;
        summary();
        refresh();
        $('watch').scrollIntoView({block:'start'});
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
function clearFilters() {
  $('platform').value=$('outcome').value=$('query').value=state.group=state.task='';
}
function filters() {
  for (const [key,title] of Object.entries({'':'All replays',...state.groups})) {
    const b=el('button',title);
    b.dataset.group=key;
    b.append(el('span'));
    b.onclick=()=>{state.group=key;state.task='';refresh();};
    $('filters').append(b);
    if (key) $('task-group').add(new Option(title,key));
  }
  $('task-group').onchange=comparison;
  for (const robot of [...new Set(state.all.filter(x=>x.video).map(x=>x.robot))].sort()) $('platform').add(new Option(robot,robot));
  $('query').oninput=$('platform').onchange=$('outcome').onchange=()=>{state.task='';refresh();};
  for (const b of $('batches').children) b.onclick=()=>{
    state.batch=Number(b.dataset.batch);
    clearFilters(); summary(); refresh();
  };
}
function refresh() {
  for (const b of $('filters').children) b.setAttribute('aria-pressed',b.dataset.group===state.group && !state.task);
  const words=norm($('query').value).split(' ');
  const items=state.items.filter(x=>{
    const text=norm([x.title,x.id,x.robot,state.groups[x.group],x.prompt].join(' '));
    return (!state.task||state.task===x.task) && (!state.group||state.group===x.group) &&
      (!$('platform').value||$('platform').value===x.robot) &&
      (!$('outcome').value||$('outcome').value===String(x.success)) && words.every(w=>text.includes(w));
  });
  $('list').replaceChildren();
  $('count').textContent=items.length+' of '+state.items.length;
  $('watch').hidden=!items.length;
  $('gallery').classList.toggle('empty',!items.length);
  if (!items.length) {
    video.pause();
    const msg=el('p','No replays match. ');
    const reset=el('button','Clear filters');
    reset.onclick=()=>{clearFilters();refresh();};
    msg.append(reset); $('list').append(msg);return;
  }
  for (const x of items) {
    const b=el('button',null,'entry');
    b.dataset.id=x.id;
    const img=el('img');
    img.alt='';img.loading='lazy';img.src='media/'+x.id+'.jpg?v=cut2';
    const label=el('span');
    const meta=el('small',x.robot+' · Ep. '+x.number);
    meta.append(el('em',outcome(x),x.success?'yes':'no'));
    label.append(el('b',x.title),meta);
    b.append(img,label);
    b.onclick=()=>{select(x);$('watch').scrollIntoView({block:'start'});};
    $('list').append(b);
  }
  if (!items.includes(state.active)) select(items[0], !!state.active);
  highlight();
  const currentRow=$('list').querySelector('[aria-current]');
  if (currentRow) $('list').scrollTop=currentRow.offsetTop-$('list').firstElementChild.offsetTop;
}
function highlight() {
  for (const b of $('list').querySelectorAll('button.entry')) {
    if (b.dataset.id===state.active.id) b.setAttribute('aria-current','true');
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
  state.rate=clip.fps;
  state.frames=clip.frames;
  makeTrace(clip);
  $('error').hidden=true;
  $('screen').style.setProperty('--h',clip.height);
  $('sample').textContent=clip.camera+' · '+clip.fps+' fps · '+clip.frames.toLocaleString('en-US')+' frames';
  const src=clip.host==='pages'?'media/'+clip.file:'https://raw.githubusercontent.com/EchO-NN/PRIORA/main/recordings/robocoliseum/'+clip.file;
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
  const response=await fetch('episodes.json?v=paired2');
  if(!response.ok) throw Error(response.status);
  const catalog=await response.json();
  state.all=catalog.episodes;
  state.groups=catalog.groups;
  state.batches=catalog.batches;
  const id=location.hash.slice(1).split('~')[0];
  controls(); filters(); summary(); comparison();
  $('summary').hidden=$('gallery').hidden=false;
  $('loading').hidden=true;
  const ep=state.items.find(x=>x.id===id);
  if(ep) select(ep);
  else select(state.items.find(x=>x.id==='g2crsbwuji-stack-bowls-3') || state.items[0],false);
  refresh();
  if(ep) $('watch').scrollIntoView({block:'start'});
  if(['tasks','notes','watch','summary','gallery','benchmarks'].includes(id)) $(id).scrollIntoView({block:'start'});
}
init().catch(error=>{
  $('loading').hidden=false;
  $('loading').textContent='Could not load the snapshot. Refresh this page to retry.';
  console.error(error);
});
