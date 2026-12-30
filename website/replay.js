// Shared frame-accurate controls for simulation recordings.
const $ = id => document.getElementById(id);
const video = $('video');
const state = { active: null };
const outcome = a => a.success ? 'Success' : 'Failure';
const score = n => n == null ? '—' : (n*100).toFixed(2);
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

export function initReplay() {
  controls();
  $('watch-view').onchange = setView;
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
export function openReplay(rows,initialId,returnHash) {
  const dialog=$('watch');
  state.returnHash = returnHash || location.hash || '#gallery';
  state.family=rows;
  $('watch-view').value = 'all';
  const x=rows.find(ep => ep.id === initialId) || rows[0];
  const robots=[...new Set(rows.map(y=>y.robot))].sort();
  $('embodiments').replaceChildren();
  $('embodiments').hidden=robots.length===1;
  for(const robot of robots){
    const b=el('button',robot);
    b.onclick=()=>{
      const examples=rows.filter(y=>y.robot===robot);
      pickRobot(examples.find(ep => ep.video && !ep.video.dimPreview) || examples[0]);
    };
    $('embodiments').append(b);
  }
  document.documentElement.classList.add('viewing');
  if (!dialog.open) dialog.showModal();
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
function setView() {
  const clip = state.active.video;
  const view = clip.views ? $('watch-view').value : 'all';
  $('watch-view').hidden = !clip.views;
  $('screen').dataset.view = view;
  $('screen').style.setProperty('--w', view === 'all' ? clip.width || 640 : clip.height);
  $('screen').style.setProperty('--h', clip.height);
  const camera = clip.views ? '' : clip.camera + ' · ';
  $('sample').textContent = camera + clip.fps + ' fps · ' + clip.frames.toLocaleString('en-US') + ' frames';
}
function select(x, link=true) {
  state.active=x;
  const clip=x.video;
  if (link) history.replaceState(null,'','#'+x.id);
  $('robot').textContent=x.benchmark + ' · ' + x.robot;
  $('episode').textContent='Episode '+x.number+' · '+x.category;
  $('title').textContent=x.title;
  $('prompt').textContent=x.prompt;
  $('badge').className=x.success?'yes':'no';
  $('badge').textContent=outcome(x);
  $('rc-calls').textContent=String(x.dispatches);
  $('watch').classList.toggle('paired', state.family.length === 2);
  $('replay-note').hidden = !x.note;
  $('replay-note').textContent = x.note || '';
  $('rc-breakdown').hidden = !x.stages;
  $('rc-attempts').textContent = x.stages ? 'Stage scores · ' + x.attempts + (x.attempts === 1 ? ' attempt' : ' attempts') : '';
  $('rc-stages').replaceChildren(...(x.stages || []).map((s, i) => {
    const line = el('li');
    const name = s.name.replace(/_/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2');
    line.append(el('span', (i+1)+'. '+name), el('b',score(s.score)));
    return line;
  }));
  $('rc-history').hidden = !x.priorOutcomes;
  $('rc-history').textContent = x.priorOutcomes
    ? 'Earlier attempts in order · ' + x.priorOutcomes.join(' → ') : '';
  for (const [i, key] of ['stage', 'weighted'].entries()) {
    $(key + '-label').textContent = x.metrics[i][0];
    $(key).textContent = x.metrics[i][1];
  }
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
  setView();
  const src=x.source;
  $('download').href=src;
  $('seek').max=clip.frames-1;
  video.pause();
  video.poster=x.poster;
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
