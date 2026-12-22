// Shared project header, benchmark navigation and featured replays.
(() => {
  const root = document.getElementById('project');
  const coliseum = root.dataset.page === 'coliseum';
  const base = coliseum ? '../' : './';
  const figure = base + 'assets/priora-pipeline.';
  const repo = 'https://github.com/EchO-NN/PRIORA';
  const panels = [
    {
      name: 'RoboDojo', path: base, tasks: 42, dimensions: 5,
      results: 'results', more: 'heatmap', label: 'Heatmap',
      description: 'WALL proposes a two-arm motion. GPT reviews the trajectory and can accept part of it, edit it or write new waypoints.',
    },
    {
      name: 'RoboColiseum II', path: base + 'robocoliseum/', tasks: 50, dimensions: 4,
      results: 'summary', more: 'tasks', label: 'Tasks',
      description: 'GPT-6.3 Astra writes commands directly for the arms, hands and mobile base.',
    },
  ];
  const current = panels[Number(coliseum)];
  const icon = name => `<svg class="icon" aria-hidden="true"><use href="#${name}"/></svg>`;

  root.innerHTML = `
    <svg class="symbols" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <symbol id="github" viewBox="0 0 24 24">
        <path fill="currentColor" stroke="none" d="M12 .7a11.6 11.6 0 0 0-3.66 22.61c.58.1.79-.25.79-.56v-2.18c-3.23.7-3.91-1.37-3.91-1.37-.53-1.34-1.29-1.7-1.29-1.7-1.06-.72.08-.7.08-.7 1.17.08 1.78 1.2 1.78 1.2 1.04 1.78 2.72 1.26 3.39.96.11-.75.41-1.27.74-1.56-2.57-.29-5.28-1.29-5.28-5.74 0-1.27.45-2.3 1.2-3.11-.12-.3-.52-1.48.11-3.07 0 0 .98-.31 3.19 1.19a11 11 0 0 1 5.81 0c2.21-1.5 3.19-1.19 3.19-1.19.63 1.59.23 2.77.11 3.07.74.81 1.19 1.84 1.19 3.11 0 4.46-2.71 5.44-5.29 5.73.42.36.79 1.07.79 2.16v3.2c0 .31.21.67.8.56A11.6 11.6 0 0 0 12 .7Z"/>
      </symbol>
      <symbol id="pr-play" viewBox="0 0 24 24"><path d="M6 4.8a1 1 0 0 1 1.5-.86l12 7.2a1 1 0 0 1 0 1.72l-12 7.2a1 1 0 0 1-1.5-.86Z" fill="currentColor" stroke="none"/></symbol>
      <symbol id="pr-pause" viewBox="0 0 24 24"><path d="M8 5v14m8-14v14" stroke-width="4"/></symbol>
      <symbol id="external" viewBox="0 0 24 24"><path d="M5 19 19 5M6 5h13v13"/></symbol>
      <symbol id="paper" viewBox="0 0 24 24"><path d="M14 2.5H5a1 1 0 0 0-1 1v17a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-12Zm0 0v6h6M8 12h8M8 16h6"/></symbol>
      <symbol id="book" viewBox="0 0 24 24"><path d="M12 6c-3-2-6-2-10-1v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1Zm0 0v14"/></symbol>
      <symbol id="magnifier" viewBox="0 0 24 24"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></symbol>
      <symbol id="pr-expand" viewBox="0 0 24 24"><path d="M14 4h6v6m-6 0 6-6M4 14v6h6m-6 0 6-6"/></symbol>
      <symbol id="down" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></symbol>
      <symbol id="close" viewBox="0 0 24 24"><path d="m6 6 12 12M6 18 18 6"/></symbol>
      <symbol id="diagram" viewBox="0 0 24 24">
        <rect x="8" y="3" width="8" height="6" rx="1.5"/><path d="M12 9v4m-7 2v-2h14v2"/>
        <rect x="2" y="15" width="6" height="6" rx="1.5"/><rect x="16" y="15" width="6" height="6" rx="1.5"/>
      </symbol>
    </svg>
    <header class="mast">
      <div class="wrap pr-bar">
        <a class="brand" href="#overview"><img src="${base}assets/mark.svg" width="30" height="30" alt="">PRIORA</a>
        <nav class="pr-links" aria-label="Page sections">
          <a href="#overview">Overview</a>
          <a href="#benchmarks">Benchmarks</a>
          <a href="#gallery">Replays</a>
          <a href="#${current.results}">Results</a>
          <a href="#${current.more}">${current.label}</a>
        </nav>
        <a class="pr-git" href="${repo}" aria-label="GitHub">${icon('github')}<span>GitHub</span>${icon('external')}</a>
      </div>
    </header>
    <div id="overview">
      <div class="pr-intro">
        <h1><span class="wordmark">PRIORA</span>
          Integrating <em>Multimodal Reasoning</em> and <em>Learned Action Priors</em>
          <span class="pr-subtitle">for Generalist Robot Manipulation</span></h1>
        <p class="authors">Yuanzhe Ni <span>·</span> Zhangzheng Tu <span>·</span> Yao Mu</p>
        <div class="pr-actions">
          <a href="https://arxiv.org/abs/2612.22936">${icon('paper')}Paper</a>
          <a href="${repo}">${icon('github')}Code</a>
          <button id="show-pipeline" aria-expanded="false" aria-controls="pipeline">${icon('diagram')}Pipeline</button>
          <a href="${repo}/blob/main/docs/architecture.md">${icon('book')}Architecture</a>
        </div>
      </div>
      <figure class="wrap" id="pipeline" hidden>
        <a href="${figure}svg?v=2612.22936v1" aria-label="Open full pipeline figure">
          <img src="${figure}png?v=2612.22936v1" width="973" height="508" loading="lazy"
            alt="PRIORA uses visual feedback to review, revise and execute robot actions. The figure shows the optional learned policy.">
        </a>
        <figcaption>PRIORA pipeline <a href="${figure}svg?v=2612.22936v1">Full figure ↗</a></figcaption>
      </figure>
    </div>
    <section class="wrap" id="benchmarks" aria-label="Benchmarks">
      <div class="pr-switch">
        <nav aria-label="Select benchmark">
          ${panels.map(p => `
            <a href="${p === current ? '' : p.path}#benchmarks" ${p === current ? 'aria-current="page"' : ''}>
              ${p.name}<span>${p.tasks} tasks</span>
            </a>`).join('')}
        </nav>
        <button id="preview-toggle" hidden>${icon('pr-pause')}<span>Pause previews · 2×</span></button>
      </div>
      <p class="pr-description">${current.description}</p>
      <div class="reel" role="group" aria-label="Featured ${current.name} episodes"></div>
      <div class="pr-caption">
        <span>${current.tasks} tasks · ${current.dimensions} dimensions <span id="replay-total"></span></span>
        <div>
          <a href="#gallery">All replays ↓</a>
          <a href="#${current.results}">Results ↓</a>
          <a href="#${current.more}">${current.label} ↓</a>
        </div>
      </div>
    </section>`;

  const pipeline = document.getElementById('pipeline');
  const pipelineToggle = document.getElementById('show-pipeline');
  function showPipeline(open) {
    pipeline.hidden = !open;
    pipelineToggle.setAttribute('aria-expanded', String(open));
  }
  pipelineToggle.onclick = () => {
    showPipeline(pipeline.hidden);
    if (!pipeline.hidden) pipeline.scrollIntoView({ block: 'nearest' });
    else if (location.hash === '#pipeline') history.replaceState(null, '', '#overview');
  };
  function followHash() {
    if (location.hash === '#pipeline') showPipeline(true);
  }
  followHash();
  window.addEventListener('hashchange', followHash);

  document.addEventListener('DOMContentLoaded', () => {
    const links = [...root.querySelectorAll('.pr-links a')];
    const sections = links.map(a => document.querySelector(a.hash));
    let active;
    function markSection() {
      const next = links[sections.findLastIndex(s => !s.hidden && s.getBoundingClientRect().top < 125)] || links[0];
      if (active === next) return;
      active?.removeAttribute('aria-current');
      active = next;
      active.setAttribute('aria-current', 'location');
    }
    window.addEventListener('scroll', markSection, { passive: true });
    window.addEventListener('resize', markSection);
    markSection();
  });

  // Keep the visible main-camera stream in sync with motion preferences and the player.
  window.initFeaturedReplays = (clips, total, viewer) => {
    const toggle = document.getElementById('preview-toggle');
    const reel = root.querySelector('.reel');
    document.getElementById('replay-total').textContent = '· ' + total + ' development replays';
    if (!clips.length) {
      reel.hidden = true;
      return;
    }
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const visible = new Set();
    let playing;
    const observer = new IntersectionObserver(entries => {
      for (const e of entries) {
        if (e.intersectionRatio >= 0.25) visible.add(e.target);
        else visible.delete(e.target);
      }
      sync();
    }, { threshold: 0.25 });

    function sync() {
      for (const video of reel.querySelectorAll('video')) {
        if (!visible.has(video) || !playing || document.hidden || viewer.open) {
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
      toggle.querySelector('span').textContent = (value ? 'Pause' : 'Play') + ' previews · 2×';
      toggle.querySelector('use').setAttribute('href', value ? '#pr-pause' : '#pr-play');
      sync();
    }
    for (const clip of clips) {
      const button = document.createElement('button');
      button.className = 'demo';
      button.setAttribute('aria-label', 'Watch ' + clip.name);
      button.innerHTML = `<video muted playsinline loop preload="none" aria-hidden="true"></video>
        <span>${icon('pr-play')}<strong></strong>${icon('pr-expand')}</span>`;
      button.querySelector('strong').textContent = clip.name;
      const video = button.querySelector('video');
      video.poster = clip.poster;
      video.dataset.src = clip.video;
      button.onclick = clip.open;
      reel.append(button);
      observer.observe(video);
    }
    toggle.hidden = false;
    toggle.onclick = () => setPlaying(!playing);
    setPlaying(!reduced.matches && !navigator.connection?.saveData);
    reduced.addEventListener('change', () => { if (reduced.matches) setPlaying(false); });
    document.addEventListener('visibilitychange', sync);
    new MutationObserver(sync).observe(viewer, { attributes: true, attributeFilter: ['open'] });
  };
})();
