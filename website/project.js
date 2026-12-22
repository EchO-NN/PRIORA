// One project introduction, one method figure and two peers. All links work
// both on GitHub Pages under /PRIORA/ and on a local preview server.
(() => {
  const root = document.getElementById('project');
  const onRC = root.dataset.page === 'coliseum';
  const base = onRC ? '../' : './';
  const panels = [
    { name: 'RoboDojo', path: base, count: 42, dimensions: 5,
      robot: 'WALL + GPT', image: 'media/posters/play_Xylophone--standard--1.jpg',
      results: 'results', more: 'heatmap', label: 'Heatmap' },
    { name: 'RoboColiseum II', path: base + 'robocoliseum/', count: 50, dimensions: 4,
      robot: 'GPT direct control', image: 'robocoliseum/media/g2crsbwuji-stack-bowls-3.jpg?v=cut2',
      results: 'summary', more: 'tasks', label: 'Tasks' }
  ];
  const current = panels[Number(onRC)];
  const href = (p, hash) => (p === current ? '' : p.path) + '#' + hash;
  const active = p => p === current ? 'aria-current="page"' : '';
  const figure = base + 'assets/priora-pipeline.';
  root.innerHTML = `
    <div class="pr-top"><div class="pr-wrap pr-bar">
      <a class="pr-home" href="#overview">PRIORA</a>
      ${panels.map(p => `<a ${active(p)} href="${href(p, 'benchmarks')}">${p.name}</a>`).join('')}
      <a class="pr-git" href="https://github.com/EchO-NN/PRIORA">GitHub ↗</a>
    </div></div>
    <div class="pr-wrap pr-intro" id="overview">
      <div>
        <h1>Integrating <em>Multimodal Reasoning</em> and <em>Learned Action Priors</em> for Generalist Robot Manipulation</h1>
        <p class="pr-authors">Yuanzhe Ni &nbsp;·&nbsp; Zhangzheng Tu &nbsp;·&nbsp; Yao Mu</p>
        <div class="pr-links">
          <a href="https://arxiv.org/abs/2612.22936">Paper ↗</a>
          <a href="https://github.com/EchO-NN/PRIORA">Code ↗</a>
          <a href="https://github.com/EchO-NN/PRIORA/blob/main/docs/architecture.md">Architecture ↗</a>
        </div>
      </div>
      <figure id="pipeline">
        <a href="${figure}svg?v=2612.22936v1" aria-label="Open full pipeline figure">
          <img src="${figure}png?v=2612.22936v1" width="973" height="508" fetchpriority="high" alt="PRIORA uses visual feedback to review, revise and execute robot actions. The figure shows the optional learned policy.">
        </a>
        <figcaption>PRIORA pipeline <a href="${figure}svg?v=2612.22936v1">Full figure ↗</a></figcaption>
      </figure>
    </div>
    <div class="pr-wrap pr-picker" id="benchmarks">
      <h2>Benchmarks</h2>
      <div class="pr-grid">${panels.map(p => `
        <div class="pr-choice" ${active(p)}>
          <a class="pr-cover" href="${href(p,'benchmarks')}">
            <img src="${base+p.image}" alt="" width="156" height="110">
            <div><strong>${p.name}</strong><small>${p.count} tasks · ${p.dimensions} dimensions</small><span>${p.robot}</span></div>
          </a>
          <div class="pr-shortcuts"><a href="${href(p,p.results)}">Results</a><a href="${href(p,'gallery')}">Replays</a><a href="${href(p,p.more)}">${p.label}</a></div>
        </div>`).join('')}</div>
    </div>`;
})();
