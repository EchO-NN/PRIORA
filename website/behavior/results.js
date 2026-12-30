// The publication check restricts this CSV to task slugs, numbers and fixed status codes.
const $ = id => document.getElementById(id);
const reasons = {
  policy_no_motion_after_retry: 'No motion after retry',
  unrecovered_robot_fall: 'Unrecovered fall',
  simulator_particle_sampling_failure: 'Simulator sampling error',
};
const labels = {
  native: 'Q',
  interrupted_state: 'Saved state Q',
  action_replay: 'Replay Q',
  goal_audit: 'Reviewed Q',
};

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function showMetrics(rows) {
  const won = rows.filter(r => r.result === 'success').length;
  const mean = rows.reduce((sum, r) => sum + r.q, 0) / rows.length;
  const count = source => rows.filter(r => r.qSource === source).length;
  const metrics = [
    ['Episode success', (100 * won / rows.length).toFixed(2) + '%'],
    ['Successful episodes', won + ' / ' + rows.length],
    ['Mean final Q', mean.toFixed(4)],
    ['Episodes scored', rows.length + ' / ' + rows.length],
  ];
  $('b1k-metrics').replaceChildren(...metrics.map(([label, value]) => {
    const cell = document.createElement('div');
    cell.append(element('span', label), element('b', value));
    return cell;
  }));
  const sources = [['native', 'evaluator'], ['interrupted_state', 'saved goal state'],
    ['action_replay', 'action replay'], ['goal_audit', 'local goal review']];
  $('b1k-sources').textContent = 'Final Q by source · ' + sources.filter(([key]) => count(key))
    .map(([key, label]) => label + ' (' + count(key) + ')').join(' · ') +
    '. All ' + (rows.length - count('native')) + ' interrupted episodes count as failures.';
}

export async function initBehavior() {
  const response = await fetch(new URL('./assisted-301-302.csv', import.meta.url));
  if (!response.ok) throw Error(response.status);
  const rows = (await response.text()).trim().split(/\r?\n/).slice(1).map(line => {
    const [slug, instance, , success, q, source, qSource] = line.split(',');
    if (q === '' || !Number.isFinite(Number(q))) throw Error('Missing final Q');
    const result = success === '1' ? 'success' : source === 'native' ? 'native' : 'review';
    const task = slug.replaceAll('_', ' ');
    return { task: task[0].toUpperCase() + task.slice(1), instance, result, q: Number(q), source, qSource };
  });

  let selected = rows;
  let expanded = false;
  const limit = 12;
  const toggle = $('b1k-more');
  function draw() {
    const filter = $('b1k-filter').value;
    const query = $('b1k-search').value.toLowerCase().replaceAll('_', ' ').trim();
    const bySource = { state: 'interrupted_state', replay: 'action_replay', audit: 'goal_audit' };
    const matches = selected.filter(row =>
      row.task.toLowerCase().includes(query) &&
      (filter === 'all' || filter === row.result || (filter === 'failed' && row.result !== 'success') ||
       bySource[filter] === row.qSource));
    const groups = new Map();
    for (const row of matches) {
      if (!groups.has(row.task)) groups.set(row.task, []);
      groups.get(row.task).push(row);
    }
    const visible = [...groups].slice(0, expanded ? groups.size : limit);
    $('b1k-count').textContent = matches.length
      ? 'Showing ' + visible.length + ' of ' + groups.size + ' tasks · ' + matches.length + ' matching episodes'
      : 'No matching tasks';
    $('b1k-grid').replaceChildren(...visible.map(([task, episodes]) => {
      const card = document.createElement('div');
      card.append(element('b', task));
      for (const row of episodes) {
        const text = reasons[row.source] || (row.result === 'success' ? 'Success' : 'Native failure');
        const line = element('span', row.instance + ' · ' + text + ' · ' + labels[row.qSource] + ' ' + row.q.toFixed(4));
        line.className = 'b1k-' + row.result;
        card.append(line);
      }
      return card;
    }));
    toggle.hidden = groups.size <= limit;
    toggle.textContent = expanded ? 'Show fewer tasks' : 'Show all ' + groups.size + ' tasks';
    toggle.setAttribute('aria-expanded', String(expanded));
  }

  for (const button of $('b1k-instances').children) {
    button.onclick = () => {
      const instance = button.dataset.instance;
      selected = instance === '301-302' ? rows : rows.filter(row => row.instance === instance);
      for (const other of $('b1k-instances').children) other.setAttribute('aria-pressed', String(other === button));
      $('b1k-download').href = 'behavior/assisted-' + instance + '.csv';
      showMetrics(selected);
      expanded = false;
      draw();
    };
  }
  toggle.onclick = () => {
    expanded = !expanded;
    draw();
    if (!expanded) $('b1k-search').scrollIntoView({ block: 'center' });
  };
  $('b1k-search').oninput = $('b1k-filter').onchange = () => { expanded = false; draw(); };
  showMetrics(selected);
  draw();
}
