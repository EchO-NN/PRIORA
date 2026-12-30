// The publication check restricts this CSV to task slugs, numbers and fixed status codes.
const $ = id => document.getElementById(id);
const reasons = {
  policy_no_motion_after_retry: 'No motion after retry',
  unrecovered_robot_fall: 'Unrecovered fall',
  simulator_particle_sampling_failure: 'Simulator sampling error',
};

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

export async function initBehavior() {
  const response = await fetch(new URL('./assisted-301.csv', import.meta.url));
  if (!response.ok) throw Error(response.status);
  const rows = (await response.text()).trim().split(/\r?\n/).slice(1).map(line => {
    const [slug, , , success, q, source, qSource] = line.split(',');
    const result = success === '1' ? 'success' : source === 'native' ? 'native' : 'review';
    const task = slug.replaceAll('_', ' ');
    return { task: task[0].toUpperCase() + task.slice(1), result, q: q === '' ? null : Number(q), source, qSource };
  });
  const won = rows.filter(r => r.result === 'success').length;
  const scored = rows.filter(r => r.q !== null);
  const mean = scored.reduce((sum, r) => sum + r.q, 0) / scored.length;
  const metrics = [
    ['Task success', (100 * won / rows.length).toFixed(2) + '%'],
    ['Successful tasks', won + ' / ' + rows.length],
    ['Mean final Q', mean.toFixed(4)],
    ['Tasks with a Q score', scored.length + ' / ' + rows.length],
  ];
  $('b1k-metrics').replaceChildren(...metrics.map(([label, value]) => {
    const cell = document.createElement('div');
    cell.append(element('span', label), element('b', value));
    return cell;
  }));

  let expanded = false;
  const limit = 12;
  const toggle = $('b1k-more');
  function draw() {
    const filter = $('b1k-filter').value;
    const query = $('b1k-search').value.toLowerCase().replaceAll('_', ' ').trim();
    const matches = rows.filter(row =>
      row.task.toLowerCase().includes(query) &&
      (filter === 'all' || filter === row.result || (filter === 'failed' && row.result !== 'success') ||
       (filter === 'replay' && row.qSource === 'action_replay') ||
       (filter === 'audit' && row.qSource === 'goal_audit')));
    const visible = expanded ? matches : matches.slice(0, limit);
    $('b1k-count').textContent = matches.length ? 'Showing ' + visible.length + ' of ' + matches.length : 'No matching tasks';
    $('b1k-grid').replaceChildren(...visible.map(row => {
      const card = document.createElement('div');
      card.className = 'b1k-' + row.result;
      const text = reasons[row.source] || (row.result === 'success' ? 'Success' : 'Native failure');
      const score = row.q === null ? 'Q unrecorded' :
        row.qSource === 'goal_audit' ? 'Reviewed Q ' + row.q.toFixed(3) :
        (row.qSource === 'action_replay' ? 'Replay Q ' : 'Q ') + row.q.toFixed(3);
      card.append(element('b', row.task), element('span', text + ' · ' + score));
      return card;
    }));
    toggle.hidden = matches.length <= limit;
    toggle.textContent = expanded ? 'Show fewer tasks' : 'Show all ' + matches.length + ' tasks';
    toggle.setAttribute('aria-expanded', String(expanded));
  }

  toggle.onclick = () => {
    expanded = !expanded;
    draw();
    if (!expanded) $('b1k-search').scrollIntoView({ block: 'center' });
  };
  $('b1k-search').oninput = $('b1k-filter').onchange = () => { expanded = false; draw(); };
  draw();
}
