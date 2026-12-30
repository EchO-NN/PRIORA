import { behaviorGallery } from './gallery.js?v=b1k1';

// One row per task. The publication check validates the CSV format and equal episode counts.
const $ = id => document.getElementById(id);

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

export async function initBehavior() {
  const response = await fetch(new URL('./assisted-task-means.csv', import.meta.url));
  if (!response.ok) throw Error(response.status);
  const tasks = (await response.text()).trim().split(/\r?\n/).slice(1).map(line => {
    const [slug, episodes, rate, q] = line.split(',');
    const task = slug.replaceAll('_', ' ');
    return { slug, name: task[0].toUpperCase() + task.slice(1), episodes: Number(episodes), rate: Number(rate), q: Number(q) };
  });
  const sum = key => tasks.reduce((total, task) => total + task[key], 0);
  const metrics = [
    ['Mean success rate', (sum('rate') / tasks.length).toFixed(2) + '%'],
    ['Mean final Q', (sum('q') / tasks.length).toFixed(4)],
    ['Tasks', tasks.length],
    ['Episodes', sum('episodes')],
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
    const matches = tasks.filter(task => task.name.toLowerCase().includes(query) &&
      (filter === 'all' || task.rate === Number(filter)));
    const visible = expanded ? matches : matches.slice(0, limit);
    $('b1k-count').textContent = matches.length
      ? 'Showing ' + visible.length + ' of ' + matches.length + (matches.length === 1 ? ' task' : ' tasks')
      : 'No matching tasks';
    $('b1k-grid').replaceChildren(...visible.map(task => {
      const card = document.createElement(task.open ? 'button' : 'div');
      if (task.open) {
        card.type = 'button';
        card.setAttribute('aria-label', 'Watch ' + task.name + ' · ' + task.rate + '% success · Mean Q ' + task.q.toFixed(4));
        card.onclick = task.open;
      }
      card.dataset.rate = task.rate;
      card.append(element('b', task.name), element('span', task.rate + '% success · Mean Q ' + task.q.toFixed(4)));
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
  const gallery = await behaviorGallery(tasks);
  draw();
  return gallery;
}
