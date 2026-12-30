// Official scores are independent of the local replay dataset.
const $ = id => document.getElementById(id);
const limit = 8;
const cell = (text, tag = 'td') => {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
};

function taskRow(task) {
  const row = document.createElement('tr');
  const name = cell(task.title, 'th');
  name.scope = 'row';
  name.title = task.id;
  name.append(cell(task.dimension, 'small'));
  row.append(name, cell(task.robot), cell(task.total));
  task.stages.forEach((value, i) => {
    const td = cell('');
    if (value === '') {
      td.textContent = '—';
      td.className = 'missing';
    } else {
      const score = Number(value) * 100;
      const chip = cell(Number(score.toFixed(2)).toString(), 'span');
      chip.style.setProperty('--fill', (5 + score * 0.22) + '%');
      td.dataset.stage = 'S' + (i + 1);
      td.title = 'Stage ' + (i + 1) + ' · ' + value + ' / 1';
      td.append(chip);
    }
    row.append(td);
  });
  return row;
}

export async function initTaskScores() {
  const response = await fetch(new URL('./official-tasks.csv', import.meta.url));
  if (!response.ok) throw Error(response.status);
  // The publication check verifies the schema and disallows quoted fields.
  const tasks = (await response.text()).trim().split(/\r?\n/).slice(1).map(line => {
    const [id, dimension, title, robot, , total, ...stages] = line.split(',');
    return { id, dimension, title, robot, total, stages };
  });
  const filter = $('official-dimension');
  const search = $('official-search');
  const sort = $('official-sort');
  const more = $('official-more');
  for (const dimension of new Set(tasks.map(t => t.dimension))) filter.add(new Option(dimension, dimension));

  let expanded = false;
  function render() {
    const query = search.value.trim().toLowerCase();
    const matches = tasks.filter(t => (!filter.value || filter.value === t.dimension)
      && [t.title, t.robot, t.id].some(s => s.toLowerCase().includes(query)));
    if (sort.value === 'az') matches.sort((a, b) => a.title.localeCompare(b.title, 'en'));
    if (sort.value === 'high') matches.sort((a, b) => b.total - a.total);
    if (sort.value === 'low') matches.sort((a, b) => a.total - b.total);
    const visible = expanded ? matches : matches.slice(0, limit);
    $('official-count').textContent = matches.length ? 'Showing ' + visible.length + ' of ' + matches.length + ' tasks. ' : 'No matching tasks. ';
    $('official-table').hidden = !visible.length;
    $('official-table').tBodies[0].replaceChildren(...visible.map(taskRow));
    more.hidden = matches.length <= limit;
    more.setAttribute('aria-expanded', String(expanded));
    more.textContent = expanded ? 'Show fewer tasks' : 'Show all ' + matches.length + ' tasks';
  }

  search.oninput = filter.onchange = sort.onchange = () => { expanded = false; render(); };
  more.onclick = () => {
    expanded = !expanded;
    render();
    if (!expanded) $('official-tasks').scrollIntoView();
  };
  render();
}
