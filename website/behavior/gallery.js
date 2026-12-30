import { openReplay } from '../replay.js?v=b1k1';

const labels = {
  base: 'Move base', left: 'Left arm', right: 'Right arm', both: 'Both arms',
  combined: 'Base + upper body', body: 'Upper body', hand: 'Gripper control',
};
const dimensions = ['Both successful', 'One successful', 'Both failed'];

function episode(task, clip, index, manifest) {
  const { fps, width, height, release } = manifest;
  const timeline = clip.motions.map(([frame, kind, mode = 'base', points], i, all) => ({
    frame, kind, mode, points, label: labels[kind], steps: (all[i + 1]?.[0] ?? clip.frames) - frame,
  }));
  return {
    id: 'b1k-' + task.slug.replaceAll('_', '-').toLowerCase() + '-' + (index + 1),
    task: task.slug, number: index + 1, title: task.name, prompt: task.instruction,
    robot: 'R1Pro', benchmark: 'BEHAVIOR-1K', category: 'Assisted grasping',
    success: clip.success, steps: clip.steps, dispatches: timeline.length,
    metrics: [['Task success', task.rate + '%'], ['Task mean Q', task.q.toFixed(4)]],
    note: clip.frames < clip.steps
      ? 'The recording ends ' + ((clip.steps - clip.frames) / fps).toFixed(1) + ' s before the last command. The timeline ends with the footage.'
      : '',
    source: 'https://github.com/EchO-NN/PRIORA/releases/download/' + release + '/' + clip.file,
    poster: 'behavior/media/' + clip.file.replace(/\.mp4$/, '.webp'),
    video: { fps, width, height, camera: 'Head + wrists', views: true, frames: clip.frames, timeline },
  };
}

export async function behaviorGallery(tasks) {
  const response = await fetch(new URL('./replays.json?v=b1k1', import.meta.url));
  if (!response.ok) throw Error(response.status);
  const manifest = await response.json();
  const bySlug = new Map(manifest.tasks.map(group => [group.task, group]));
  for (const task of tasks) {
    const { instruction, clips } = bySlug.get(task.slug);
    task.instruction = instruction;
    task.clips = clips.map((clip, index) => episode(task, clip, index, manifest));
    task.open = () => openReplay(task.clips);
  }
  const demos = ['turning_on_radio', 'attach_a_camera_to_a_tripod', 'clean_a_keyboard'].map(slug => {
    const task = tasks.find(t => t.slug === slug);
    const first = task.clips[0];
    return { name: task.name, video: first.source, poster: first.poster,
      open: () => openReplay(task.clips, first.id, '#benchmarks') };
  });
  return {
    demos, dimensions,
    tasks(matches) {
      return tasks.filter(task => matches(task.name, task.instruction, 'BEHAVIOR-1K R1Pro Assisted')).map(task => ({
        name: task.name, detail: 'R1Pro · Mean Q ' + task.q.toFixed(4),
        count: task.clips.length, poster: task.clips[0].poster, rate: task.rate,
        dimension: dimensions[2 - task.rate / 50],
        rateLabel: 'Mean success rate over both episodes', open: task.open,
      }));
    },
    openEpisode(id) {
      const task = tasks.find(t => t.clips.some(x => x.id === id));
      if (!task) return false;
      openReplay(task.clips, id, '#gallery-behavior');
      return true;
    },
  };
}
