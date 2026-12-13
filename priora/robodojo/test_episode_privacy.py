"""Exercise the real workspace paths without a live model or simulator."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from priora.cli import allocate_episode
from .robodojo_server.client import RoboDojoTools
from .skill.episode_isolation import sandbox
from .test_support import Sim, Student, invoke
from .wall_oss.client import WallCodexPolicy


CASE = 'arrange_largest_number__standard__g2__l123'
IDENTITY = dict(case_id=CASE, eval_seed=2, layout_id=123, reset_seed=123)


class FixtureSim(Sim):
    def request(self, op, **args):
        result = super().request(op, **args)
        if op == 'reset':
            assert args['seed'] == 123
            result['metadata'] = dict(evaluation_case=IDENTITY, layout_id=123)
        if op == 'finish_pilot':
            result.update(evaluation_case=IDENTITY, private_field=CASE)
        return result


class LocalTransport:
    def __init__(self, argv, workspace, **kwargs):
        self.process = SimpleNamespace(pid=os.getpid())

    def request(self, method, params, timeout):
        if method == 'thread/start':
            self.start = params
            return dict(model=params['model'], reasoningEffort=params['config']['model_reasoning_effort'],
                        thread=dict(id='offline'))
        return {}

    def notify(self, *args):
        pass

    def close(self):
        pass


def test_fresh_alias_and_exclusive_output(tmp_path):
    paths = [tmp_path/CASE, tmp_path/'batch'/CASE/'attempt_01', tmp_path/'batch'/CASE/'attempt_02']
    runs = [allocate_episode(p, CASE) for p in paths]
    assert len(set(runs)) == len(paths)
    for output, run in zip(paths, runs):
        assert output.resolve() == run and CASE not in str(run)
        assert not Path(os.readlink(output)).is_absolute()
        with pytest.raises(FileExistsError):
            allocate_episode(output, CASE)
        assert output.resolve() == run


def test_public_paths_and_terminal_packet(tmp_path, monkeypatch):
    monkeypatch.delenv('PRIORA_BASE_URL', raising=False)
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    output = tmp_path/CASE/'attempt_01'
    run = allocate_episode(output, CASE)
    controller = run/'controller'
    policy = WallCodexPolicy(controller/'codex_workspace', '/usr/bin/true',
                             transport_factory=LocalTransport)
    tools = RoboDojoTools(controller, 'arrange_largest_number', Student(), seed=123,
                          rpc_factory=FixtureSim, audit_dir=run/'scheduler')
    first = invoke(tools)
    assert Path(first['images'][0]['path']).is_file()
    assert json.loads((output/'controller/run.json').read_text())['evaluation_case'] == IDENTITY
    final = tools.finish('terminal')
    assert 'success' in final and 'evaluation_case' not in final and 'private_field' not in final
    assert json.loads((output/'controller/result.json').read_text())['evaluation_case'] == IDENTITY
    visible = json.dumps([first, final, tools.next_call(), policy.transport.start])
    visible += (policy.agent_workspace/'workspace.json').read_text()
    assert CASE not in visible and 'layout_id' not in visible and 'eval_seed' not in visible
    policy.close()


@pytest.mark.skipif(not shutil.which('bwrap'), reason='Linux bubblewrap required')
def test_visible_mounts(tmp_path, monkeypatch):
    from .skill.workspace import prepare_workspace
    output = tmp_path/CASE/'attempt_01'
    run = allocate_episode(output, CASE)
    controller = run/'controller'
    workspace = controller/'codex_workspace'
    workspace.mkdir()
    agent = prepare_workspace(workspace, Path(__file__).parent/'skill')
    state = tmp_path/'state'
    state.mkdir()
    (run/'layout.json').write_text(CASE)
    (run/'sim').mkdir()
    for name in ('run.json', 'result.json'):
        (run/'scheduler'/name).write_text(CASE)
        assert (output/'controller'/name).read_text() == CASE
    monkeypatch.setenv('PRIORA_BASE_URL', 'http://localhost')
    monkeypatch.setenv('PRIORA_API_KEY', 'unused')
    monkeypatch.setenv('WALL_PRIVATE_CONTROLLER', str(controller))
    monkeypatch.setenv('ROLLOUT_CODEX_STATE_DIR', str(state))
    script = ('test ! -e ../../run.json && test ! -e ../../result.json && '
              'test ! -e ../../../layout.json && test ! -e ../../../sim && '
              'test -r workspace.json && echo ok >scratch/check && pwd && cat /proc/self/mountinfo')
    argv, env = sandbox(['/bin/sh', '-ec', script], workspace, os.environ)
    info = subprocess.check_output(argv, env=env, text=True)
    assert str(agent) in info and CASE not in info
    assert (agent/'scratch/check').read_text().strip() == 'ok'
