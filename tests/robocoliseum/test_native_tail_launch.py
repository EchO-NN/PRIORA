import os
import sys
from types import ModuleType, SimpleNamespace

import yaml

from priora.robocoliseum import native_tail


def test_selected_scenes_keep_unique_renderer_cache_keys(tmp_path):
    entries = [
        {
            "material": {"episode_plan": {"episode_index": i, "derived_seed": i + 32}},
            "state_recording": f"record-{i}",
            "robot_base_pose": [i, 0, 0],
        }
        for i in range(10)
    ]

    def generated(source, attempt, *, assets_root):
        path = attempt / f"scene_sequence_{source}.yaml"
        scene = {
            "libuipc": {"episode_sequence": entries},
            "generalization": {},
            "robot": {},
        }
        path.write_text(yaml.safe_dump(scene))
        return path, [{"plan_index": i, "instance_id": i} for i in range(10)]

    keys = set()
    for token in ["a", "b", "c"]:
        attempt = tmp_path / token
        attempt.mkdir()
        path, rows = native_tail.libuipc_tail(
            token,
            generated,
            {"benchmark": {"num_instances": 5, "num_episode": 1}},
            attempt,
            assets_root=tmp_path,
        )
        keys.add(path.stem)
        scene = yaml.safe_load(path.read_text())
        assert scene["libuipc"]["episode_sequence"] == entries[5:]
        assert scene["robot"]["init_base_pose"] == [5, 0, 0]
        assert [(r["instance_id"], r["plan_index"]) for r in rows] == list(
            enumerate(range(5, 10))
        )
    assert len(keys) == 3


def test_renderer_inherits_runner_interpreter(monkeypatch):
    monkeypatch.setenv("GENIESIM_PY_CMD", "/wrong/python")
    benchmark = ModuleType("geniesim_benchmark")
    benchmark.__file__ = __file__
    backend = ModuleType("geniesim_benchmark.libuipc")
    backend.config = SimpleNamespace(
        load_config=lambda *a, **kw: {
            "benchmark": {"num_instances": 10, "num_episode": 1}
        },
        materialize_sequence=object(),
    )
    backend.runner = SimpleNamespace(
        make_parser=lambda: SimpleNamespace(
            parse_args=lambda args: SimpleNamespace(repo_root=".")
        ),
        main=lambda args: os.environ["GENIESIM_PY_CMD"],
    )
    monkeypatch.setitem(sys.modules, benchmark.__name__, benchmark)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    assert native_tail.main("libuipc", "dummy", []) == sys.executable
