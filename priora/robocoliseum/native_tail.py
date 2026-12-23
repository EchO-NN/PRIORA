"""Select public slots 5..9 before simulation, with upstream scoring and recording.

The libuipc launcher numbers the selected sequence locally (0..4). Keep the
source plan IDs and original material seeds on disk. Newton keeps layout IDs.
The ordinary libuipc schedule also goes here for the local finish protocol.
"""

import json
import os
import sys
from pathlib import Path

import yaml

PUBLIC = list(range(5, 10))


def libuipc_tail(source, saved, cfg, attempt, *, assets_root, slots=None):
    slots = PUBLIC if slots is None else slots
    if slots != PUBLIC and not (len(slots) == 1 and slots[0] in PUBLIC):
        raise ValueError("Expected the public tail or one public tail slot")
    if (
        cfg["benchmark"]["num_instances"] != len(slots)
        or cfg["benchmark"]["num_episode"] != 1
    ):
        raise ValueError("Unexpected requested size")
    # Ask the stock generator for its complete plan. Only selected entries
    # become simulation epochs. No prior completions are asserted or copied.
    path, all_rows = saved(source, attempt, assets_root=assets_root)
    scene = yaml.safe_load(path.read_text())
    entries = scene["libuipc"]["episode_sequence"]
    if len(entries) != 10 or len(all_rows) != 10:
        raise ValueError("Expected ten public entries")
    picked = []
    for local_id, i in enumerate(slots):
        material = entries[i]["material"]["episode_plan"]
        if (
            material["episode_index"],
            all_rows[i]["plan_index"],
            all_rows[i]["instance_id"],
        ) != (i, i, i):
            raise ValueError("Inconsistent material plan")
        picked.append(dict(all_rows[i], instance_id=local_id))
    first = entries[slots[0]]
    scene["libuipc"]["episode_sequence"] = [entries[i] for i in slots]
    scene["libuipc"]["state_recording"] = first["state_recording"]
    scene["generalization"]["material"] = first["material"]
    if "robot_base_pose" in first:
        scene["robot"]["init_base_pose"] = first["robot_base_pose"]
    # The native renderer keys its asset manifest by the YAML stem. Retain
    # the upstream per-attempt UUID even when several tasks boot together.
    target = path.with_name(f"{path.stem}_public_{slots[0]:02}_{slots[-1]:02}.yaml")
    target.write_text(yaml.safe_dump(scene, sort_keys=False))
    (path.parent / "public_instances.json").write_text(json.dumps(slots))
    return target, picked


def select_chef(plans):
    if [p.layout_id for p in plans] != list(range(10)):
        raise ValueError("Unexpected Newton catalog")
    return plans[5:]


def main(backend, task, args):
    # Match the benchmark CLI when launching the native runners directly.
    # Their renderer subprocess must use the same Isaac Sim environment.
    os.environ["GENIESIM_PY_CMD"] = sys.executable
    import geniesim_benchmark as g

    conf = Path(g.__file__).resolve().parent / "config" / (task + ".yaml")
    argv = ["--config", str(conf), *args]
    if backend == "libuipc":
        from geniesim_benchmark.libuipc import config, runner

        expected = os.environ.get("RUA_FINISH_RUNNER")
        if expected and not Path(runner.__file__).samefile(expected):
            raise RuntimeError("Local libuipc finish protocol was not loaded")
        if os.environ.get("RUA_PUBLIC_TAIL") == "0":
            return runner.main(argv)

        source = config.load_config(
            conf, repo_root=runner.make_parser().parse_args(argv).repo_root
        )
        if (
            source["benchmark"]["num_instances"] != 10
            or source["benchmark"]["num_episode"] != 1
        ):
            raise ValueError("Unexpected original schedule")
        original = config.materialize_sequence

        slot = os.environ.get("RUA_PUBLIC_SLOT")
        slots = [int(slot)] if slot else PUBLIC

        def selected(cfg, attempt, *, assets_root):
            return libuipc_tail(
                source, original, cfg, attempt, assets_root=assets_root, slots=slots
            )

        config.materialize_sequence = selected
        try:
            return runner.main(argv)
        finally:
            config.materialize_sequence = original
    if backend == "newton":
        from geniesim_benchmark.newton import instances, runner

        original = instances.prepare_instances

        def selected(*a, **kw):
            return select_chef(original(*a, **kw))

        instances.prepare_instances = selected
        try:
            return runner.main(argv + ["--benchmark.num_instances=10"])
        finally:
            instances.prepare_instances = original
    raise ValueError(backend)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
