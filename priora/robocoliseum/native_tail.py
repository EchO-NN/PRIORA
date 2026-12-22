"""Select public slots 5..9 before simulation, with upstream scoring and recording.

The libuipc launcher numbers the selected sequence locally (0..4). Keep the
source plan IDs and original material seeds on disk. Newton keeps layout IDs.
This entrypoint is used only for the second Season II development batch.
"""

import json
import os
import sys
from pathlib import Path

import yaml

PUBLIC = list(range(5, 10))


def libuipc_tail(source, saved, cfg, attempt, *, assets_root):
    if cfg["benchmark"]["num_instances"] != 5 or cfg["benchmark"]["num_episode"] != 1:
        raise ValueError("Unexpected requested size")
    # Ask the stock generator for its complete plan. Only selected entries
    # become simulation epochs. No prior completions are asserted or copied.
    path, all_rows = saved(source, attempt, assets_root=assets_root)
    scene = yaml.safe_load(path.read_text())
    entries = scene["libuipc"]["episode_sequence"]
    if len(entries) != 10 or len(all_rows) != 10:
        raise ValueError("Expected ten public entries")
    picked = []
    for i in PUBLIC:
        material = entries[i]["material"]["episode_plan"]
        if (
            material["episode_index"],
            all_rows[i]["plan_index"],
            all_rows[i]["instance_id"],
        ) != (i, i, i):
            raise ValueError("Inconsistent material plan")
        picked.append(dict(all_rows[i], instance_id=i - 5))
    first = entries[5]
    scene["libuipc"]["episode_sequence"] = entries[5:]
    scene["libuipc"]["state_recording"] = first["state_recording"]
    scene["generalization"]["material"] = first["material"]
    if "robot_base_pose" in first:
        scene["robot"]["init_base_pose"] = first["robot_base_pose"]
    # The native renderer keys its asset manifest by the YAML stem. Retain
    # the upstream per-attempt UUID even when several tasks boot together.
    target = path.with_name(f"{path.stem}_public_05_09.yaml")
    target.write_text(yaml.safe_dump(scene, sort_keys=False))
    (path.parent / "public_instances.json").write_text(json.dumps(PUBLIC))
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

        source = config.load_config(
            conf, repo_root=runner.make_parser().parse_args(argv).repo_root
        )
        if (
            source["benchmark"]["num_instances"] != 10
            or source["benchmark"]["num_episode"] != 1
        ):
            raise ValueError("Unexpected original schedule")
        original = config.materialize_sequence

        def selected(cfg, attempt, *, assets_root):
            return libuipc_tail(source, original, cfg, attempt, assets_root=assets_root)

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
