"""Build a local manifest and robot-only geometry from a BEHAVIOR installation."""

import csv
import json
import re
import shutil
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R


def goal(text):
    # Keep the literal public goal (including quantifiers), never the initial world.
    text = text[text.index("(:goal") :]
    depth = 0
    for i, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            return " ".join(text[: i + 1].split())
    raise ValueError("Incomplete BDDL goal")


def manifest(source, assets, first=0, count=5, select=None):
    if first < 0 or count < 1 or first + count > 20:
        raise ValueError("Public instance indices range from 0 to 19")
    descriptions = json.loads((source / "docs/challenge/task_data.json").read_text())
    catalog = {r["id"]: r for r in descriptions["tasks"]}
    path = assets / "2026-challenge-task-instances/metadata/B100_task_misc.csv"
    with path.open(newline="") as fp:
        ids = {int(r["Task ID"]): r["Task"] for r in csv.DictReader(fp)}
    if set(ids) != set(range(100)) or len(set(ids.values())) != 100:
        raise ValueError("Expected the 2026 B100 task catalog")
    if select and set(select) - set(ids.values()):
        raise ValueError(
            f"Unknown task names: {sorted(set(select) - set(ids.values()))}"
        )
    rows = []
    for k, task in sorted(ids.items()):
        if select and task not in select:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ValueError(task)
        desc = catalog[task]
        bddl = source / "bddl3/bddl/activity_definitions" / task / "problem0.bddl"
        instruction = (
            (desc.get("instruction") or desc["name"])
            + "\nOfficial BDDL goal: "
            + goal(bddl.read_text())
        )
        rows.append((k, task, instruction))
    return [
        dict(
            uid=f"{k:03}-{i}",
            task=task,
            index=i,
            instance=301 + i,
            instruction=instruction,
        )
        for i in range(first, first + count)
        for k, task, instruction in rows
    ]


def geometry(assets, dest):
    import trimesh

    urdf = assets / "omnigibson-robot-assets/models/r1pro/urdf"
    dest.mkdir()
    shutil.copyfile(urdf / "r1pro.urdf", dest / "r1pro.urdf")
    out = {}
    for link in ET.parse(dest / "r1pro.urdf").findall("link"):
        name = link.get("name")
        if not name.startswith(
            ("left_arm", "right_arm", "left_gripper", "right_gripper", "torso")
        ):
            continue
        meshes = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            m = trimesh.load(urdf / mesh.get("filename"), force="mesh", process=False)
            m.apply_scale(np.fromstring(mesh.get("scale", "1 1 1"), sep=" "))
            origin = visual.find("origin")
            if origin is not None:
                t = np.eye(4)
                t[:3, :3] = R.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
                t[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                m.apply_transform(t)
            meshes.append(m)
        if meshes:
            m = trimesh.util.concatenate(meshes)
            out[name + "_v"] = np.asarray(m.vertices, dtype=np.float32)
            out[name + "_f"] = np.asarray(m.faces, dtype=np.int32)
    if not out:
        raise ValueError("Missing R1Pro visual meshes")
    np.savez(dest / "mesh.npz", **out)


def prepare(root, source, assets, **selection):
    tasks = manifest(source, assets, **selection)
    if root.exists():
        raise FileExistsError(
            f"Choose a new output directory or resume with run: {root}"
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        data = Path(tmp) / "prepared"
        data.mkdir(mode=0o700)
        geometry(assets, data / "geometry")
        (data / "manifest.json").write_text(json.dumps(tasks, indent=2))
        (data / "paths.json").write_text(
            json.dumps(dict(source=str(source), assets=str(assets)))
        )
        data.rename(root)
    return tasks
