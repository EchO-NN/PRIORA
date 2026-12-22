"""Run once in Genie Sim venv to cache robot visuals in URDF link frames (no scene)."""

import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import isaacsim  # noqa: F401 - Kit registers pxr packages
import numpy as np
from geniesim_benchmark.utils.name_utils import ROBOT_CONFIGS, robot_type_mapping
from pxr import Usd, UsdGeom

workspace = Path(os.getenv("RUA_ROOT", Path.cwd())).expanduser().resolve()
dest = Path(os.getenv("RUA_REF", workspace / "ref")).expanduser() / "geometry"
dest.mkdir(parents=True, exist_ok=True)
root = (
    Path(os.environ["RUA_GENIE_ROOT"])
    / "source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg"
)
routes = json.loads(Path(__file__).with_name("routes.json").read_text())
for model in sorted({r["robot"] for r in routes.values()}):
    registration = robot_type_mapping(model)
    cfg = ROBOT_CONFIGS[registration]
    description = registration.replace("90d", "90D").replace("_wbc", "")
    urdf = root / description / (description + ".urdf")
    (dest / description).mkdir(exist_ok=True)
    shutil.copyfile(urdf, dest / description / urdf.name)
    tree = ET.parse(urdf)
    links = {e.attrib["name"] for e in tree.findall("link")}
    meta = {
        k: cfg.get(k, [])
        for k in ["arm_joints", "head_joints", "waist_joints", "gripper_joints"]
    }
    meta.update(urdf=description, registration=registration)
    st = Usd.Stage.Open(
        str(
            Path(os.environ["GENIESIM_ASSETS_SRC"])
            / json.loads((root / (model + ".json")).read_text())["robot"]["robot_usd"]
        )
    )
    cache = UsdGeom.XformCache()
    out = {}
    for prim in st.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        vis = UsdGeom.Imageable(prim)
        if (
            vis.ComputePurpose() not in ("default", "render")
            or vis.ComputeVisibility() == "invisible"
        ):
            continue
        link = prim.GetParent()
        while link and link.GetName() not in links:
            link = link.GetParent()
        if not link:
            continue
        name = link.GetName()
        mesh = UsdGeom.Mesh(prim)
        v = np.asarray(mesh.GetPointsAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        inds = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        if v.size == 0 or counts.size == 0:
            continue
        offset = np.cumsum(counts) - counts
        faces = np.vstack(
            [
                np.stack([inds[k], inds[k + j], inds[k + j + 1]], 1)
                for j in range(1, max(counts) - 1)
                if (k := offset[counts > j + 1]).size
            ]
        )
        rel = np.array(
            cache.GetLocalToWorldTransform(prim)
            * cache.GetLocalToWorldTransform(link).GetInverse()
        ).T
        v = (v @ rel[:3, :3].T + rel[:3, 3]).astype("f4")
        out.setdefault(name, []).append((v, faces))
    packed = {}
    for name, parts in out.items():
        packed["v_" + name] = np.vstack([v for v, f in parts])
        packed["f_" + name] = np.vstack(
            [
                f + o
                for (v, f), o in zip(parts, np.cumsum([0] + [len(v) for v, f in parts]))
            ]
        ).astype("i4")
    print(
        model,
        registration,
        len(out),
        len(links),
        sum(len(v) for k, v in packed.items() if k.startswith("f_")),
        list(out)[:3],
        flush=True,
    )
    np.savez(dest / (model + ".npz"), **packed)
    (dest / (model + ".json")).write_text(json.dumps(meta))
