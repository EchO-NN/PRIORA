"""Persistent, content-addressed robot assets shared by episodes on this host."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..io import write_json


def save_robot_geometry(observation, fingertips, remote_urdfs):
    cameras = observation.get('camera_geometry', {}).get('cameras', {})
    sources = {arm: cameras.get(f'cam_{arm}_wrist', {}).get('source')
               for arm in ('left', 'right')}
    if not all(isinstance(s, dict) and s.get('urdf_sha256') for s in sources.values()):
        return None  # Older rigs supplied transforms without asset provenance.

    root = Path(os.environ.get('XDG_DATA_HOME') or Path.home()/'.local/share')/'priora/robot_geometry'
    root.mkdir(parents=True, exist_ok=True)
    models = {}
    remote = None
    for arm, source in sources.items():
        sha = source['urdf_sha256']
        fingers = fingertips[arm]
        if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha) or fingers['urdf_sha256'] != sha:
            raise ValueError(f'{arm}: wrist mount and fingertip URDF identities disagree')
        asset = root/f'{sha}.urdf'
        if not asset.exists() or hashlib.sha256(asset.read_bytes()).hexdigest() != sha:
            try:
                data = Path(source['urdf_path']).read_bytes()
            except (OSError, KeyError):
                data = b''
            if hashlib.sha256(data).hexdigest() != sha:
                if remote is None:
                    remote = remote_urdfs()
                data = remote[arm]
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f'{arm}: simulator URDF bytes disagree with calibration')
            with NamedTemporaryFile(dir=root, delete=False) as stream:
                staged = Path(stream.name)
                try:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.replace(staged, asset)
                finally:
                    staged.unlink(missing_ok=True)
        models[arm] = dict(urdf=asset.name, fingertips=fingers)

    # Only fixed sensor parameters. World poses and scene observations stay in the episode.
    optics = {camera: {k: observation['camera_intrinsics'][camera][k] for k in ('K', 'original_size_wh')}
              for camera in cameras}
    for arm in sources:
        camera = f'cam_{arm}_wrist'
        optics[camera]['T_eef_camera'] = cameras[camera]['T_eef_camera']
    record = dict(version=1, arms=models, optics=optics)
    content = json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    path = root/(hashlib.sha256(content).hexdigest()+'.json')
    try:
        if json.loads(path.read_text()) == record:
            return path
    except (FileNotFoundError, ValueError):
        pass
    write_json(path, record)
    return path
