"""Complete one decision image using two or three causal, measured RGB views."""
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation


@lru_cache(maxsize=1)
def _models():
    import torch

    root = Path(os.environ.get('PRIORA_PROPAINTER_ROOT', '~/.cache/priora/ProPainter')).expanduser()
    weights = root / 'weights'
    for name in ('raft-things.pth', 'recurrent_flow_completion.pth', 'ProPainter.pth'):
        if not (weights / name).is_file():
            raise FileNotFoundError(weights / name)
    if not torch.cuda.is_available():
        raise RuntimeError('ProPainter requires CUDA')
    sys.path.insert(0, str(root))
    try:
        from model.modules.flow_comp_raft import RAFT_bi
        from model.propainter import InpaintGenerator
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet
    finally:
        sys.path.remove(str(root))
    return (RAFT_bi(str(weights / 'raft-things.pth'), torch.device('cuda')).eval(),
            RecurrentFlowCompleteNet(str(weights / 'recurrent_flow_completion.pth')).cuda().half().eval(),
            InpaintGenerator(model_path=str(weights / 'ProPainter.pth')).cuda().half().eval())


def complete(frames, holes):
    """Use only the last prediction, preserving all measured pixels bit-for-bit."""
    import torch
    from torch.nn.functional import pad

    if not 2 <= len(frames) == len(holes) <= 3:
        raise ValueError('Expected one or two earlier observations and one current frame')
    if not holes[-1].any():
        return frames[-1].copy()
    raft, flow_model, painter = _models()
    height, width = holes[-1].shape
    rgb = torch.from_numpy(np.stack(frames)).cuda().permute(0, 3, 1, 2).float().div_(255).mul_(2).sub_(1)
    masks = np.stack([binary_dilation(mask, iterations=4) for mask in holes])
    mask = torch.from_numpy(masks).cuda().unsqueeze(1).half()
    padding = (0, -width % 8, 0, -height % 8)
    rgb = pad(rgb, padding, mode='replicate')[None]
    mask = pad(mask, padding, mode='replicate')[None]
    with torch.inference_mode():
        flows = tuple(v.half() for v in raft(rgb, iters=20))
        estimated, _ = flow_model.forward_bidirect_flow(flows, mask)
        flows = flow_model.combine_flow(flows, estimated, mask)
        rgb = rgb.half()
        propagated, unresolved = painter.img_propagation(rgb * (1 - mask), flows, mask, 'nearest')
        updated = rgb * (1 - mask) + propagated.reshape_as(rgb) * mask
        result = painter(updated, flows, mask, unresolved.reshape_as(mask), len(frames))
        last = result.reshape_as(rgb)[0, -1, :, :height, :width]
        pixels = ((last + 1) / 2).permute(1, 2, 0).cpu().numpy()
    return np.where(holes[-1][..., None], (pixels * 255).clip(0, 255).astype(np.uint8), frames[-1])
