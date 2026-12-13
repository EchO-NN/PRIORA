"""Only color cameras in live episodes. Preview support is for old archives."""
import numpy as np


def main_camera_input():
    return 'rgb'


def depth_range():
    return (0.1, 10.0)


def configure_depth(cfg):
    vision = cfg.eval_cfg.observation.vision
    vision.depth = False
    vision.approximate_depth = False
    vision.intrinsic_matrix = True


def depth_preview(depth, near, far):
    valid = np.isfinite(depth) & (depth > 0)
    clean = np.where(valid, depth, far)
    gray = np.rint(255 * (1 - np.clip((clean-near)/(far-near), 0, 1))).astype(np.uint8)
    visual = np.repeat(gray[..., None], 3, axis=2)
    visual[~valid] = [255, 0, 255]
    return visual
