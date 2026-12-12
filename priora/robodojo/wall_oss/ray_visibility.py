"""Visibility of main-camera rays under synchronous pinhole depth observations."""
import numpy as np

# Roundoff at float32 depth / triangle intersections, in metres of camera Z.
EPS = 1e-6
EMPTY = (np.empty(0, dtype=np.intp), np.empty(0), np.empty(0))


def _cell_crossings(a, b, z0, z1, axis, size):
    """Main-ray depths at all interior source pixel boundaries (no fixed ray step)."""
    c0 = (a[:, axis]*z0 + b[axis]) / (a[:, 2]*z0 + b[2])
    c1 = (a[:, axis]*z1 + b[axis]) / (a[:, 2]*z1 + b[2])
    cells = np.clip(np.floor(np.stack([c0, c1]) + .5).astype(int), 0, size-1)
    count = np.abs(cells[1] - cells[0])
    i = np.repeat(np.arange(len(a)), count)
    offset = np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)
    edge = np.minimum(cells[0], cells[1])[i] + offset + .5
    crossing = (edge*b[2] - b[axis]) / (a[i, axis] - edge*a[i, 2])
    return i, np.clip(crossing, z0[i], z1[i])


def _free_intervals(rays, start, stop, projection, free_depth, near):
    """Intervals that lie between a source camera and its first observed surface."""
    a = rays @ projection[:, :3].T
    b = projection[:, 3]
    h, w = free_depth.shape
    lo, hi = start.copy(), stop.copy()
    # Clip homogeneous lines to the forward depth frustum before projecting.
    for slope, bias in ((a[:, 2], b[2]-near),
                        (a[:, 0]+.5*a[:, 2], b[0]+.5*b[2]),
                        ((w-.5)*a[:, 2]-a[:, 0], (w-.5)*b[2]-b[0]),
                        (a[:, 1]+.5*a[:, 2], b[1]+.5*b[2]),
                        ((h-.5)*a[:, 2]-a[:, 1], (h-.5)*b[2]-b[1])):
        moving = np.abs(slope) > 1e-14
        bound = np.divide(-bias, slope, out=np.zeros_like(lo), where=moving)
        lo = np.where(moving & (slope > 0), np.maximum(lo, bound), lo)
        hi = np.where(moving & (slope < 0), np.minimum(hi, bound), hi)
        if bias < 0:
            hi[~moving] = -np.inf
    ids = np.flatnonzero(hi > lo)
    if not len(ids):
        return EMPTY
    a, lo, hi = a[ids], lo[ids], hi[ids]
    u, uz = _cell_crossings(a, b, lo, hi, 0, w)
    v, vz = _cell_crossings(a, b, lo, hi, 1, h)
    row = np.concatenate([np.arange(len(a)), np.arange(len(a)), u, v])
    z = np.concatenate([lo, hi, uz, vz])
    order = np.lexsort((z, row))
    z, row = z[order], row[order]
    keep = (row[1:] == row[:-1]) & (z[1:] > z[:-1])
    i = row[:-1][keep]
    lo, hi = z[:-1][keep], z[1:][keep]
    mid = a[i]*((lo+hi)/2)[:, None] + b
    uv = np.floor(mid[:, :2]/mid[:, 2, None] + .5).astype(int)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    i, lo, hi, uv = i[inside], lo[inside], hi[inside], uv[inside]
    limit = free_depth[uv[:, 1], uv[:, 0]]
    # The projected pixel stays fixed on this whole interval. Its first
    # return proves free space up to that depth, never behind it.
    slope = a[i, 2]
    moving = np.abs(slope) > 1e-14
    bound = np.divide(limit-b[2], slope, out=np.zeros_like(lo), where=moving)
    lo = np.where(moving & (slope < 0), np.maximum(lo, bound), lo)
    hi = np.where(moving & (slope > 0), np.minimum(hi, bound), hi)
    ok = (limit >= near) & (moving | (b[2] <= limit)) & (hi > lo)
    return ids[i[ok]], lo[ok], hi[ok]


def _solid_intervals(rays, main_pose, solids):
    """Individual entry/exit pairs on closed, outward-oriented removable meshes."""
    import open3d as o3d

    for frame, scene, normals in solids:
        local = np.linalg.solve(frame, main_pose)
        direction = rays @ local[:3, :3].T
        origin = np.broadcast_to(local[:3, 3], direction.shape)
        hits = scene.list_intersections(o3d.core.Tensor(np.c_[origin, direction].astype('f4')), nthreads=2)
        row, z = hits['ray_ids'].numpy(), hits['t_hit'].numpy()
        if len(z) < 2:
            continue
        order = np.lexsort((z, row))
        facing = np.einsum('ij,ij->i', normals[hits['primitive_ids'].numpy()], direction[row])[order]
        row, z = row[order], z[order]
        pair = (row[:-1] == row[1:]) & (facing[:-1] < -1e-8) & (facing[1:] > 1e-8)
        yield row[:-1][pair], z[:-1][pair], z[1:][pair]


def covered_rays(rays, start, stop, main_pose, sources, solids, near):
    """Check the interval union, rejecting any unknown gap larger than roundoff."""
    visible = np.zeros(len(rays), dtype=bool)
    # Bound peak memory for rays that cross hundreds of source pixels.
    for first in range(0, len(rays), 256):
        batch = slice(first, first+256)
        r, lo, hi = rays[batch], start[batch], stop[batch]
        rows = np.arange(len(r))
        intervals = [(rows, lo, lo), (rows, hi, hi)]
        for projection, free_depth in sources:
            intervals.append(_free_intervals(r, lo, hi, projection, free_depth, near))
        if solids:
            intervals.extend(_solid_intervals(r, main_pose, solids))
        row, left, right = (np.concatenate(column) for column in zip(*intervals))
        left = np.maximum(left, lo[row])
        right = np.minimum(right, hi[row])
        keep = right >= left
        row, left, right = row[keep], left[keep], right[keep]
        order = np.lexsort((left, row))
        split = np.flatnonzero(np.diff(row[order])) + 1
        for j, (beg, end) in enumerate(zip(np.r_[0, split], np.r_[split, len(order)])):
            ix = order[beg:end]
            visible[first+j] = np.all(left[ix[1:]] <= np.maximum.accumulate(right[ix[:-1]]) + EPS)
    return visible
