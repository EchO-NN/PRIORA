"""Localize observable surfaces inside one or two same-step image regions."""
import numpy as np
from scipy.ndimage import label, maximum_filter
from ..grasp_feedback import measured_finger_joints
from ..io import InputError
from .occlusion import _rays, rendered_robot_depth, robot_surfaces

CAMERAS=('cam_high','cam_left_wrist','cam_right_wrist')


def rectangle(obs, camera, box):
    if camera not in CAMERAS or not isinstance(box,list) or len(box)!=4 or any(type(v) is not int for v in box):
        raise InputError('Use a camera name and a native-pixel rectangle [left,top,right,bottom].')
    h,w=obs[camera].shape[:2]
    x0,y0,x1,y1=box
    if not (0<=x0<x1<w and 0<=y0<y1<h):
        raise InputError('Region is empty or outside the native image.')
    return box


def hits(obs, camera, points, box):
    frame=obs[camera+'_T_environment_camera']
    local=(points-frame[:3,3])@frame[:3,:3]
    homogeneous=local@obs[camera+'_intrinsics_K'].T
    uv=homogeneous[:,:2]/np.maximum(local[:,2,None],1e-8)
    x0,y0,x1,y1=box
    inside=(local[:,2]>=.1)&(local[:,2]<=10)&(uv[:,0]>=x0)&(uv[:,0]<=x1)&(uv[:,1]>=y0)&(uv[:,1]<=y1)
    return inside,uv,local[:,2]


def locate(obs, urdfs, episode, tick, camera, box, confirm_camera=None, confirm_box=None):
    rectangle(obs,camera,box)
    if confirm_box:
        rectangle(obs,confirm_camera,confirm_box)
        if confirm_camera==camera:
            raise InputError('Use a different camera for the confirming region.')
    fingers=measured_finger_joints(obs,episode,tick)
    if not all(a in fingers for a in ('left','right')):
        return dict(candidates=[],status='robot_geometry_unavailable')
    surfaces=list(robot_surfaces(urdfs,obs,fingers))
    models={src:rendered_robot_depth(surfaces,obs[src+'_intrinsics_K'],
                obs[src+'_T_environment_camera'],obs[src+'_depth_m'].shape) for src in CAMERAS}
    def consistent(camera,xyz,roi):
        keep,uv,d=hits(obs,camera,xyz,roi)
        ids=np.flatnonzero(keep)
        u,v=np.rint(uv[ids]).astype(int).T
        seen=obs[camera+'_depth_m'][v,u]; robot=models[camera][v,u]
        valid=np.isfinite(seen)&(seen>=.1)&(seen<=10)
        tol=.004+.006*seen
        arm=np.isfinite(robot)&(abs(seen-robot)<=tol)
        keep[ids] &= (~valid) | (abs(d[ids]-seen)<=2*tol) | (arm & (d[ids]>seen+tol))
        return keep,uv,d
    clouds=[]; views=[]; pixels=[]; depths=[]
    for index,src in enumerate(CAMERAS):
        z=obs[src+'_depth_m']; k=obs[src+'_intrinsics_K'];t=obs[src+'_T_environment_camera']
        model=models[src]
        good=np.isfinite(z)&(z>=.1)&(z<=10)&(z+.004+.006*z<model)
        # Other cameras can supply surfaces hidden behind the arm in the reference.
        ray=_rays(z.shape,tuple(k.flatten()))
        xyz=(ray[good]*z[good,None])@t[:3,:3].T+t[:3,3]
        keep,uv,d=consistent(camera,xyz,box)
        if confirm_box:
            keep &= consistent(confirm_camera,xyz,confirm_box)[0]
        clouds.append(xyz[keep]);pixels.append(uv[keep]);depths.append(d[keep])
        views.append(np.full(keep.sum(),index,int))
    xyz,uv,z,source=map(np.concatenate,(clouds,pixels,depths,views))
    if len(z)<4:
        return dict(candidates=[],status='unobserved_region',candidate_count=0)
    # Find depth layers, then spatially disconnected patches in each layer. Keep
    # the representative on a measured surface even for a hole or a thin handle.
    candidates=[]
    x0,y0,x1,y1=box;center=np.array([(x0+x1)/2,(y0+y1)/2])
    order=np.argsort(z,kind='stable')
    for layer in np.split(order,np.flatnonzero(np.diff(z[order])>.015)+1):
        coords=np.rint(uv[layer]).astype(int)-[x0,y0]
        grid=np.zeros((y1-y0+1,x1-x0+1),bool)
        col,row=coords.T
        grid[row,col]=True
        groups,_=label(maximum_filter(grid,size=3),structure=np.ones((3,3)))
        ids=groups[row,col]
        for region in np.unique(ids):
            indices=layer[ids==region]
            if len(np.unique(np.rint(uv[indices]),axis=0))<4:
                continue
            middle=np.median(xyz[indices],axis=0)
            pos=indices[np.argmin(np.linalg.norm(xyz[indices]-middle,axis=1))]
            candidates.append(dict(xyz=xyz[pos].tolist(),pixel=np.rint(uv[pos]).astype(int).tolist(),
                reference_depth_m=float(z[pos]),depth_span_m=float(np.ptp(z[indices])),
                cameras=[CAMERAS[i] for i in np.unique(source[indices])],
                center_distance=float(np.linalg.norm(uv[pos]-center))))
    candidates.sort(key=lambda a:a['center_distance'])
    for item in candidates:
        del item['center_distance']
    count=len(candidates)
    status=('unobserved_region' if count==0 else 'single_surface' if count==1 and candidates[0]['depth_span_m']<=.04 else 'refine_or_select')
    return dict(status=status,candidate_count=count,candidates=[dict(item,id=i+1) for i,item in enumerate(candidates[:8])],
                reference_camera=camera,region=box,step_id=tick)
