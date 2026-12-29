"""MRA-supported local lumen recovery from same-group binary masks."""
import numpy as np
from scipy import ndimage as nd
from nifti_io import NEIGHBORS

def boxat(pts,pad,shape):
    a=np.maximum(0,pts.min(0)-pad)
    b=np.minimum(shape,pts.max(0)+pad+1)
    return tuple(slice(i,j) for i,j in zip(a,b))
def grow(pred,bridge,img,sp):
    out=bridge.copy()
    labels,count=nd.label(bridge & ~pred,NEIGHBORS)
    if not count:return out
    for i,slices in enumerate(nd.find_objects(labels),1):
        pts=np.argwhere(labels[slices]==i)+[s.start for s in slices]
        box=boxat(pts,np.ceil(4.25/sp).astype(int),pred.shape)
        path=labels[box]==i; old=pred[box]; local=img[box]
        d=nd.distance_transform_edt(~path,sampling=sp)
        seg,n=nd.label(old & (d<=3.1),NEIGHBORS)
        touch=old & nd.binary_dilation(path,NEIGHBORS)
        ids=np.unique(seg[touch]);ids=ids[ids>0]
        if len(ids)!=2:continue
        # Estimate local caliber from the narrower side, in mm.
        radii=nd.distance_transform_edt(old,sampling=sp)
        bg=local[(d>1.3)&(d<=2.6)&~bridge[box]]
        if len(bg)<15:continue
        base,q75=np.percentile(bg,[50,75])
        calib=[]; level=[]
        for side in ids:
            arm=(seg==side)&(d<=2.0)
            calib.append(float(np.percentile(radii[arm],88)))
            level.append(float(np.percentile(local[arm],62)-base))
        scale=max(min(level),.45*max(level))
        if scale<=max(1e-6,q75-base) or min(level)<=0:continue
        rel=(local-base)/scale
        smooth=nd.gaussian_filter(rel,np.maximum(.38,.32/sp))
        contrast=rel-nd.gaussian_filter(rel,np.maximum(.9,1.18/sp))
        forbid=nd.binary_dilation((old & ~np.isin(seg,ids)) | ((labels[box]>0)&~path),NEIGHBORS)
        # Respect the original ROI and do not join an unrelated branch.
        grid=np.indices(path.shape)
        border=np.ones_like(old)
        for ax,s in enumerate(box):
            border &= (grid[ax]+s.start>0)&(grid[ax]+s.start<pred.shape[ax]-1)
        threshold,t2,factor=.54,.48,.92
        rad=min(1.45,max(.70,min(calib)+.30*min(sp))*factor)
        ok=(d<=rad)&(rel>=threshold)&(smooth>=t2)&(contrast>.06)&~bridge[box]&~forbid&border
        # Limit tangential expansion; grow only from the accepted bridge.
        fill=nd.binary_propagation(path,structure=NEIGHBORS,mask=path|ok)
        out[box]|=fill
    return out

