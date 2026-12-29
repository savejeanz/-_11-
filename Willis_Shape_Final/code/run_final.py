"""Reproduce the tight shape-recovery experiment, then score the saved predictions."""
from pathlib import Path
import argparse,csv,json,sys,subprocess,tempfile,shutil
import numpy as np
from scipy import ndimage as nd
from skimage.morphology import skeletonize
from nifti_io import load_overlay,read_nifti,save_mask,scaled_intensity
from gap_evaluation import reference_gaps,score_gap
from shape_repair import grow
from run_p1 import make_overlay
ROOT=Path(__file__).resolve().parents[1]

def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def finish(bridges,dest):
    dest.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'data/case_manifest.json').read_text(encoding='utf8'))
    cases=[]; gaps=[]; index=[]; review=[]
    for row in manifest:
        name,ds=row['case'],row['dataset']
        ih,_,_,im=read_nifti(ROOT/row['roi_image'],data=True)
        image=scaled_intensity(ih,im)
        for gr in ('A','B'):
            rel=Path(gr)/ds/(name+'.nii.gz')
            raw,sp,head=load_overlay(ROOT/'data/predictions'/rel)
            pred=raw>0
            prev=load_overlay(bridges/rel)[0]>0
            out=grow(pred,prev,image,sp)
            assert out[prev].all() and prev[pred].all()
            save_mask(dest/'binary/P1'/rel,out,head)
            # Manual reference enters only after the binary result has been saved.
            ref=load_overlay(ROOT/'data/reference_overlays'/rel)[0]
            assert np.array_equal(pred,(ref&1)>0)
            gt=(ref&2)>0
            save_mask(dest/'PCST/P0'/rel,ref,head)
            save_mask(dest/'PCST/P1'/rel,make_overlay(pred,out,gt),head)
            sk=skeletonize(gt,method='lee')
            gs,_=reference_gaps(pred,gt,sk,sp)
            keys=dict(group=gr,dataset=ds,case=name)
            delta=out&~prev; added=out&~pred; outside=int((added&~gt).sum())
            con=0
            for g in gs:
                b=g.box; core=g.missing_core; missing=int(core.sum())
                near=nd.distance_transform_edt(~core,sampling=sp)<=1.25
                _,ind=nd.distance_transform_edt(~sk[b],sampling=sp,return_indices=True)
                target=gt[b]&~pred[b]&near&core[tuple(ind)]
                def stats(m):
                    new=m[b]&~pred[b]; ok=new&gt[b]
                    cover=int(((nd.distance_transform_edt(~ok,sampling=sp)<=.4)&core).sum()) if ok.any() else 0
                    return int(score_gap(g,pred,m,gt)),cover,int((target&new).sum()),int((near&new&~gt[b]).sum())
                link,cov,lum,fp=stats(out); pre,oldcov,oldlum,oldfp=stats(prev)
                con+=link
                gaps.append(dict(**keys,gap=g.detail['gap'],span_mm=g.detail['span_mm'],center=g.detail['center'],connected=link,
                    restored_centerline=cov,missing_centerline=missing,restored_lumen=lum,target_lumen=int(target.sum()),local_outside=fp,
                    prior_connected=pre,prior_centerline=oldcov,prior_lumen=oldlum,prior_outside=oldfp,
                    half=int(link and 2*cov>=missing),full_core=int(link and cov==missing),
                    strict=int(link and cov==missing and 5*lum>=4*target.sum() and fp==0)))
                review.append(dict(**keys,gap=g.detail['gap'],center=g.detail['center'],auto_connected=link,case_outside_voxels=outside,manual_category='',notes=''))
            cases.append(dict(**keys,gaps=len(gs),connected=con,gt_added=int((added&gt).sum()),outside_gt=outside,
                shape_inside=int((delta&gt).sum()),shape_outside=int((delta&~gt).sum())))
            index.append(dict(**keys,gaps=len(gs),connected=con,outside=outside,P0='P0/'+rel.as_posix(),P1='P1/'+rel.as_posix()))
    summary=[]
    for gr in ('A','B','All'):
        cc=[r for r in cases if gr in ('All',r['group'])]
        gg=[r for r in gaps if gr in ('All',r['group'])]
        summary.append(dict(group=gr,records=len(cc),gaps=len(gg),**{k:sum(x[k] for x in gg) for k in ('connected','half','full_core','strict','restored_lumen','target_lumen')},
              **{k:sum(x[k] for x in cc) for k in ('gt_added','outside_gt','shape_inside','shape_outside')},
              changed=sum(bool(x['shape_inside']+x['shape_outside']) for x in cc)))
    for file,rows in [('summary',summary),('cases',cases),('gaps',gaps),('manual_review_template',review),('PCST/case_index',index)]:
        write(dest/(file+'.csv'),rows)
    print(summary[-1],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    dest=ap.parse_args().output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage=Path(tmp)/'bridges'
        subprocess.run([sys.executable,'-B',str(ROOT/'code/run_p1.py'),'all','micro_oblique','--output',str(stage)],check=True)
        finish(stage/'micro_oblique/binary',dest)
