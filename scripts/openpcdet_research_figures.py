#!/usr/bin/env python3
"""Reproduce the project's research figures from native OpenPCDet KITTI results.

Uses OpenPCDet native IoU, not the Numba KITTI evaluator. Custom AP101 is a
separate diagnostic, not official KITTI AP_R40. No model retraining.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

PROJECT=Path(__file__).resolve().parents[1]
CLASSES=('Car','Pedestrian','Cyclist')
THRESH={'Car':.70,'Pedestrian':.50,'Cyclist':.50}
COLORS=['#0072B2','#D55E00','#009E73']
BINS={
 'distance':[(0,20,'0-20'),(20,40,'20-40'),(40,60,'40-60'),(60,np.inf,'60+')],
 'points':[(0,6,'0-5'),(6,16,'6-15'),(16,51,'16-50'),(51,np.inf,'51+')],
 'occlusion':[(0,1,'0-0'),(1,2,'1-1'),(2,3,'2-2'),(3,4,'3-3')],
}
LABELS={'distance':['0–20 m','20–40 m','40–60 m','60+ m'], 'points':['0–5\npoints','6–15\npoints','16–50\npoints','51+\npoints'], 'occlusion':['0: None','1: Partial','2: Difficult','3: Unknown']}
TITLES={'distance':'Planar distance to ground-truth object','points':'LiDAR points inside ground-truth box','occlusion':'KITTI ground-truth occlusion level'}


def read_pickle(p):
    with Path(p).open('rb') as f:return pickle.load(f)  # only trusted locally generated files


def sid(v):return str(v).zfill(6)


def frame_map(items, key):
    mapping={sid(key(x)):x for x in items}
    if len(mapping)!=len(items):raise ValueError('Duplicate frame IDs.')
    return mapping


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(rows[0]) if rows else []
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def gt_arrays(info):
    a=info.get('annos')
    if a is None:raise ValueError('Missing labels; use a labeled train or validation split.')
    b=np.asarray(a['gt_boxes_lidar'],dtype=np.float32).reshape(-1,7)
    names=np.asarray(a['name']).astype(str)
    occ=np.asarray(a['occluded'],dtype=int) if 'occluded' in a else np.full(len(names),-1)
    indices=np.asarray(a.get('index',np.r_[np.arange(len(b)),np.full(len(names)-len(b),-1)]),dtype=int)
    keep=np.array([i for i,n in enumerate(names) if n in CLASSES and 0<=indices[i]<len(b)],dtype=int)
    gt=b[indices[keep]]
    valid=np.isfinite(gt).all(axis=1)&(gt[:,3:6]>0).all(axis=1)
    return gt[valid],names[keep][valid],occ[keep][valid]


def pred_arrays(pred):
    b=np.asarray(pred['boxes_lidar'],dtype=np.float32).reshape(-1,7)
    names=np.asarray(pred['name']).astype(str);scores=np.asarray(pred['score'],dtype=float)
    if not len(b)==len(names)==len(scores):raise ValueError('Prediction fields have inconsistent lengths.')
    keep=np.isin(names,CLASSES)&np.isfinite(scores)&np.isfinite(b).all(axis=1)&(b[:,3:6]>0).all(axis=1)
    b,names,scores=b[keep],names[keep],scores[keep]
    order=np.argsort(-scores,kind='stable')
    return b[order],names[order],scores[order]


def get_iou_fn(root,device):
    sys.path.insert(0,str(root))
    import torch
    from pcdet.ops.iou3d_nms import iou3d_nms_utils as iou
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; activate centerpoint-openpcdet or use --iou-device cpu.')
    def compute(a,b):
        if not len(a) or not len(b):return np.zeros((len(a),len(b)),dtype=np.float32)
        ta=torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32));tb=torch.from_numpy(np.ascontiguousarray(b,dtype=np.float32))
        with torch.no_grad():
            if device=='cuda':return iou.boxes_iou3d_gpu(ta.cuda(),tb.cuda()).cpu().numpy()
            # CPU fallback still uses OpenPCDet's rotated BEV IoU kernel.
            planar=iou.boxes_bev_iou_cpu(ta,tb).numpy()
        a_area=a[:,3]*a[:,4];b_area=b[:,3]*b[:,4]
        area=planar*(a_area[:,None]+b_area[None,:])/(1+planar)
        height=np.maximum(0,np.minimum((a[:,2]+a[:,5]/2)[:,None],(b[:,2]+b[:,5]/2)[None,:])-np.maximum((a[:,2]-a[:,5]/2)[:,None],(b[:,2]-b[:,5]/2)[None,:]))
        inter=area*height;union=np.prod(a[:,3:6],axis=1)[:,None]+np.prod(b[:,3:6],axis=1)[None,:]-inter
        return np.clip(inter/np.maximum(union,1e-6),0,1)
    return compute


def raw_points(data,sample):return np.fromfile(data/'training/velodyne'/f'{sample}.bin',dtype=np.float32).reshape(-1,4)


def count_points(points,boxes):
    """Exactly the raw (not camera-FOV-only) point population in each rotated 3D box."""
    counts=[]
    for x,y,z,l,w,h,yaw in boxes:
        # A surrounding axis-aligned square is a conservative prefilter.
        r=np.hypot(l,w)/2;d=points[:,:3]-np.array([x,y,z]);mask=(np.abs(d[:,0])<=r)&(np.abs(d[:,1])<=r)&(np.abs(d[:,2])<=h/2)
        d=d[mask];c,s=np.cos(yaw),np.sin(yaw)
        counts.append(int(((np.abs(c*d[:,0]+s*d[:,1])<=l/2)&(np.abs(-s*d[:,0]+c*d[:,1])<=w/2)).sum()))
    return np.asarray(counts,dtype=int)


def bin_ids(values,dim,legacy=False):
    arr=np.full(len(values),-1,dtype=int)
    bins=BINS[dim]
    if legacy and dim=='points':bins=[(0,5,'0-5'),(6,15,'6-15'),(16,50,'16-50'),(51,np.inf,'51+')]
    for j,(low,high,_) in enumerate(bins):arr[(values>=low)&(values<high)]=j
    return arr


def greedy_match(ious,pnames,gnames,active):
    """Score-ordered matching to best still-unmatched same-class GT."""
    matched={};used=set()
    for pi in active:
        candidates=[j for j in np.flatnonzero(gnames==pnames[pi]) if j not in used]
        if candidates:
            j=candidates[int(np.argmax(ious[pi,candidates]))]
            if ious[pi,j]>=THRESH[pnames[pi]]:
                matched[int(pi)]=int(j);used.add(j)
    return matched


def ap_metrics(records,n):
    if n==0:return dict(AP=None,AP_R40_diagnostic=None,precision=None,recall=None,true_positives=0,false_positives=0,false_negatives=0,ground_truth=0)
    ordered=sorted(records,key=lambda r:-r[0]);tp=np.cumsum([r[1] for r in ordered]);fp=np.cumsum([1-r[1] for r in ordered]);r=tp/n;p=tp/np.maximum(tp+fp,1)
    def ap(grid):return float(np.mean([p[r>=x].max() if np.any(r>=x) else 0. for x in grid]))
    t=int(tp[-1]) if len(tp) else 0;f=int(fp[-1]) if len(fp) else 0
    return dict(AP=ap(np.linspace(0,1,101)),AP_R40_diagnostic=ap(np.arange(1,41)/40),precision=t/(t+f) if t+f else 0.,recall=t/n,true_positives=t,false_positives=f,false_negatives=n-t,ground_truth=n)


def analyze(infos,preds,data,iou_fn,score,legacy=False,progress=True):
    strata=defaultdict(list);ngt=Counter();heading=defaultdict(list);scenes=[]
    for k,(sample,info) in enumerate(infos.items(),1):
        gb,gn,occ=gt_arrays(info);pb,pn,ps=pred_arrays(preds[sample]);ious=iou_fn(pb,gb)
        points=raw_points(data,sample) if len(gb) else np.empty((0,4),dtype=np.float32)
        values={'distance':np.hypot(gb[:,0],gb[:,1]),'points':count_points(points,gb),'occlusion':occ}
        cats={d:bin_ids(v,d,legacy) for d,v in values.items()}
        for c in CLASSES:
            gi=np.flatnonzero(gn==c);pi=np.flatnonzero(pn==c)
            # Legacy diagnostic: assign each prediction to its best GT, duplicates are FP;
            # out-of-stratum matches ignored, unassigned FP appear in every stratum.
            best=np.full(len(pi),-1,dtype=int)
            if len(gi):
                j=np.argmax(ious[np.ix_(pi,gi)],axis=1) if len(pi) else np.array([],dtype=int)
                matches=gi[j];good=ious[pi,matches]>=THRESH[c];best[good]=matches[good]
            for d,cat in cats.items():
                for bi,(_,_,bn) in enumerate(BINS[d]):
                    key=(c,d,bn);ngt[key]+=int((cat[gi]==bi).sum());used=set()
                    for p,g in zip(pi,best):
                        if g<0:strata[key].append((float(ps[p]),0))
                        elif cat[g]!=bi:continue
                        elif g in used:strata[key].append((float(ps[p]),0))
                        else:used.add(g);strata[key].append((float(ps[p]),1))
        hm=greedy_match(ious,pn,gn,np.arange(len(pb)))
        for pi,gi in hm.items():
            error=abs((float(pb[pi,6])-float(gb[gi,6])+np.pi)%(2*np.pi)-np.pi)*180/np.pi
            heading[pn[pi]].append(error)
        active=np.flatnonzero(ps>=score)
        match=greedy_match(ious,pn,gn,active);mg=set(match.values())
        row={'sample_id':sample,'gt':len(gb),'pred':len(active),'matched':len(match),'fp':len(active)-len(match),'fn':len(gb)-len(match)}
        for c in CLASSES:
            gt=int((gn==c).sum());pr=int((pn[active]==c).sum());pairs=[(p,g) for p,g in match.items() if pn[p]==c]
            m=len(pairs);row.update({f'{c}_gt':gt,f'{c}_pred':pr,f'{c}_matched':m,f'{c}_fp':pr-m,f'{c}_fn':gt-m,f'{c}_mean_iou':float(np.mean([ious[p,g] for p,g in pairs])) if m else 0.})
        scenes.append(row)
        if progress and (k%100==0 or k==len(infos)):print(f'Analyzed {k}/{len(infos)} frames',flush=True)
    rows=[]
    for c in CLASSES:
        for d,bins in BINS.items():
            for _,_,bn in bins:
                key=(c,d,bn);rows.append({'class':c,'dimension':d,'bin':bn,'iou_threshold':THRESH[c],**ap_metrics(strata[key],ngt[key])})
    hrows=[]
    for c in (*CLASSES,'Overall'):
        err=np.array(heading[c] if c!='Overall' else [v for cls in CLASSES for v in heading[cls]])
        hrows.append({'class':c,'count':len(err),'mean_error_degrees':float(err.mean()) if len(err) else None,'median_error_degrees':float(np.median(err)) if len(err) else None,**{f'within_{v}_degrees':float((err<=v).mean()) if len(err) else None for v in (5,10,20)}})
    return rows,hrows,scenes


def select_scenes(scenes):
    selected=[];used=set()
    def choose(reason,candidates,key):
        avail=[r for r in candidates if r['sample_id'] not in used]
        if not avail:print(f'No remaining qualifying scene: {reason}');return
        row=max(avail,key=key);used.add(row['sample_id']);selected.append({'reason':reason,**row})
    for c in CLASSES:
        choose(c.lower()+'_example',[r for r in scenes if r[f'{c}_matched']>0],lambda r:(r[f'{c}_matched'],r[f'{c}_matched']/max(1,r[f'{c}_pred']),r[f'{c}_matched']/max(1,r[f'{c}_gt']),r[f'{c}_mean_iou'],-r[f'{c}_fp']))
    choose('most_missed_objects',[r for r in scenes if r['fn']>0],lambda r:(r['fn'],r['gt'],-r['matched']))
    choose('most_false_positives',[r for r in scenes if r['fp']>0],lambda r:(r['fp'],r['pred'],-r['matched']))
    choose('multi_class_scene',[r for r in scenes if sum(r[f'{c}_gt']>0 for c in CLASSES)>=2],lambda r:(sum(r[f'{c}_matched']>0 for c in CLASSES),sum(r[f'{c}_gt']>0 for c in CLASSES),r['matched'],-r['fn']-r['fp']))
    return selected


def savefig(fig,out):
    fig.savefig(out,dpi=200,bbox_inches='tight',facecolor='white');plt.close(fig);print(f'Saved {out}',flush=True)


def grouped_plot(rows,dim,metric,output,legacy,split='val'):
    fig,ax=plt.subplots(figsize=(11,5.7),layout='constrained');x=np.arange(4);width=.25
    for j,c in enumerate(CLASSES):
        vals=[next(r for r in rows if r['class']==c and r['dimension']==dim and r['bin']==b[2]) for b in BINS[dim]]
        pos=[]; heights=[];labels=[]
        for i,r in enumerate(vals):
            if r[metric] is not None:pos.append(i+(j-1)*width);heights.append(r[metric]*100);labels.append(f'{r[metric]*100:.1f}%\nn={r["ground_truth"]}')
        bars=ax.bar(pos,heights,width*.93,label=c,color=COLORS[j]);ax.bar_label(bars,labels=labels,padding=3,fontsize=7)
    label='Custom AP101' if metric=='AP' else 'Recall'
    ax.set_title(f'{label} by {dim} · {split} diagnostics');ax.set_ylabel(label+' (%)');ax.set_xlabel(TITLES[dim]);ax.set_xticks(x,LABELS[dim]);ax.set_ylim(0,125);ax.set_yticks(np.arange(0,101,20));ax.grid(axis='y',alpha=.2);ax.legend(loc='upper center',ncol=3,frameon=False)
    if legacy and dim=='points':ax.set_xlabel(TITLES[dim]+' (legacy upper-exclusive edges)')
    savefig(fig,output)


def heading_plots(rows,out):
    rows=[r for r in rows if r['class'] in CLASSES];x=np.arange(len(rows))
    for filename,keys,labels,scale,title,ylabel in [
        ('heading_error.png',['mean_error_degrees','median_error_degrees'],['Mean','Median'],1,'Directed heading error on matched detections','Absolute error (degrees)'),
        ('heading_accuracy.png',[f'within_{i}_degrees' for i in (5,10,20)],[f'Within {i}°' for i in (5,10,20)],100,'Heading accuracy on matched detections','Matched detections (%)')]:
        fig,ax=plt.subplots(figsize=(9,5.2),layout='constrained');w=.78/len(keys)
        for j,key in enumerate(keys):
            pos=[];v=[]
            for i,r in enumerate(rows):
                if r[key] is not None:pos.append(i+(j-(len(keys)-1)/2)*w);v.append(r[key]*scale)
            bars=ax.bar(pos,v,w*.92,label=labels[j],color=COLORS[j]);ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
        ax.set_xticks(x,[f'{r["class"]}\nn={r["count"]}' for r in rows]);ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2);ax.legend(frameon=False);ax.set_ylim(bottom=0,top=115 if scale==100 else max(1,max([r['mean_error_degrees'] or 0 for r in rows]+[r['median_error_degrees'] or 0 for r in rows]))*1.25);savefig(fig,out/filename)


def dataset_plots(data,out,scope):
    infos=read_pickle(data/f'kitti_infos_{scope}.pkl');counts=Counter();occs=Counter();sizes=[];total=0
    for i in infos:
        a=i['annos'];names=np.asarray(a['name']).astype(str);occ=np.asarray(a.get('occluded',np.full(len(names),-1)))
        for n,o in zip(names,occ):
            if n in CLASSES:counts[n]+=1;occs[(n,int(o))]+=1
        fn=data/'training/velodyne'/f'{sid(i["point_cloud"]["lidar_idx"])}.bin'
        size=fn.stat().st_size
        if size%16:raise ValueError(f'Invalid KITTI point file size: {fn}')
        sizes.append(size//16)
    total=sum(counts.values());label='KITTI labeled training partition (train + val)' if scope=='trainval' else 'KITTI model training split'
    class_rows=[{'class':c,'object_count':counts[c],'percentage':100*counts[c]/total if total else 0,**{f'occlusion_{i}':occs[c,i] for i in range(4)}} for c in CLASSES]
    write_csv(out/'class_distribution.csv',class_rows)
    stats={'scope':scope,'frames':len(infos),'total_lidar_points':int(sum(sizes)),'mean_points_per_frame':float(np.mean(sizes)) if sizes else 0,'median_points_per_frame':float(np.median(sizes)) if sizes else 0,'total_labeled_target_objects':total,'mean_target_objects_per_frame':total/len(infos) if infos else 0}
    write_csv(out/'dataset_statistics.csv',[{'metric':k,'value':v} for k,v in stats.items()]);(out/'dataset_statistics_summary.txt').write_text(label+'\n\n'+'\n'.join(f'{k}: {v}' for k,v in stats.items())+'\n',encoding='utf-8')
    for metric,filename,title,ylabel,fmt in [('object_count','class_imbalance.png','Class distribution','Number of labeled objects','{:,.0f}'),('percentage','class_distribution_percentage.png','Class proportions','Share of target-class labels (%)','{:.2f}%')]:
        fig,ax=plt.subplots(figsize=(8,5.2),layout='constrained');vals=[r[metric] for r in class_rows];bars=ax.bar(CLASSES,vals,color=COLORS);ax.bar_label(bars,labels=[fmt.format(v) for v in vals],padding=3);ax.set_title(f'{title}\n{label}');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2);ax.set_ylim(0,max(1,max(vals))*1.16);savefig(fig,out/filename)


def corners(box):
    x,y,z,l,w,h,yaw=box;local=np.array([[l/2,w/2],[l/2,-w/2],[-l/2,-w/2],[-l/2,w/2],[l/2,w/2]])
    c,s=np.cos(yaw),np.sin(yaw);return local@np.array([[c,s],[-s,c]])+np.array([x,y])


def draw_box(ax,box,color,label,ls='-'):
    p=corners(box);ax.plot(p[:,0],p[:,1],color=color,lw=1.6,ls=ls,zorder=4);ax.plot([box[0],box[0]+box[3]/2*np.cos(box[6])],[box[1],box[1]+box[3]/2*np.sin(box[6])],color=color,lw=1,ls=ls,zorder=4)
    ax.annotate(label,(box[0],box[1]),xytext=(4,4),textcoords='offset points',color=color,fontsize=6.8,fontweight='bold',bbox={'facecolor':'#111827','edgecolor':'none','alpha':.75,'pad':1.2},clip_on=True,zorder=5)


def scene_plot(row,info,pred,data,iou_fn,score,path):
    sample=row['sample_id'];gb,gn,_=gt_arrays(info);pb,pn,ps=pred_arrays(pred);ious=iou_fn(pb,gb);active=np.flatnonzero(ps>=score);match=greedy_match(ious,pn,gn,active);mg=set(match.values());points=raw_points(data,sample)
    points=points[(points[:,0]>=-5)&(points[:,0]<=75)&(np.abs(points[:,1])<=40)]
    if len(points)>120000:points=points[np.random.default_rng(0).choice(len(points),120000,replace=False)]
    fig,ax=plt.subplots(figsize=(12,9),layout='constrained');sc=ax.scatter(points[:,0],points[:,1],c=points[:,3],s=.55,cmap='viridis',vmin=0,vmax=1,alpha=.7,linewidths=0);fig.colorbar(sc,ax=ax,label='LiDAR intensity',shrink=.75)
    for j,b in enumerate(gb):draw_box(ax,b,'#16a34a' if j in mg else '#d97706',('GT ' if j in mg else 'FN ')+gn[j],'--')
    for p in active:draw_box(ax,pb[p],'#0284c7' if p in match else '#dc2626',('TP ' if p in match else 'FP ')+pn[p]+f' {ps[p]:.2f}')
    ax.set(xlim=(-5,75),ylim=(-40,40),xlabel='LiDAR X (m)',ylabel='LiDAR Y (m)',aspect='equal');ax.grid(alpha=.2)
    ax.set_title(f'CenterPoint · {row["reason"].replace("_"," ").title()} · frame {sample}\nGT {len(gb)} | Pred {len(active)} | Matched {len(match)} | FP {len(active)-len(match)} | FN {len(gb)-len(match)} | Score ≥ {score:.2f}')
    ax.legend(handles=[Line2D([0],[0],color=c,ls=ls,lw=2,label=l) for c,ls,l in [('#16a34a','--','Matched ground truth'),('#d97706','--','Missed ground truth (FN)'),('#0284c7','-','Matched prediction (TP)'),('#dc2626','-','Unmatched prediction (FP)')]],loc='upper right',fontsize=8,framealpha=.9)
    savefig(fig,path)


def training_plot(run,out,batch):
    if run is None:return False
    from _openpcdet_research_history import summarize,save
    history=summarize(run,batch,use_tb=True)
    if history:save(run,history)
    # Optional strict KITTI AP40 from completed native evaluation logs only.
    ap_rows=[r for r in history if any(r.get(f'val_{c.lower()}_3d_r40_{d}') is not None for c in CLASSES for d in ('easy','moderate','hard'))]
    if ap_rows:
        latest=ap_rows[-1];fig,ax=plt.subplots(figsize=(9,5.2),layout='constrained');x=np.arange(3)
        for j,d in enumerate(('easy','moderate','hard')):
            pos=[];vals=[]
            for i,c in enumerate(CLASSES):
                v=latest.get(f'val_{c.lower()}_3d_r40_{d}')
                if v is not None:pos.append(i+(j-1)*.24);vals.append(v)
            bars=ax.bar(pos,vals,.22,label=d.title(),color=COLORS[j]);ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
        ax.set_xticks(x,CLASSES);ax.set_ylim(0,112);ax.set_ylabel('3D AP40 (%)');ax.set_title(f'Official KITTI 3D AP40 · epoch {latest["epoch"]}');ax.grid(axis='y',alpha=.2);ax.legend(frameon=False);savefig(fig,out/'official_3d_ap40.png')
    pairs=[(r['epoch'],r['train_loss_mean']) for r in history if r.get('train_loss_mean') is not None and r['train_loss_mean']>0]
    if not pairs:print('No positive complete-epoch training loss available; training_loss.png not fabricated.');return False
    fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained');ax.plot(*zip(*pairs),'o-',ms=3,lw=1.5,color=COLORS[0],label='Mean training loss');ax.set_yscale('log');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.25,which='both');ax.set(xlabel='Epoch',ylabel='Loss (log scale)',title='CenterPoint training loss');ax.legend(frameon=False);savefig(fig,out/'training_loss.png');return True


def infer_all(args,save_path):
    sys.path.insert(0,str(args.openpcdet));old=Path.cwd();os.chdir(args.openpcdet/'tools')
    try:
        import torch
        from torch.utils.data import DataLoader
        from pcdet.config import cfg,cfg_from_yaml_file
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset
        from pcdet.models import build_network,load_data_to_gpu
        from pcdet.utils import common_utils
        cfg_from_yaml_file(str(args.config),cfg);cfg.DATA_CONFIG.DATA_SPLIT['test']=args.split;cfg.DATA_CONFIG.INFO_PATH['test']=[f'kitti_infos_{args.split}.pkl']
        # Same low detection threshold as standard AP experiment; used in diagnostics, not scene cutoff.
        cfg.MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH=args.inference_score
        logger=common_utils.create_logger();ds=KittiDataset(dataset_cfg=cfg.DATA_CONFIG,class_names=cfg.CLASS_NAMES,training=False,root_path=args.data_root,logger=logger)
        loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,collate_fn=ds.collate_batch,pin_memory=True)
        model=build_network(model_cfg=cfg.MODEL,num_class=len(cfg.CLASS_NAMES),dataset=ds)
        if args.trust_checkpoint:os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
        model.load_params_from_file(filename=str(args.ckpt),logger=logger,to_cpu=True);model.cuda().eval();preds=[]
        with torch.no_grad():
            for i,batch in enumerate(loader,1):
                load_data_to_gpu(batch);pd,_=model(batch);preds.extend(ds.generate_prediction_dicts(batch,pd,cfg.CLASS_NAMES))
                if i%50==0 or i==len(loader):print(f'Inference {i}/{len(loader)} batches',flush=True)
        save_path.parent.mkdir(parents=True,exist_ok=True)
        with save_path.open('wb') as f:pickle.dump(preds,f)
        print(f'Native detections cached at {save_path}');return preds
    finally:os.chdir(old)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--openpcdet',type=Path,default=PROJECT/'OpenPCDet');p.add_argument('--data-root',type=Path);p.add_argument('--config',type=Path);p.add_argument('--run-dir',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['val','train'],default='val');p.add_argument('--dataset-scope',choices=['trainval','train'],default='trainval')
    src=p.add_mutually_exclusive_group(required=True);src.add_argument('--predictions',type=Path);src.add_argument('--ckpt',type=Path)
    p.add_argument('--trust-checkpoint',action='store_true');p.add_argument('--batch-size',type=int,default=2);p.add_argument('--workers',type=int,default=4);p.add_argument('--iou-device',choices=['cuda','cpu'],default='cuda');p.add_argument('--scene-score',type=float,default=.20);p.add_argument('--inference-score',type=float,default=.01);p.add_argument('--legacy-point-bins',action='store_true');p.add_argument('--baseline-split',type=Path,default=PROJECT/'results/baseline/validation_indices.pt',help='Verify original fixed validation IDs if present')
    a=p.parse_args()
    if not 0<=a.scene_score<=1 or not 0<=a.inference_score<=1 or a.batch_size<1 or a.workers<0:p.error('Invalid score, batch size or workers.')
    a.openpcdet=a.openpcdet.resolve();a.data_root=(a.data_root or a.openpcdet/'data/kitti_centerpoint_project').resolve();a.config=(a.config or a.openpcdet/'tools/cfgs/kitti_models/centerpoint_kitti_project.yaml').resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    if a.run_dir:a.run_dir=a.run_dir.resolve()
    if a.ckpt:a.ckpt=a.ckpt.resolve()
    if a.predictions:a.predictions=a.predictions.resolve()
    infos=frame_map(read_pickle(a.data_root/f'kitti_infos_{a.split}.pkl'),lambda i:i['point_cloud']['lidar_idx'])
    baseline_match=None
    if a.split=='val' and a.baseline_split.is_file():
        try:
            import torch
            saved=torch.load(a.baseline_split,map_location='cpu',weights_only=True)
            expected={sid(saved['sample_ids'][int(j)]) for j in saved['indices']}
            baseline_match=(expected==set(infos))
            if not baseline_match:print('WARNING: selected validation IDs differ from the original fixed split; old/new metrics are not directly comparable.',file=sys.stderr)
            else:print('Verified: same validation IDs as the original fixed split.')
        except Exception as exc:print(f'WARNING: could not verify original validation split: {exc}',file=sys.stderr)
    raw=read_pickle(a.predictions) if a.predictions else infer_all(a,a.output/'native_predictions.pkl');preds=frame_map(raw,lambda x:x['frame_id'])
    if set(infos)!=set(preds):raise ValueError(f'Prediction frames must exactly match {a.split}: missing {len(set(infos)-set(preds))}, extra {len(set(preds)-set(infos))}.')
    iou_fn=get_iou_fn(a.openpcdet,a.iou_device)
    rows,heading,scenes=analyze(infos,preds,a.data_root,iou_fn,a.scene_score,a.legacy_point_bins)
    write_csv(a.output/'stratified_metrics.csv',rows);write_csv(a.output/'heading_metrics.csv',heading);write_csv(a.output/'frame_metrics.csv',scenes)
    for d in BINS:
        write_csv(a.output/f'recall_by_{d}.csv',[r for r in rows if r['dimension']==d]);grouped_plot(rows,d,'AP',a.output/f'ap_by_{d}.png',a.legacy_point_bins,a.split);grouped_plot(rows,d,'recall',a.output/f'recall_by_{d}.png',a.legacy_point_bins,a.split)
    heading_plots(heading,a.output);dataset_plots(a.data_root,a.output,a.dataset_scope);training=training_plot(a.run_dir,a.output,a.batch_size)
    selected=select_scenes(scenes);out=a.output/'lidar_visualizations';out.mkdir(exist_ok=True);write_csv(out/'selected_samples.csv',selected, ['reason',*scenes[0].keys()] if scenes else ['reason','sample_id'])
    for r in selected:scene_plot(r,infos[r['sample_id']],preds[r['sample_id']],a.data_root,iou_fn,a.scene_score,out/f'{r["reason"]}_{r["sample_id"]}.png')
    descriptions=[f'Analysis split: {a.split} ({len(infos)} frames); dataset population: {a.dataset_scope}.', 'AP figures: custom 101-point interpolated 3D AP with same-class IoU 0.70 Car and 0.50 Pedestrian/Cyclist. Extra AP_R40_diagnostic CSV column uses 40 recall samples but is NOT official KITTI AP40.', 'Recall: TP / ground truth; confidence-ranked predictions. Unmatched predictions are counted in every stratum for comparability with the original project; matches to other strata are ignored.', 'Point bins: '+('legacy upper-exclusive bins omit 5, 15, 50 points.' if a.legacy_point_bins else 'inclusive integer bins 0–5, 6–15, 16–50, 51+, correcting earlier gaps.'),'Heading: absolute directed wrapped yaw difference in degrees for greedy one-to-one matched detections.',f'Scene selection: score ≥ {a.scene_score:.2f}; class-specific 3D IoU; native OpenPCDet postprocessing (no extra NMS); six unique scenes when candidates exist. Training loss is from available native logs; validation loss is not produced by standard evaluation.',f'IoU backend: OpenPCDet {a.iou_device}. Original validation split match: {baseline_match}. The optional official_3d_ap40.png is read from successful native KITTI evaluation logs only; stratified AP is not official.']
    for d in BINS:
        descriptions.extend([f'ap_by_{d}.png: Custom AP101 by {TITLES[d].lower()}. Labels show percent and ground-truth count.',f'recall_by_{d}.png: Recall by {TITLES[d].lower()}. Labels show percent and ground-truth count.'])
    descriptions.extend(['class_imbalance.png: Labeled target-class counts in the indicated dataset population.','class_distribution_percentage.png: Share of target-class labels.','heading_error.png: Mean and median directed yaw error for matched detections.','heading_accuracy.png: Percent of matched detections within 5°, 10°, and 20°.','training_loss.png: Mean training loss per completed epoch when recoverable; no validation loss is fabricated.','lidar_visualizations/selected_samples.csv: Selection reasons and full frame counts from actual matched predictions.'])
    (a.output/'figure_captions.txt').write_text('\n\n'.join(descriptions)+'\n',encoding='utf-8');(a.output/'analysis_settings.json').write_text(json.dumps({'split':a.split,'scene_score':a.scene_score,'dataset_scope':a.dataset_scope,'legacy_point_bins':a.legacy_point_bins,'matches_original_validation_split':baseline_match,'iou_device':a.iou_device,'prediction_source':str(a.predictions or a.output/'native_predictions.pkl'),'checkpoint':str(a.ckpt) if a.ckpt else None,'inference_score':a.inference_score if a.ckpt else None,'training_loss_saved':training},indent=2));print(f'Completed research figures in {a.output}')

if __name__=='__main__':main()
