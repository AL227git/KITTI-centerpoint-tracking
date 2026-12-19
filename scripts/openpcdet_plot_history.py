#!/usr/bin/env python3
"""Plot epoch_history.csv from the OpenPCDet epoch logging add-on."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

COLORS=['#0284c7','#ea580c','#7c3aed','#16a34a','#64748b']
CLASSES=['car','pedestrian','cyclist']
DIFFICULTIES=['easy','moderate','hard']


def series(rows,key,scale=1):
    x,y=[],[]
    for row in rows:
        try:
            epoch,v=int(row['epoch']),float(row.get(key,''))*scale
        except (ValueError,TypeError,KeyError): continue
        if np.isfinite(v): x.append(epoch); y.append(v)
    return np.array(x),np.array(y)


def plot_lines(rows,fields,title,ylabel,path,scale=1,limits=None):
    fig,ax=plt.subplots(figsize=(9,5.1),layout='constrained')
    count=0
    for key,label in fields:
        x,y=series(rows,key,scale)
        if len(x):
            ax.plot(x,y,'o-',ms=4,lw=1.65,label=label,color=COLORS[count%len(COLORS)]); count+=1
    if count:
        ax.set(title=title,xlabel='Epoch',ylabel=ylabel); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if limits: ax.set_ylim(*limits)
        ax.grid(alpha=.23); ax.legend(frameon=False); fig.savefig(path,dpi=170)
        print(f'Saved {path}')
    plt.close(fig)
    return count>0


def plot_class_ap(rows,metric,out):
    # Latest epoch with available results for this metric; missing bars are not zero.
    keys=[(c,d,f'val_{c}_{metric}_r40_{d}') for c in CLASSES for d in DIFFICULTIES]
    available=[r for r in rows if any(series([r],key)[0].size for _,_,key in keys)]
    if not available:return False
    row=available[-1]; epoch=int(row['epoch']); x=np.arange(3); width=.24
    fig,ax=plt.subplots(figsize=(9,5.4),layout='constrained')
    for j,d in enumerate(DIFFICULTIES):
        values=[]; positions=[]
        for i,c in enumerate(CLASSES):
            _,y=series([row],f'val_{c}_{metric}_r40_{d}')
            if len(y): positions.append(i+(j-1)*width); values.append(y[0])
        bars=ax.bar(positions,values,width,label=d.title(),color=COLORS[j]); ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(x,[c.title() for c in CLASSES]); ax.set_ylim(0,108); ax.set_ylabel('AP40 (%)')
    ax.set_title(f'KITTI {metric.upper()} AP40 · epoch {epoch}'); ax.grid(axis='y',alpha=.2); ax.legend(frameon=False)
    fig.savefig(out,dpi=170);plt.close(fig); print(f'Saved {out}'); return True


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args(); src=a.run_dir/'history/epoch_history.csv'; out=a.output or a.run_dir/'history/plots';out.mkdir(parents=True,exist_ok=True)
    with src.open(newline='',encoding='utf-8') as f: rows=sorted(csv.DictReader(f),key=lambda r:int(r['epoch']))
    made=[]
    def plot(name,fields,title,ylabel,scale=1,limits=None):
        if plot_lines(rows,fields,title,ylabel,out/name,scale,limits):made.append(name)
    plot('training_loss.png',[('train_loss_mean','Mean training loss'),('train_loss_last','Last-batch loss')],'Training loss','Loss')
    if rows:
        comp=[(k,k.removeprefix('tb_').removesuffix('_mean_finite').replace('_',' ')) for k in rows[0] if k.startswith('tb_') and 'loss' in k and k.endswith('_mean_finite') and k not in ('tb_loss_mean_finite','tb_train_loss_mean_finite')]
        plot('loss_components.png',comp,'Logged loss components','Mean finite observed loss')
    plot('learning_rate.png',[(f'lr_{k}',k.title()) for k in ('last','mean','min','max')],'Learning rate schedule','Learning rate')
    plot('epoch_duration.png',[('train_seconds','Training duration')],'Training time per epoch','Minutes',1/60)
    plot('batch_timing.png',[(f'{k}_seconds_mean',k.title()) for k in ('data','forward','batch')],'Batch timing','Seconds')
    plot('training_fps.png',[('train_frames_per_second','Training')],'Training throughput','Frames/second')
    plot('validation_fps.png',[('val_frames_per_second','Validation inference')],'Validation throughput','Frames/second')
    plot('validation_recall.png',[(f'val_recall_{k}',f'IoU {k}') for k in ('0.3','0.5','0.7')],'Validation recall','Recall (%)',100,(0,105))
    plot('validation_predictions.png',[('val_pred_objects_mean','Predicted objects')],'Mean predictions per frame','Objects/frame')
    for metric in ('3d','bev','bbox','aos'):
        fields=[(f'val_{c}_{metric}_r40_moderate',c.title()) for c in CLASSES]
        if metric=='3d':fields.append(('val_map3d_r40_moderate','Mean across classes'))
        plot(f'validation_{metric}_ap40.png',fields,f'Validation {metric.upper()} AP40 Moderate','AP40 (%)',1,(0,105))
        name=f'latest_{metric}_ap40_by_difficulty.png'
        if plot_class_ap(rows,metric,out/name):made.append(name)
    if not made:raise SystemExit('No finite metrics found in history CSV.')
    print(f'{len(made)} plots saved to {out}. Missing metrics were skipped, not replaced with zeros.')

if __name__=='__main__':main()
