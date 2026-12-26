"""Render model diagnostics using stored data, from the repository root."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'axes.spines.right':False, 'axes.spines.top':False,'axes.labelcolor':'#111827','text.color':'#111827','axes.edgecolor':'#8594a2','axes.axisbelow':True,'xtick.color':'#253343','ytick.color':'#253343'})
w=Path(__file__).resolve().parent
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def matrix(data,out,labels,raw=False):
    fig,ax=plt.subplots(figsize=(8.25,5.20 if raw else 5.44),layout='constrained')
    if raw: im=ax.imshow(data,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1),aspect='auto')
    else: im=ax.imshow(data,cmap='Blues',vmin=0,vmax=0.65,aspect='auto')
    ax.set_xticks(range(8),labels,rotation=27,ha='right',rotation_mode='anchor')
    ax.set_yticks(range(8),labels if raw else [f'{l} ({n})' for l,n in zip(labels,counts.sum(axis=1))])
    if not raw:
        ax.set_ylabel('Recorded emotion (n)',labelpad=10)
        ax.set_xlabel('Predicted emotion',labelpad=4)
    ax.tick_params(length=0,pad=7)
    for side in ax.spines.values():side.set_visible(False)
    for i in range(8):
        for j in range(8):
            v=data[i,j]
            txt=f'{0 if abs(v)<0.005 else v:.2f}' if raw else str(counts[i,j])
            ax.text(j,i,txt,ha='center',va='center',fontsize=11.3 if raw else 12,color='white' if (abs(v)>.6 if raw else v>.36) else '#15273c',weight='bold' if i==j else 'normal')
    if raw: fig.colorbar(im,ax=ax,shrink=.91,pad=.022,ticks=[-1,-.5,0,.5,1])
    fig.savefig(w/(out+'.png'),dpi=245)
    plt.close(fig)
report=read('runs/limb_audio_20261212/test.json')['test']
counts=np.array(report['confusion_actual_by_predicted'])
labs=[s.title() for s in report['class_order']]
matrix(counts/counts.sum(axis=1,keepdims=True),'confusion',labs)
a=read('audio_emotion_vector_extraction/master_emotion_anchors_raw.json')
v=np.array([a[l] for l in labs])
norms=np.linalg.norm(v,axis=1)
u=v/norms[:,None]
print(norms, (u@u.T)[0,3],(u@u.T)[1,3])
matrix(u@u.T,'anchors',labs,True)
sw=read(w/'audit_swap.json')
keys=['neutral_vs_source_deg','happiness_vs_neutral_deg','sadness_vs_neutral_deg']
groups=['arms','spine_neck_head','legs','all_free']
fig,ax=plt.subplots(figsize=(9.35,4.44),layout='constrained')
x=np.arange(len(groups))
for k,(m,label,c) in enumerate(zip(keys,['Source to Neutral','Neutral to Happiness','Neutral to Sadness'],['#586e82','#b55225','#2075ad'])):
    v=[sw['neutral_sources'][g][m]['mean'] for g in groups]
    print(m,v)
    bars=ax.bar(x+(k-1)*.25,v,width=.225,color=c,label=label)
    ax.bar_label(bars,fmt='%.2f',fontsize=10.2,padding=3)
ax.set_ylim(0,16.75)
ax.set_xlim(-.52,3.52)
ax.set_xticks(x,['Arms','Spine, neck, head','Legs','All 28 joints'])
ax.grid(axis='y',color='#d4dbe1',lw=.65)
ax.set_ylabel('Mean absolute difference (degrees)')
ax.legend(loc='upper right',frameon=False,fontsize=11.2)
fig.savefig(w/'swap.png',dpi=245)
plt.close(fig)
