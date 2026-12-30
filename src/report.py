"""Generate publication-quality plots and a standalone static results explorer."""
import base64, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .simulator import CLASSES

BLUE='#2469b5'; TEAL='#008c85'; ORANGE='#e08233'; DARK='#14263d'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','font.size':10,'axes.labelcolor':DARK,'text.color':DARK,'xtick.color':DARK,'ytick.color':DARK})


def save(fig,path):
    fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='white'); plt.close(fig)


def make_report(root,summary,examples,probs):
    out=root/'results'; win=summary['selected_model']; models=summary['models']; labels=['Healthy','Imbalance','Misalign.','Outer race','Inner race']
    fig,ax=plt.subplots(figsize=(10,4.7)); xs=np.arange(3); width=.23
    for j,(name,score) in enumerate(models.items()):
        vals=[100*score[s]['macro_f1'] for s in ('validation','test','shifted_test')]
        bars=ax.bar(xs+(j-1)*width,vals,width,label=name,color=[BLUE,TEAL,ORANGE][j]); ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(xs,['Validation motors','Held-out motors','Shifted motors']); ax.set_ylim(0,105); ax.set_ylabel('Macro F1 (%)'); ax.set_title('Model comparison on independent motor groups',loc='left'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3,frameon=False); ax.grid(axis='y',alpha=.2); fig.tight_layout(); save(fig,out/'model_comparison.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4.7))
    for ax,s,title in zip(axs,('test','shifted_test'),('Held-out motor test','Shifted-condition test')):
        cm=np.array(models[win][s]['confusion']); norm=cm/cm.sum(1,keepdims=True)
        ax.imshow(norm,cmap='Blues',vmin=0,vmax=1)
        for i in range(5):
            for j in range(5): ax.text(j,i,f'{cm[i,j]}\n{norm[i,j]:.0%}',ha='center',va='center',fontsize=9,color='white' if norm[i,j]>.55 else DARK)
        ax.set_xticks(range(5),labels,rotation=35,ha='right'); ax.set_yticks(range(5),labels); ax.set_xlabel('Predicted condition'); ax.set_ylabel('True condition'); ax.set_title(title)
    fig.suptitle(f'{win}: fault-classification confusion matrices',fontsize=14,fontweight='bold'); fig.tight_layout(); save(fig,out/'confusion_matrices.png')
    fig,axs=plt.subplots(5,2,figsize=(11,10),sharex='col')
    for i,row in enumerate([r for r in examples if r['split']=='test']):
        ax,bx=axs[i]; wave=np.asarray(row['wave']); t=np.asarray(row['time']); k=t<=.25
        ax.plot(t[k]*1000,wave[0,k],color=BLUE,lw=.9); ax.set_ylabel(labels[i]); ax.grid(alpha=.14)
        bx.plot(row['hz'],row['spectrum'],color=TEAL,lw=.9); bx.set_xlim(0,600); bx.grid(alpha=.14)
    axs[0,0].set_title('Radial acceleration (first 250 ms)'); axs[0,1].set_title('FFT magnitude (0–600 Hz)'); axs[-1,0].set_xlabel('Time (ms)'); axs[-1,1].set_xlabel('Frequency (Hz)'); fig.suptitle('Simulated signatures from a held-out motor',fontsize=14,fontweight='bold'); fig.tight_layout(); save(fig,out/'fault_signatures.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5)); ax=axs[0]; imp=summary['feature_importance'][::-1]
    ax.barh([r['feature'] for r in imp],[r['mean'] for r in imp],xerr=[r['std'] for r in imp],color=TEAL,alpha=.9); ax.set_xlabel('Validation macro-F1 decrease'); ax.set_title('Permutation feature importance'); ax.grid(axis='x',alpha=.2)
    ax=axs[1]
    for s,c,label in [('test',BLUE,'Held-out'),('shifted_test',ORANGE,'Shifted')]:
        bins=summary['severity_recall'][s]; ax.plot([r['range'] for r in bins],[100*r['correct'] for r in bins],marker='o',color=c,label=label)
    ax.set_ylim(0,105); ax.set_ylabel('Fault classification accuracy (%)'); ax.set_xlabel('Simulated severity band'); ax.set_title('Sensitivity to fault severity'); ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout(); save(fig,out/'feature_and_severity.png')
    # Build a portable dashboard; embedded PNGs and JSON require no web server or CDN.
    images={p.stem:'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode() for p in out.glob('*.png')}
    data={'summary':summary,'examples':examples,'images':images}
    template=(root/'docs'/'dashboard_template.html').read_text(encoding='utf-8')
    (root/'docs'/'index.html').write_text(template.replace('/*__PROJECT_DATA__*/',json.dumps(data,separators=(',',':')).replace('</','<\\/')),encoding='utf-8')
