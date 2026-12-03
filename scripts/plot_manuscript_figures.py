from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
root = Path(__file__).resolve().parents[1]
p = root / 'results/paper'
out = root / 'build/manuscript_figures'
out.mkdir(parents=True, exist_ok=True)
bi = root / 'results/inputs/provenance/bi.csv'
def read(n):return pd.read_csv(p/(n+'.csv'))
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'axes.labelsize':8,'legend.fontsize':7,'legend.frameon':False,'axes.axisbelow':True})
blue='#12658a';rust='#b34c13';gray='#667685'
arms=[('A2_nearby','Nearby',blue,'o'),('A3_spaced','Spaced',rust,'s')]
def new(ht):return plt.subplots(figsize=(3.35,ht),layout='constrained')
def save(f,key):
 for ext in ['pdf','png']:f.savefig(out/('fig_'+key+'.'+ext),dpi=360)
 plt.close(f)
f,ax=new(2.5);b=pd.read_csv(bi);ax.bar(b.original_index,b.bi,color=np.where(b.deleted,rust,gray));ax.set(xlabel='Original block index',ylabel='Block Influence',xticks=range(0,36,5));g=ax.inset_axes([.32,.35,.65,.58]);s=b.nsmallest(5,'bi');g.scatter(range(5),s.bi,c=[rust]*4+[gray],s=18);g.set_xticks(range(5),s.original_index);g.set_title('Lowest scores by rank',fontsize=7.5);g.tick_params(labelsize=7);g.axvline(3.5,ls=':',color=gray);save(f,'bi')
f,ax=new(1.55);ax.axvspan(20.5,24.5,color='#d9dfe2')
for i,(a,l,c,m) in enumerate(arms):
 x=([17,18,19,20,25,26,27,28] if i==0 else [2,6,10,14,18,26,30,34]);ax.scatter(x,[1-i]*8,s=13,marker=m,color=c)
ax.set(xlim=(-.5,35.5),ylim=(-.55,1.55),yticks=[1,0],yticklabels=['Nearby','Spaced'],xticks=range(0,36,5),xlabel='Original block index');save(f,'placement')
f,ax=new(2.18);d=read('pilot_results')
for a,l,c,m in arms:
 for lr in [.0001,.0003]:
  s=d[(d.arm==a)&(d.lr==lr)];ax.plot(s.step,s.dev_nll,marker=m,ms=4,color=c,ls='--' if lr==.0001 else '-',label=l+' '+str(lr))
ax.set(xticks=[64,256],xlabel='Optimizer update',ylabel='Dev NLL (nats/token)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,columnspacing=.7,handlelength=1.4);save(f,'dev')
f,ax=new(2.18);d=read('training_history')
for a,l,c,m in arms:
 v=d[d.arm==a].groupby('step').train_nll.mean().rolling(16,min_periods=1).mean();ax.plot(v.index,v,color=c,label=l,lw=1.05,ls='-' if m=='o' else '--')
ax.set(xlabel='Optimizer update',ylabel='Train NLL (nats/token)',xticks=[1,64,128,192,256]);ax.legend();save(f,'training')
f,ax=new(2.18);d=read('repair_by_seed')
for i,(a,l,c,m) in enumerate(arms):
 for j,n in enumerate(['wikitext','reserved_c4']):
  v=100*d[(d.arm==a)&(d.dataset==n)].repair_fraction;x=j+(i-.5)*.38;ax.bar(x,v.mean(),width=.35,color=c,alpha=.32,label=l if j==0 else None);ax.scatter(x+np.linspace(-.13,.13,5),v,c=c,s=12,marker=m)
ax.set(ylim=(0,45),xticks=[0,1],xticklabels=['WikiText-2','Reserved C4'],ylabel='NLL damage repaired (%)');ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1));save(f,'repair')
f,ax=new(2.5);d=read('paired_seed_results');r=read('primary_result').iloc[0];z=r.delta
ax.axvspan(-z,z,color='#e7f1ed');ax.axvline(0,lw=.9,c='black')
for q in [-z,z]:ax.axvline(q,c='#31856c',ls='--',lw=.9)
ax.scatter(d.D,range(5),s=21,c=blue);ax.errorbar(r.mean_D,5,xerr=r.mean_D-r.t_ci_low,fmt='D',ms=4,color='black',capsize=3)
ax.set(yticks=range(6),yticklabels=list(d.seed)+['Mean'],ylim=(5.55,-.55),xlim=(-.012,.012),xticks=[-z,0,z],xticklabels=['−0.00995','0','+0.00995'],xlabel='Nearby − Spaced NLL (nats/token)');save(f,'paired_wiki')
f,ax=new(2.23);d=read('training_costs').merge(read('all_loss_scores').query('dataset=="wikitext"'),on=['arm','seed'])
for a,l,c,m in arms:
 s=d[d.arm==a];ax.scatter(s.training_seconds/60,s.nll,c=c,marker=m,label=l,s=24)
ax.set(xlabel='Timed training (min)',ylabel='WikiText-2 NLL (nats/token)');ax.legend(loc='upper left');save(f,'training_cost')
f,axs=plt.subplots(3,1,figsize=(3.35,3.42),layout='constrained');d=read('latency_summary')
for ax,phase,title in zip(axs,['prefill','cached_decode','end_to_end'],['Prefill (ms)','Cached decode (ms)','End to end (ms)']):
 for i,(_,v) in enumerate(d[d.phase==phase].iterrows()):ax.errorbar(v.median_ms,2-i,xerr=[[v.median_ms-v.p25_ms],[v.p75_ms-v.median_ms]],fmt='o',color=[gray,rust,blue][i],ms=4,capsize=2)
 ax.set(yticks=[2,1,0],yticklabels=['Intact','Pruned','Merged'],ylim=(-.5,2.5));ax.set_title(title,fontsize=8,loc='left',pad=1);ax.grid(axis='x',alpha=.2);ax.tick_params(labelsize=7)
save(f,'latency')

