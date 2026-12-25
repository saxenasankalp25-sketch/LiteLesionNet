import json,numpy as np,torch,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from train import X,y,sp,TE,get
from model import build,lesion_prior
from sklearn.metrics import confusion_matrix,f1_score,precision_recall_fscore_support as prf
INK='#191919';G='#666666';C=['#257de0','#f47230','#00b894','#f2a600','#ee7fac']
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'axes.edgecolor':'#999','axes.linewidth':.6,'xtick.color':G,'ytick.color':G,'axes.labelcolor':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e8e8e8','grid.linewidth':.5,'axes.axisbelow':True,'xtick.major.width':.5,'ytick.major.width':.5})
S=json.load(open('summary.json'));L=json.load(open('lat.json'));RB=json.load(open('robust.json'))
N={'noprior':'LiteLesionNet','base':'Backbone','shuf05':'ShuffleNetV2 ×0.5','mbv3s':'MobileNetV3-S','mbv2':'MobileNetV2'}
OR=['noprior','shuf05','mbv3s','mbv2']
MK=dict(noprior='o',shuf05='s',mbv3s='^',mbv2='D',base='v');CO=dict(noprior=C[0],shuf05=C[1],mbv3s=C[2],mbv2=C[3],base=C[4])
sv=lambda f,n:(f.savefig(f'fig/{n}.png',dpi=300,bbox_inches='tight',pad_inches=.03),plt.close(f))
cls=[str(c) for c in np.load('meta.npz')['cls']]
def short(c):
    a,b=c.split('___');a=a.split('_(')[0].split(',')[0].replace('Pepper','Pepper');b=b.replace('_',' ').strip()
    for p,q in {'Cercospora leaf spot Gray leaf spot':'Gray leaf spot','Spider mites Two-spotted spider mite':'Spider mites','Tomato Yellow Leaf Curl Virus':'Yellow leaf curl','Tomato mosaic virus':'Mosaic virus','Haunglongbing (Citrus greening)':'Huanglongbing','Esca (Black Measles)':'Esca','Leaf blight (Isariopsis Leaf Spot)':'Leaf blight','Northern Leaf Blight':'Northern blight'}.items(): b=b.replace(p,q)
    return a+': '+b.lower()
sh=[short(c) for c in cls]
# samples
rng=np.random.default_rng(3);pick=['Apple: apple scab','Corn: common rust','Grape: black rot','Potato: early blight','Potato: late blight','Tomato: bacterial spot','Tomato: target spot','Tomato: healthy']
f,ax=plt.subplots(2,4,figsize=(3.45,2.05))
for a,p in zip(ax.flat,pick):
    a.imshow(X[rng.choice(TE[y[TE]==sh.index(p)])]);a.axis('off');a.set_title(p.replace(': ','\n'),fontsize=7,pad=2,linespacing=1)
f.subplots_adjust(wspace=.06,hspace=.42);sv(f,'samples')
# curves
f,ax=plt.subplots(1,2,figsize=(3.45,1.75))
for n in OR:
    H=[json.load(open(f'runs/{n}_{s}.json'))['hist'] for s in range(3)]
    for a,k,m in ((ax[0],'vloss',1),(ax[1],'vacc',100)):
        v=np.array([[e[k]*m for e in h] for h in H]);x=np.arange(1,16)
        a.plot(x,v.mean(0),color=CO[n],lw=1.3,marker=MK[n],ms=2.6,label=N[n]);a.fill_between(x,v.min(0),v.max(0),color=CO[n],alpha=.15,lw=0)
ax[0].set_ylabel('Validation loss');ax[1].set_ylabel('Validation accuracy (%)');[a.set_xlabel('Epoch') for a in ax];ax[0].set_ylim(0,4);ax[1].set_ylim(0,100)
f.legend(*ax[0].get_legend_handles_labels(),ncol=2,loc='upper center',bbox_to_anchor=(.5,1.17),frameon=False,fontsize=7.5);f.tight_layout(w_pad=1);sv(f,'curves')
# tradeoff
f,a=plt.subplots(figsize=(3.45,1.95))
for n in OR:
    a.errorbar(L[n]['p']/1e6,S[n]['mean'][0],yerr=S[n]['sd'][0],fmt=MK[n],color=CO[n],ms=6,capsize=2,lw=1)
    a.annotate(f"{N[n]}\n{L[n]['p']/1e6:.2f} M, {S[n]['mean'][0]:.1f}%",(L[n]['p']/1e6,S[n]['mean'][0]),xytext={'mbv3s':(0,26),'mbv2':(2,-27)}.get(n,(8,0)),textcoords='offset points',ha='center' if n[:2]=='mb' else 'left',va='center',fontsize=7.3)
a.set_xscale('log');a.set_xlim(.12,3.6);a.set_xticks([.2,.5,1,2]);a.set_xticklabels(['0.2','0.5','1','2']);a.minorticks_off();a.set_xlabel('Parameters (millions, log scale)');a.set_ylabel('Test accuracy (%)');lo,hi=a.get_ylim();a.set_ylim(82,96);sv(f,'tradeoff')
# confusion (pooled over seeds, row-normalised)
yt=y[TE];Q=[np.load(f'runs/noprior_{s}_logits.npy').argmax(1) for s in range(3)]
M=sum(confusion_matrix(yt,q,labels=range(38)) for q in Q);Mn=M/M.sum(1,keepdims=True)*100
cm=LinearSegmentedColormap.from_list('b',['#ffffff','#b6d5f8','#519ced','#1757ac','#0e3d7e'])
f,a=plt.subplots(figsize=(3.45,3.35));im=a.imshow(Mn,cmap=cm,vmin=0,vmax=100);a.grid(False)
crop=[c.split(':')[0] for c in sh];b=[i for i in range(38) if i==0 or crop[i]!=crop[i-1]]+[38]
for i in b[1:-1]:a.axhline(i-.5,color='#bbb',lw=.35);a.axvline(i-.5,color='#bbb',lw=.35)
mid=[(b[i]+b[i+1]-1)/2 for i in range(len(b)-1)];nm=[crop[i] for i in b[:-1]]
a.set_yticks(mid);a.set_yticklabels(nm,fontsize=5.8);a.set_xticks(mid);a.set_xticklabels(nm,fontsize=5.8,rotation=90);a.tick_params(length=0)
for s in a.spines.values():s.set_visible(True)
a.set_xlabel('Predicted class (grouped by crop)');a.set_ylabel('True class');cb=f.colorbar(im,fraction=.042,pad=.02);cb.set_label('% of true class',fontsize=7.5);cb.ax.tick_params(labelsize=7);sv(f,'confusion')
# worst classes
F=np.array([prf(yt,q,labels=range(38),zero_division=0)[2] for q in Q])*100;mu=F.mean(0);o=np.argsort(mu)[:12]
f,a=plt.subplots(figsize=(3.45,2.25));a.barh(range(12),mu[o],color=C[0],height=.62);a.set_yticks(range(12));a.set_yticklabels([sh[i] for i in o],color=INK);a.invert_yaxis();a.grid(axis='y',visible=False);a.set_xlim(0,108);a.set_xlabel('F1-score (%), mean of three seeds')
for i,j in enumerate(o):a.text(mu[j]+1,i,f'{mu[j]:.1f}',va='center',fontsize=7.3)
sv(f,'worst')
off=Mn.copy();np.fill_diagonal(off,0)
info=dict(top=[(sh[i],sh[j],round(float(off[i,j]),1)) for i,j in sorted(np.ndindex(38,38),key=lambda t:-off[t])[:8]],f1={sh[i]:round(float(mu[i]),1) for i in np.argsort(mu)},n95=int((mu>=95).sum()),n90=int((mu>=90).sum()))
E_=[(a_,q_) for q in Q for a_,q_ in zip(yt,q) if a_!=q_];info['samecrop']=float(np.mean([crop[a_]==crop[q_] for a_,q_ in E_])*100)
info['crop']=[(c_,int(sum(crop[i]==c_ for i in range(38))),int(sum(crop[a_]==c_ for a_ in yt)),float(np.mean([np.mean([a_==q_ for a_,q_ in zip(yt,q) if crop[a_]==c_]) for q in Q])*100),float(mu[[i for i in range(38) if crop[i]==c_]].mean())) for c_ in dict.fromkeys(crop)]
json.dump(info,open('info.json','w'),indent=1,ensure_ascii=False);print(json.dumps(info,ensure_ascii=False))
# robustness
f,ax=plt.subplots(1,3,figsize=(3.5,1.7),sharey=True)
for a,(c,l) in zip(ax,RB['levels'].items()):
    for n in OR+['base']:
        v=np.array(RB[n][c]);a.errorbar(l,v[:,0],yerr=v[:,1],color=CO[n],marker=MK[n],ms=2.6,lw=1,capsize=1,elinewidth=.7,label=N[n])
    a.set_xlabel(c,fontsize=7.5);a.set_xticks([l[0],l[2],l[3]] if 'noise' in c else l);a.tick_params(labelsize=6.8)
    if 'Bright' in c:a.invert_xaxis()
ax[0].set_ylabel('Accuracy (%)');ax[0].set_ylim(0,100);f.legend(*ax[0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.5,1.17),frameon=False,fontsize=7.2,columnspacing=1);f.tight_layout(w_pad=.4);sv(f,'robust')
# attention
m=build('noprior');m.load_state_dict(torch.load('runs/noprior_0.pt'));m.eval()
P=['Apple: black rot','Grape: esca','Potato: late blight','Tomato: early blight','Corn: northern blight'];q0=Q[0];rng=np.random.default_rng(1)
f,ax=plt.subplots(3,5,figsize=(3.45,2.3))
for j,p in enumerate(P):
    i=rng.choice(TE[yt==sh.index(p)]);x=get(np.array([i]));pr=None
    with torch.no_grad():o_,A=m(x,ret=True)
    A=A[0,0];im=X[i];ax[0,j].imshow(im);
    up=torch.nn.functional.interpolate(A[None,None],size=96,mode='bicubic')[0,0].numpy()
    ax[1,j].imshow(im);ax[1,j].imshow(up,cmap='inferno',alpha=.6)
    ax[2,j].imshow(im,alpha=.55);k=A.flatten().topk(48).indices.numpy();ax[2,j].scatter(k%12*8+3.5,k//12*8+3.5,s=2.2,c='#d0006f',lw=0)
    ax[0,j].set_title(p.replace(': ','\n'),fontsize=6.8,pad=2,linespacing=1);print(p,sh[int(o_.argmax())],round(float(A.min()),2),round(float(A.max()),2))
for i,t in enumerate(['Input','Attention','Nodes']):
    for j in range(5):ax[i,j].set_xticks([]);ax[i,j].set_yticks([]);ax[i,j].grid(False);[s.set_visible(False) for s in ax[i,j].spines.values()]
    ax[i,0].set_ylabel(t,fontsize=7.5)
f.subplots_adjust(wspace=.05,hspace=.05);sv(f,'attention')
