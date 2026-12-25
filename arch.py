import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8.5})
fig,ax=plt.subplots(figsize=(7.1,2.3));ax.set_xlim(0,142);ax.set_ylim(0,45);ax.axis('off')
B='#cde2fb';BE='#2a78d6';O='#fbdccd';OE='#c9531f';G='#cdeee0';GE='#12805c';N='#f1f0ec';NE='#6b6a64'
def box(x,y,w,h,t,f,e,fs=8,b=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1',fc=f,ec=e,lw=.9))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,weight='bold' if b else 'normal',linespacing=1.15)
def arr(p,q,c='#333',ls='-'): ax.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',lw=.9,color=c,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=8))
y=31;h=12
xs=[(0,13,'Input\n96×96×3',N,NE),(17,13,'Stem\n48×48×16',B,BE),(34,15,'Stage 1\n2 × IR-ECA\n24×24×24',B,BE),(53,15,'Stage 2\n3 × IR-ECA\n12×12×40',B,BE),(72,15,'LAM\nF · (1 + A)\n12×12×40',O,OE),(90,18,'Stage 3, conv\n2 × IR-ECA\n6×6×192',B,BE),(112,9,'GAP\n192',N,NE),(125,17,'Concat +\nclassifier\n38 classes',N,NE)]
for x,w,t,f,e in xs: box(x,y,w,h,t,f,e)
for a,b in zip(xs,xs[1:]): arr((a[0]+a[1],y+h/2),(b[0],y+h/2))
# graph branch
gx=[(34,24,'2 × max-relative\ngraph conv, d = 96'),(64,20,'kNN graph\nk = 6'),(90,22,'Top-24 nodes\nranked by A')]
ax.add_patch(FancyBboxPatch((9,3),108,20,boxstyle='round,pad=0,rounding_size=1.2',fc='#f4fbf8',ec=GE,lw=.8,ls='--'))
ax.text(11,20,'Lesion-guided graph reasoning (LGR)',color='#0b5a40',fontsize=8,weight='bold',va='center')
gx=[(12,22,'Select top-48\nnodes by A'),(40,20,'kNN graph\nk = 6'),(66,24,'2 × max-relative\ngraph conv, d = 96'),(95,20,'A-weighted +\nmax pool, 192')]
for x,w,t in gx: box(x,5.5,w,10.5,t,G,GE)
for a,b in zip(gx,gx[1:]): arr((a[0]+a[1],10.7),(b[0],10.7),GE)
ax.plot([79.5,79.5],[31,26],color=GE,lw=.9);ax.plot([79.5,5],[26,26],color=GE,lw=.9);ax.plot([5,5],[26,10.7],color=GE,lw=.9);arr((5,10.7),(12,10.7),GE)
ax.text(42,28,'refined features and attention map A',color='#0b5a40',fontsize=7,ha='center',va='center')
ax.plot([115,133.5],[10.7,10.7],color=GE,lw=.9);arr((133.5,10.7),(133.5,31),GE)
fig.savefig('fig/arch.png',dpi=300,bbox_inches='tight',pad_inches=.02)
