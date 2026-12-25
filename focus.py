import numpy as np,torch,cv2,os,json
from train import X,y,TE,get
from model import build
torch.set_num_threads(2)
D=np.load('meta.npz');cls=D['cls'];f=D['f'];R='/home/claude/data/pv/raw/segmented/'
rng=np.random.default_rng(5);sub=np.sort(np.concatenate([rng.permutation(TE[y[TE]==c])[:50] for c in range(38)]))
idx=[];mk=[]
for i in sub:
    p=R+cls[y[i]]+'/'+str(f[i]).rsplit('.',1)[0]+'_final_masked.jpg'
    im=cv2.imread(p)
    if im is None:continue
    m=(im.max(2)>12).astype(np.uint8)*255
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));m=cv2.resize(m,(96,96),interpolation=cv2.INTER_AREA)/255.
    if m.mean()<.05:continue
    idx.append(i);mk.append(m)
idx=np.array(idx);M=torch.tensor(np.array(mk),dtype=torch.float32)[:,None];x=get(idx);yt=y[idx];print(len(sub),len(idx),'leaf area',M.mean().item())
g=torch.nn.functional.adaptive_avg_pool2d(M,12).flatten(1)
hb=(M>.5).float();bgm=((x*(1-hb)).sum((2,3))/(1-hb).sum((2,3)).clamp(min=1))[:,:,None,None]
V={'original':x,'bg_gray':x*hb+.5*(1-hb),'leaf_gray':x*(1-hb)+.5*hb}
O={'n':len(idx),'area':float(g.mean())}
for n in ['noprior','base','shuf05','mbv3s','mbv2']:
    O[n]={k:[] for k in V};
    if n=='noprior':O['node_leaf']=[];O['att_leaf']=[]
    for s in range(3):
        m=build(n);m.load_state_dict(torch.load(f'runs/{n}_{s}.pt'));m.eval()
        for k,z in V.items():
            q=[];nl=[];al=[]
            with torch.no_grad():
                for i in range(0,len(z),128):
                    if n=='noprior':
                        o,a=m(z[i:i+128],ret=True);a=a.flatten(1);ix=a.topk(48,1).indices
                        nl.append(g[i:i+128].gather(1,ix).mean(1));al.append((a*g[i:i+128]).sum(1)/a.sum(1))
                    else:o=m(z[i:i+128])
                    q.append(o.argmax(1))
            O[n][k].append(float((torch.cat(q).numpy()==yt).mean()*100))
            if n=='noprior' and k=='original':O['node_leaf'].append(float(torch.cat(nl).mean()));O['att_leaf'].append(float(torch.cat(al).mean()))
    print(n,{k:(round(np.mean(v),1),round(np.std(v,ddof=1),1)) for k,v in O[n].items()},flush=True)
print(O['area'],O['node_leaf'],O['att_leaf']);json.dump(O,open('focus.json','w'))
