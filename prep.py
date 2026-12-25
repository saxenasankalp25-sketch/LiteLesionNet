import json,os,re,numpy as np,cv2,collections
R='/home/claude/data/pv/'
m=json.load(open(R+'leaf-map.json'))
cls=sorted(os.listdir(R+'raw/color'))
rows=[];un=[]
for ci,c in enumerate(cls):
    for f in sorted(os.listdir(R+'raw/color/'+c)):
        i=f.split('___')[-1].rsplit('.',1)[0].replace('_final_masked','').lower().strip()
        g=None
        for cand in (i,re.sub(r' copy.*$','',i)):
            if cand in m:
                v=[x for x in m[cand] if x.split(':::')[0].lower()==c.lower()] or m[cand]
                g=c+'#'+v[0];break
        if g is None: g=c+'#U#'+re.sub(r'( copy.*|_?flip.*|_?new.*|_?\d+deg.*)$','',i); un.append((c,f))
        rows.append((ci,f,g))
print('unmapped',len(un),un[::900])
S=96
X=np.empty((len(rows),S,S,3),np.uint8)
for k,(ci,f,g) in enumerate(rows):
    im=cv2.imread(R+'raw/color/'+cls[ci]+'/'+f,cv2.IMREAD_COLOR)
    X[k]=cv2.resize(im,(S,S),interpolation=cv2.INTER_AREA)[:,:,::-1]
y=np.array([r[0] for r in rows]);G=np.array([r[2] for r in rows])
rng=np.random.default_rng(2026);sp=np.zeros(len(y),int)
for c in range(38):
    idx=np.where(y==c)[0];gs=np.unique(G[idx]);rng.shuffle(gs)
    n=len(idx);cnt=collections.Counter(G[idx]);acc=0;a={}
    for g in gs:
        a[g]=2 if acc<.2*n else (1 if acc<.3*n else 0);acc+=cnt[g]
    sp[idx]=[a[g] for g in G[idx]]
np.savez('meta.npz',y=y,G=G,sp=sp,cls=np.array(cls),f=np.array([r[1] for r in rows]));np.save('X96.npy',X)
print(np.bincount(sp),len(np.unique(G)), len(set(G[sp==0])&set(G[sp==2])))
