import numpy as np,cv2,json,time
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_recall_fscore_support as prf
from train import X,y,TR,VA,TE
hog=cv2.HOGDescriptor((96,96),(32,32),(16,16),(16,16),9)
def feat(i):
    im=np.ascontiguousarray(X[i]);h=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    c=np.concatenate([cv2.calcHist([h],[k],None,[32],[0,180 if k==0 else 256]).ravel() for k in range(3)])/9216
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(int)
    p=sum(((np.roll(g,s,(0,1))>=g).astype(int)<<b) for b,s in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]))
    l=np.bincount(p.ravel(),minlength=256)/9216
    return np.concatenate([c,l,hog.compute(im).ravel()]).astype(np.float32)
F=lambda ix:np.stack([feat(i) for i in ix])
t=time.time();A,V,B=F(TR),F(VA),F(TE);print(A.shape,time.time()-t,flush=True);R={}
best=max((make_pipeline(StandardScaler(),SVC(C=C,gamma='scale',cache_size=1500)).fit(A,y[TR]).score(V,y[VA]),C) for C in (1,10,100));print(best,flush=True)
for n,m in [('svm',make_pipeline(StandardScaler(),SVC(C=best[1],cache_size=1500))),('rf',RandomForestClassifier(400,random_state=0,n_jobs=2))]:
    q=m.fit(A,y[TR]).predict(B);p=prf(y[TE],q,average='macro',zero_division=0)
    R[n]=dict(acc=accuracy_score(y[TE],q),p=p[0],r=p[1],f1=p[2],C=best[1]);print(n,R[n],flush=True)
json.dump(R,open('ml.json','w'))
