import torch,time,json,numpy as np,os
from model import build
from torch.utils.flop_counter import FlopCounterMode
torch.set_num_threads(1);R={}
for n in ['full','base','lamnp','eca_lam','eca_graph','noprior','shuf05','mbv3s','mbv2']:
    m=build(n).eval();x=torch.rand(1,3,96,96)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:m(x)
        t=[]
        for i in range(330):
            a=time.perf_counter();m(x);t.append(time.perf_counter()-a)
    p=sum(q.numel() for q in m.parameters());R[n]=dict(p=p,macs=fc.get_total_flops()/2e6,ms=float(np.median(t[30:])*1e3),kb=p*4/1024);print(n,R[n])
json.dump(R,open('lat.json','w'))
