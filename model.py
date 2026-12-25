import torch,torch.nn as nn,torch.nn.functional as F
def cbr(i,o,k=3,s=1,g=1,act=True):
    l=[nn.Conv2d(i,o,k,s,k//2,groups=g,bias=False),nn.BatchNorm2d(o)]
    return nn.Sequential(*l,nn.Hardswish()) if act else nn.Sequential(*l)
class ECA(nn.Module):
    def __init__(s,k=5): super().__init__();s.c=nn.Conv1d(1,1,k,padding=k//2,bias=False)
    def forward(s,x):
        w=s.c(x.mean((2,3)).unsqueeze(1)).squeeze(1)
        return x*torch.sigmoid(w)[:,:,None,None]
class IR(nn.Module):
    def __init__(s,i,o,st=1,e=3,eca=True):
        super().__init__();h=i*e
        s.f=nn.Sequential(cbr(i,h,1),cbr(h,h,3,st,h),ECA() if eca else nn.Identity(),cbr(h,o,1,act=False));s.r=st==1 and i==o
    def forward(s,x): return x+s.f(x) if s.r else s.f(x)
def lesion_prior(x):
    """parameter-free chromatic deviation from healthy green; x in [0,1] RGB"""
    c=x/(x.sum(1,keepdim=True)+1e-4)
    exg=2*c[:,1:2]-c[:,0:1]-c[:,2:3]
    sat=x.amax(1,keepdim=True)-x.amin(1,keepdim=True)
    z=-(exg-exg.mean((2,3),keepdim=True))/(exg.std((2,3),keepdim=True)+1e-4)
    return torch.cat([z,sat],1)
class LAM(nn.Module):
    def __init__(s,c,prior=True):
        super().__init__();s.prior=prior
        s.p=cbr(c,16,1);s.m=nn.Sequential(cbr(16+(2 if prior else 0),18,3,1,1),nn.Conv2d(18,1,1))
    def forward(s,f,pr):
        h=s.p(f)
        if s.prior: h=torch.cat([h,F.adaptive_avg_pool2d(pr,f.shape[-2:])],1)
        a=torch.sigmoid(s.m(h));return f*(1+a),a
class LGR(nn.Module):
    """lesion-guided graph reasoning: top-K nodes, kNN graph, max-relative graph conv"""
    def __init__(s,c,d=96,K=48,k=6,L=2):
        super().__init__();s.K,s.k=K,k
        s.i=nn.Linear(c+2,d);s.w=nn.ModuleList(nn.Linear(2*d,d) for _ in range(L));s.n=nn.ModuleList(nn.LayerNorm(d) for _ in range(L))
    def forward(s,f,a):
        B,C,H,W=f.shape
        yy,xx=torch.meshgrid(torch.linspace(-1,1,H),torch.linspace(-1,1,W),indexing='ij')
        pos=torch.stack([yy,xx],-1).view(1,H*W,2).expand(B,-1,-1)
        t=f.flatten(2).transpose(1,2)
        sc=t.detach().norm(dim=-1) if a is None else a.flatten(1)
        ix=sc.topk(s.K,1).indices;e=ix[:,:,None]
        p=pos.gather(1,e.expand(-1,-1,2))
        v=s.i(torch.cat([t.gather(1,e.expand(-1,-1,C)),p],-1))
        for w,n in zip(s.w,s.n):
            with torch.no_grad():
                q=F.normalize(v,dim=-1);d=1-q@q.transpose(1,2)+.25*torch.cdist(p,p)
                nb=d.topk(s.k+1,largest=False).indices[:,:,1:]
            u=v.gather(1,nb.reshape(B,-1,1).expand(-1,-1,v.shape[-1])).view(B,s.K,s.k,-1)
            v=v+F.hardswish(n(w(torch.cat([v,(u-v[:,:,None]).amax(2)],-1))))
        r=torch.full_like(e,1/s.K,dtype=v.dtype) if a is None else sc.gather(1,ix)[:,:,None]
        r=r/r.sum(1,keepdim=True)
        return torch.cat([(r*v).sum(1),v.amax(1)],1)
class LiteLesionNet(nn.Module):
    def __init__(s,nc=38,lam=True,eca=True,graph=True,prior=True,w=(16,24,40,80)):
        super().__init__();a,b,c,d=w
        s.stem=cbr(3,a,3,2)
        s.s1=nn.Sequential(IR(a,b,2,3,eca),IR(b,b,1,3,eca))
        s.s2=nn.Sequential(IR(b,c,2,3,eca),IR(c,c,1,3,eca),IR(c,c,1,3,eca))
        s.lam=LAM(c,prior) if lam else None
        s.lgr=LGR(c) if graph else None
        s.s3=nn.Sequential(IR(c,d,2,3,eca),IR(d,d,1,3,eca),cbr(d,192,1))
        s.fc=nn.Sequential(nn.Dropout(.2),nn.Linear(192+(192 if graph else 0),nc))
    def forward(s,x,ret=False):
        z=(x-.45)/.22
        f=s.s2(s.s1(s.stem(z)));a=None
        if s.lam is not None: f,a=s.lam(f,lesion_prior(x))
        h=s.s3(f).mean((2,3))
        if s.lgr is not None: h=torch.cat([h,s.lgr(f,a)],1)
        o=s.fc(h);return (o,a) if ret else o
def build(name):
    import torchvision.models as M
    full=dict(full={},base=dict(lam=False,eca=False,graph=False),eca=dict(lam=False,graph=False),eca_lam=dict(graph=False),eca_graph=dict(lam=False),noprior=dict(prior=False),noeca=dict(eca=False),lamnp=dict(graph=False,prior=False))
    if name in full: return LiteLesionNet(**full[name])
    class N(nn.Module):
        def __init__(s,m): super().__init__();s.m=m
        def forward(s,x): return s.m((x-.45)/.22)
    return N(dict(mbv2=M.mobilenet_v2,mbv3s=M.mobilenet_v3_small,shuf05=M.shufflenet_v2_x0_5,sqz=M.squeezenet1_1,r18=M.resnet18)[name](num_classes=38))
