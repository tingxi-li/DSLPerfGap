"""Forward inputs, independent references and guards, outside CUDA graphs."""
from math import prod
import torch

from .design import seed, sha

F = torch.float32
BF = torch.bfloat16
I = torch.int32
L = torch.int64
U = torch.uint8


def digest(t):
    assert t.is_contiguous()
    return sha(memoryview(t.view(U).cpu().numpy()).cast("B"))


def error(obs, ref, strict):
    assert obs.shape==ref.shape
    if strict:
        assert obs.dtype==ref.dtype
        ok=torch.equal(obs,ref)
        return dict(exact=ok, max_abs=0 if ok else None, rel_l2=0 if ok else None, ok=ok)
    diff=(obs.to(ref.dtype)-ref).abs()
    max_abs=diff.max().item()
    if not max_abs<float("inf"):
        return dict(exact=False,max_abs=None,rel_l2=None,ok=False)
    norm=torch.linalg.vector_norm
    rel=(norm(diff)/norm(ref).clamp_min(1.e-30)).item()
    return dict(exact=max_abs==0, max_abs=max_abs,rel_l2=rel,
                ok=rel <= (0.01 if obs.dtype==BF else 1e-4))


class Batch:
    def __init__(self, t, r):
        self.k = t["case"]
        self.key = t
        self.seed = seed(self.k,r) + t["index"] * 28933
        self.gen = torch.Generator(device="cuda").manual_seed(self.seed)
        self.halos=[]
        self.inputs={}
        self.refs={}
        self.mutable=[]
        self.v=[]
        self.rewind=None
        self.populate(t["m"],t["extent"])
        # Read-only copies also check exactly for writes during the timed pass.
        self.meta = [dict(shape=list(x.shape), dtype=str(x.dtype), bytes=x.nbytes,
                          initial=digest(self.inputs[i]) if i in self.inputs else None,
                          gold=digest(self.refs[i][0]) if i in self.refs else None,
                          discrete=i in self.refs and self.refs[i][1])
                     for i,x in enumerate(self.v)]

    def buf(self, shape, dtype, *, data=None, ref=None, exact=False):
        """At least 256 bytes of red zone on each side with 256B alignment."""
        n=prod(shape)
        raw=torch.empty(n+512,dtype=dtype,device="cuda")
        raw[:256].view(U).fill_(0xa5)
        raw[-256:].view(U).fill_(0x5a)
        self.halos.extend((raw[:256].view(U),raw[-256:].view(U)))
        x=raw[256:-256].view(shape)
        assert x.data_ptr()%256==0 and x.is_contiguous()
        i=len(self.v)
        self.v.append(x)
        if data is not None:
            data=data.to(dtype).contiguous()
            assert data.shape==x.shape
            self.inputs[i]=data
            x.copy_(data)
            if ref is not None:
                assert self.rewind is None
                self.mutable.append(i)
                self.rewind=lambda:x.copy_(data)
        if ref is not None:
            self.refs[i]=(ref.contiguous(),exact)
        return x

    def read(self,tensor):
        return self.buf(tensor.shape,tensor.dtype,data=tensor)

    def output(self,ref,dtype=None,exact=True):
        return self.buf(ref.shape,dtype or ref.dtype,ref=ref,exact=exact)

    def rand(self, shape, low=-128, high=129, scale=32, dtype=F):
        x=torch.randint(low,high,shape,device="cuda",generator=self.gen,dtype=I)
        return (x.float()/scale).to(dtype)

    def populate(self,m,n):
        k=self.k
        if k in ("ferrum","luminal","ggml","goai"):
            x=self.rand((m,n))
            if k=="goai":
                # Every logit is distinct, even when two base values tie.
                x+=torch.arange(n,device="cuda",dtype=F)/4096
            self.read(x)
            if k=="ferrum":
                self.output(x.double().softmax(1),F,False)
            elif k=="luminal":
                self.output(x.double().sum(1).float())
                self.read(torch.tensor([m,n],dtype=L,device="cuda"))
            elif k=="ggml":
                self.output(x.max(1).values)
            else:
                self.output(torch.zeros_like(x).scatter_(1,x.argmax(1,keepdim=True),1.0))
        elif k=="scx":
            self.read(torch.arange(m+1,device="cuda",dtype=L)*n)
            x=self.rand((m,n),1,101,4)
            ref=x.double()*1e4/x.double().sum(1,keepdim=True)
            self.buf((m,n),F,data=x,ref=ref)
        elif k=="locus":
            # 2 bytes of half scale then 32 signed bytes. All sums are
            # exact multiples of 1/32 with intermediate numerators < 2**24.
            x=self.rand((n,),-8,9,4)
            packed=torch.empty((m,n//32,34),device="cuda",dtype=U)
            gold=torch.empty(m,device="cuda",dtype=F)
            for first in range(0,m,8192):
                batch=packed[first:first+8192]
                b=len(batch)
                d=self.rand((b,n//32),1,3,8)
                q=torch.randint(-8,9,(b,n//32,32),generator=self.gen,device="cuda",dtype=torch.int8)
                batch[:,:,:2].copy_(d.half().view(U).view(b,-1,2))
                batch[:,:,2:].copy_(q.view(U))
                gold[first:first+b]=((q.double()*x.view(1,-1,32)).sum(2)*d).sum(1)
            self.read(packed)
            self.read(x)
            self.output(gold)
        elif k=="flash":
            z=self.rand((m,2,n),dtype=BF)
            self.read(z)
            self.output(torch.nn.functional.silu(z[:,0].float())*z[:,1].float(),BF,False)
        elif k=="sgl":
            a=self.rand((m,4,4),-32,33,32).softmax(-1)
            b=self.rand((m,4,n),dtype=BF)
            c=self.rand((m,4),-32,33,16).sigmoid()
            d=self.rand((m,n),dtype=BF)
            for v in [a,b,c,d]:
                self.read(v)
            # FP32 reference on slices. Same input-channel order as the model.
            out=torch.empty((m,4,n),device="cuda",dtype=F)
            for i in range(4):
                out[:,i]=d.float()*c[:,i,None]
                for j in range(4):
                    out[:,i].add_(b[:,j].float()*a[:,j,i,None])
            self.output(out,BF,False)
        elif k=="ort":
            x=self.rand((m,n))
            idx=torch.randint(n,(m,1),generator=self.gen,device="cuda")
            x.scatter_(1,idx,5.)
            self.read(x)
            assert torch.equal(idx.view(-1),x.argmax(1))
            self.output(idx.view(-1))
            # Separate, aligned allocations for the three scratch regions.
            for shape,dtype in (((m,256),F),((m,256),I),((m,),I)):
                self.buf(shape,dtype)
        elif k=="foundry":
            assert n==2048
            vals=self.rand((m,n)) + torch.arange(n,device="cuda",dtype=F)/65536
            ids=torch.arange(n,device="cuda",dtype=I).expand(m,-1)
            for v in (vals,ids):
                self.read(torch.nn.functional.pad(v,(0,4096-n),value=-1000))
            self.read(torch.full((m,),n,device="cuda",dtype=I))
            scores,indices=vals.sort(1,descending=True)
            assert (scores[:,1:]!=scores[:,:-1]).all()
            self.output(scores[:,:257])
            self.output(indices[:,:257].int())
            self.output(torch.zeros(m,device="cuda",dtype=I))
        elif k=="tona":
            assert n==128
            key=self.rand((m,n),-16,17,128)
            val=self.rand((m,n),-16,17,16)
            beta,alpha,bias=[self.rand((m,),-16,17,16) for _ in range(3)]
            alog=self.rand((m,),-16,0,16)
            for v in (key,val,beta,alpha,bias,alog):
                self.read(v)
            x=self.rand((m,n,n),-16,17,32)
            decay=(torch.nn.functional.softplus((alpha+bias).double())*alog).exp()
            pred=x.double()*decay[:,None,None]
            kvec=key.double()[:,None,:]
            delta=(val.double()-(pred*kvec).sum(-1))*beta.double().sigmoid()[:,None]
            self.buf(x.shape,F,data=x,ref=pred+delta[:,:,None]*kvec)
        else:
            raise ValueError(k)

    def reset(self):
        if self.rewind:
            self.rewind()
        for i in self.refs:
            if i not in self.mutable:
                self.v[i].fill_(float("nan") if self.v[i].is_floating_point() else -411119)

    def check(self):
        result={i:error(self.v[i],ref,exact) for i,(ref,exact) in self.refs.items()}
        guards=all((z==pattern).all().item() for z,pattern in
                   zip(self.halos,[0xa5,0x5a]*len(self.v),strict=True))
        intact=all(torch.equal(self.v[i],x) for i,x in self.inputs.items() if i not in self.mutable)
        return dict(scores=result,guards=guards,intact=intact,
                    valid=bool(guards and intact and all(z["ok"] for z in result.values())))
