"""Save the score tensor immediately before the real Swin mask addition."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .lm_inputs import signature
from .shift_design import census,identify,sites


def expanded(row,mask):
    h,m,n=row["heads"],row["m"],row["n"]
    assert mask.shape==(m//(h*n),n,n)
    return mask.unsqueeze(1).expand(-1,h,-1,-1).reshape(m,n,1)


def masks(net,rows):
    return {t["site"]:identify(net,t).attn_mask for t in rows if t["role"]=="shift"}


def record(net,x,model):
    rows=sites(model)
    assert census(model,net)==rows
    bank=masks(net,rows)
    wanted={a.data_ptr():i for i,a in bank.items()}
    assert len(wanted)==len(bank)
    scores={}
    actual={}
    paths=[]
    hooks=[]

    class Before(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            if func==torch.ops.aten.add.Tensor:
                a,b=args[:2]
                if isinstance(b,torch.Tensor) and b.ndim==5 and b.data_ptr() in wanted:
                    site=wanted[b.data_ptr()]
                    assert site not in scores and b.numel()==bank[site].numel()
                    assert torch.equal(b.reshape_as(bank[site]),bank[site])
                    scores[site]=a.detach().clone()
            return func(*args,**(kwargs or {}))

    def hook(row):
        def visit(mod,args):
            q,=args
            site=row["site"]
            paths.append(site)
            assert site not in actual and q.is_contiguous()
            assert q.shape[-1]==row["n"] and q.numel()==row["m"]*row["n"]
            assert q.dtype==x.dtype and mod.dim==-1
            actual[site]=q.detach().view(row["m"],row["n"],1).clone()
        return visit

    native=net(x)
    try:
        for row in rows:
            hooks.append(net.get_submodule(row["source"]).register_forward_pre_hook(hook(row)))
        with Before():
            taken=net(x)
    finally:
        for h in hooks:
            h.remove()
    assert torch.equal(native,taken) and bool(torch.isfinite(native).all())
    assert paths==[t["site"] for t in rows] and set(scores)==set(bank)
    values={}
    marks={}
    for t in rows:
        i=t["site"]
        a=actual[i]
        u=scores[i].reshape_as(a) if i in scores else a
        donor=i if i in bank else t["partner"]
        indicator=None
        if donor>=0:
            z=expanded(t,bank[donor])
            indicator=z.ne(0)
            assert int(indicator.sum())==t["excluded"]
            assert bool((z[indicator]==-100).all())
            if donor==i:
                assert torch.equal(a,u+z)
        assert bool(torch.isfinite(u).all())
        values[i]=(u,indicator)
        assert torch.equal(a,apply(*values[i],t["native"]))
        marks[i]=dict(operand=signature([a]),before=signature([u]),
                      indicator=signature([indicator]) if indicator is not None else "")
    return values,dict(sites=paths,logits=signature([native]),repeat=signature([taken]),
                       tensors=marks,image=signature([x]))


def apply(before,indicator,amount):
    if amount==0:
        return before
    assert indicator is not None and amount>0
    return before+indicator.to(before.dtype)*(-amount)
