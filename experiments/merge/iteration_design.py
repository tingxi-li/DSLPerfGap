"""Verify that just the single Python generator assertion is interchanged."""
import ast
import inspect
from types import FunctionType

ROWS=8192
WIDTH=1024
COUNTS=(1,128,512,1024,2048,4096,8192)
LENGTHS=(128,2048)
MODELS=("grid","tiny","qwen")
ARMS=("old","new","drop","restore","aa")
PAIR={"new":("old","new"),"alternate":("aa","new"),"aa":("old","aa"),
      "remove":("old","drop"),"recover":("new","restore"),
      "no_assert":("drop","new"),"with_assert":("old","restore")}


def compare_asts(before,after):
    old,new=[ast.parse(t) for t in (before,after)]
    def wrapper(mod):
        f,=[x for x in mod.body if isinstance(x,ast.FunctionDef) and x.name=="index_select"]
        return f
    v=wrapper(old)
    check,=[x for x in v.body if isinstance(x,ast.Assert) and isinstance(x.test,ast.GeneratorExp)]
    assert len(check.test.generators)==1 and check.test.generators[0].iter.id=="index"
    v.body.remove(check)
    assert ast.dump(v)==ast.dump(wrapper(new))
    node=ast.parse("def guard(inp, dim, index): pass")
    node.body[0].body=[check]
    ns={}
    exec(compile(node,"index_check","exec",optimize=0),ns)
    return ns["guard"]


def crossed(prior,merged):
    assert __debug__
    guard=compare_asts(inspect.getsource(prior),inspect.getsource(merged))
    def exchange(f,g):
        assert not f.__closure__ and not f.__defaults__ and not f.__kwdefaults__
        return FunctionType(f.__code__,g.__globals__,f.__name__)
    return guard,dict(old=prior,new=merged,aa=prior,drop=exchange(merged,prior),restore=exchange(prior,merged))


def visits(fn):
    """Observe calls of iter vs next separately on the actual syntax."""
    log=[]
    class Counter:
        def __iter__(self):
            log.append("iter")
            return self
        def __next__(self):
            log.append("next")
            raise StopIteration
    fn(None,0,Counter())
    assert log==["iter"]
    return log
