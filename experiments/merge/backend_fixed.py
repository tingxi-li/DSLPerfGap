"""M2b control. Hold the unchanged decoder at the already observed four warps."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from . import backend
from .backend_source import folder,load
from .build import RESULTS


def tuners():
    return {s:import_module(folder(3465,s)+".pagedattention")._fwd_grouped_split_kernel
            for s in ("old","new")}


def choices(op):
    configs={(x.num_warps,x.num_stages):x for x in op.configs}
    assert set(configs)=={(4,2),(8,2),(16,2)} and all(not x.kwargs for x in configs.values())
    return {k[0]:cfg for k,cfg in configs.items()}


def fixed():
    ops=load()
    for tune in tuners().values():
        assert not tune.cache
        tune.configs=[choices(tune)[4]]
    return ops


def main(args):
    files=(*backend.FILES,"backend_fixed.py","BACKEND_TUNER.md")
    with patch.object(backend,"load",fixed),patch.object(backend,"FILES",files):
        backend.main(args)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--model",required=True,choices=backend.MODELS)
    cli.add_argument("--run",required=True,type=int,choices=range(3))
    cli.add_argument("--out",type=Path,default=RESULTS/"backend")
    cli.add_argument("--smoke",action="store_true")
    main(cli.parse_args())
