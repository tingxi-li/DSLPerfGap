"""Start one new, initially CPU-only process at a time. See WORKERS.md."""
import multiprocessing as mp
import os
import sys

FILES=("fresh.py","cpu_start.py","WORKERS.md")


def enter(study,params):
    from . import cpu_start
    assert cpu_start.SERVER==os.getppid()
    cpu_start.clean()
    print("fresh",study,os.getpid(),cpu_start.SERVER,flush=True)
    if study=="selftest":
        if params:
            from . import cohort
            cohort.setup(params[0])
        else:
            assert "TMPDIR" not in os.environ or not os.environ["TMPDIR"].endswith("/ext/106/TMPDIR")
        cpu_start.clean()
        return
    if study=="orders":
        from .orders import worker
    elif study=="context":
        from .context import worker
    else:
        raise ValueError(study)
    worker(*params)


def run(study,*params):
    ctx=mp.get_context("forkserver")
    ctx.set_forkserver_preload(["experiments.merge.cpu_start"])
    child=ctx.Process(target=enter,args=(study,params))
    child.start()
    try:
        child.join()
        result=child.exitcode
        assert isinstance(result,int)
        return result
    finally:
        if child.exitcode is None:
            child.terminate()
            child.join()
        child.close()


if __name__=="__main__":
    for args in [(106,),(),(8,),()]:
        status=run("selftest",*args)
        if status:
            sys.exit(status)
