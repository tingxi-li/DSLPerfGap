"""Only transformer weights are used, up to the first attention projection."""
import subprocess

from experiments.pilot.assets import digest
from .build import HERE
from .design import read
from .models import directory


def verify(fetch=False):
    rows = read(HERE/"wan.csv")
    assert len(rows)==4
    for r in rows:
        path = directory("wan")/r["file"]
        if fetch and not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            tmp=path.with_suffix(".part")
            url="https://huggingface.co/{repo}/resolve/{revision}/{file}".format(**r)
            subprocess.run(["curl","-fsSL","--retry","4","--connect-timeout","15",url,"-o",tmp],check=True)
            assert tmp.stat().st_size==int(r["size"]) and digest(tmp)==r["sha256"],tmp
            tmp.replace(path)
        else:
            assert path.stat().st_size==int(r["size"]) and digest(path)==r["sha256"],path
    return rows


if __name__=="__main__":
    print(len(verify(fetch=True)),"files verified")
