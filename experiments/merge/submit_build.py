"""Build one instrumented, capacity-selectable backend-ops executable per revision."""
import json
import os
from pathlib import Path
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

from .topk_build import PR,BASE,folder,digest,original,TEST,HERE,RESULTS,check_tree
from .stats import write_csv

EVENTS=HERE/"ggml_events.cpp"
MANIFEST="submit_builds.csv"
SPECIAL=5


def instrument(source):
    decl=r"""
#include <cstdio>
#include <cstdlib>
extern "C" int merge_begun();
extern "C" int merge_played();
"""
    source=decl+source
    cap="static const size_t graph_nodes = 8192;"
    assert source.count(cap)==2
    source=source.replace(cap,'const size_t graph_nodes = std::stoul(std::getenv("MERGE_NODES"));',1)
    old="int64_t start_time = ggml_time_us();"
    assert source.count(old)==1
    source=source.replace(old,"const int pre_cap=merge_begun(), pre_play=merge_played();\n            "+old)
    end="total_time_us += end_time - start_time;"
    assert source.count(end)==1
    source=source.replace(end,r'''std::fprintf(stderr, "MERGE timed %d %d %d %d %lld\n",
                          n_runs, total_runs/n_runs, merge_begun()-pre_cap, merge_played()-pre_play,
                          (long long)(end_time-start_time));
            '''+end)
    after="} while (total_time_us < 1000*1000); // run for at least 1 second"
    assert source.count(after)==1
    source=source.replace(after,after+r'''

        for (int sample=0; sample<MERGE_REPLAYS; ++sample) {
            const int pre_cap=merge_begun(), pre_play=merge_played();
            int64_t begin=ggml_time_us();
            ggml_status extra = ggml_backend_graph_compute(backend,gf);
            int64_t finish=ggml_time_us();
            GGML_ASSERT(extra == GGML_STATUS_SUCCESS);
            std::fprintf(stderr, "MERGE extra %d %d %d %d %lld\n",
                          n_runs, sample, merge_begun()-pre_cap, merge_played()-pre_play,
                          (long long)(finish-begin));
        }''')
    # Keep the same generator. Set the seed before the first shuffle and
    # record a fingerprint of each row outside the timing loop.
    begin=source.index("struct test_top_k :")
    stop=source.index("struct test_top_k_inf :",begin)
    region=source[begin:stop]
    generator="std::default_random_engine rng(rd());"
    assert region.count(generator)==1
    region=region.replace(generator,'std::default_random_engine rng(std::stoul(std::getenv("MERGE_SEED")));')
    row="std::shuffle(data.begin(), data.end(), rng);"
    assert region.count(row)==1
    region=region.replace(row,row+r'''
                uint64_t code = 14695981039346656037ull;
                for (float v : data) { code = (code ^ uint64_t(v)) * 1099511628211ull; }
                if (t == input) std::fprintf(stderr, "MERGE row %llu\n", (unsigned long long) code);''')
    return source[:begin]+region+source[stop:]


def binary(side):
    return folder(side)/"build/bin/test-submit"


def build(side):
    local=folder(side)
    where=local/"build"
    test=local/"src"/TEST
    assert test.read_bytes()==original("new",TEST)
    content=instrument(test.read_text())
    file=where/"test-submit.cpp"
    file.write_text(content)
    units=json.loads((where/"compile_commands.json").read_text())
    command,=[shlex.split(x["command"]) for x in units if Path(x["file"])==test]
    old=command[command.index("-o")+1]
    params=[str(file) if x==str(test) else "test-submit.o" if x==old else x for x in command]
    assert str(file) in params and params.count("test-submit.o")==1
    links=subprocess.check_output(["ninja","-t","commands","test-backend-ops"],cwd=where,text=True)
    line,=[s for s in links.splitlines() if " -o bin/test-backend-ops " in s]
    assert line.count(old)==1
    subs="test-submit.o submit-events.o -Wl,--wrap=cudaStreamBeginCapture,--wrap=cudaGraphLaunch"
    link=line.replace(old,subs).replace(" -o bin/test-backend-ops "," -o bin/test-submit ")
    with (where/"submit.log").open("w") as log:
        def run(*cmd):
            subprocess.run(cmd,cwd=where,check=True,stdout=log,stderr=log)
        run("g++","-O3","-DNDEBUG","-std=c++17","-I"+os.getenv("CUDA_HOME","/usr/local/cuda")+"/include",
            "-c",EVENTS,"-o","submit-events.o")
        run(*params,"-DMERGE_REPLAYS="+str(SPECIAL))
        run("bash","-ec",link)
    return dict(pr=PR,revision=BASE[side],side=side,test=digest(test.read_bytes()),instrumented=digest(file.read_bytes()),
                events=digest(EVENTS.read_bytes()),replays=SPECIAL,executable=digest(binary(side).read_bytes()),
                command=digest((shlex.join(params)+link).replace(str(local),"$LOCAL").encode()))


if __name__=="__main__":
    check_tree()
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(build,("old","new")))
    for k in ("instrumented","command","events","test"):
        assert len({x[k] for x in rows})==1,k
    write_csv(RESULTS/MANIFEST,rows)
    print("Submission monitor built",[(v["side"],v["revision"]) for v in rows])
