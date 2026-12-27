"""One crossed timer and execution design for the two historical NF4 integrations."""
from itertools import product
from random import Random

from .build import HERE,RESULTS

SYSTEMS={1746:("tiny","qwen"),1949:("tiny","qwen","q3","smol17")}
SETTINGS=tuple((p,m) for p in SYSTEMS for m in SYSTEMS[p])
COUNT={"tiny":154,"qwen":168,"q3":196,"smol17":168}
SHAPES=(1,4,16,128)
ARMS=("old","aa","new")
CALLS=("eager","graph")
DELAYS=("free","lead")
TRIALS=tuple(product(DELAYS,CALLS,ARMS))
ROUNDS=(0,1,2)
N=12
BLOCKS=5
CYCLES=66825000
TASK="2wikimqa"
PRE=HERE/"attempts/clock_preflight"
FOLDER=RESULTS/"forward_clock"
INPUTS=HERE/"clock_documents.csv"


def seed(pr,model,run):
    return 321221560+run*100+SETTINGS.index((pr,model))


def work(pr,model,run):
    plan=list(SHAPES)
    Random(81+seed(pr,model,run)).shuffle(plan)
    return plan


def schedule(pr,model,run,h):
    rng=Random(2100000000+seed(pr,model,run)*1000+h)
    def order():
        a=list(TRIALS)
        rng.shuffle(a)
        return [list(x) for x in a]
    return [[order() for _ in range(1 if run==3 else BLOCKS)] for _ in range(1 if run==3 else N)]


def path(folder,p,m,r):
    return folder/f"{p}-{m}-{r}.jsonl.gz"
