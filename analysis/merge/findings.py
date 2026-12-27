"""Four English pages tied to auditable measurements in the A100 study."""
from argparse import ArgumentParser
from math import log2
from pathlib import Path

from book import Book, ROOT, figure, fmt, link, one, pct, rows, tab, yes
from figures import Canvas, BLUE, INK, GREY, TEAL, RUST, GBG, RBG, LINE, pos
from kvdoc import mixed_case
from deploymentbudgetdoc import view
from typeset import render

MD=ROOT/"analysis/merge_findings_en.md"
PDF=ROOT/"work/merge-findings.pdf"
PROJECTS={"onnxruntime":"ORT","pytorch":"PyTorch","TensorRT-LLM":"TRT-LLM",
          "Liger-Kernel":"Liger","lmdeploy":"LMDeploy","flashinfer":"FlashInfer","vllm":"vLLM"}


def contrast_chart(affected):
    """Choose a held input by the original screen only."""
    assert len(affected)==18
    c=Canvas("en-changes","Timing reversals after a positive development test",320)
    c.point(11,15,TEAL,5)
    c.text(24,20,"Development workload",16,TEAL,700)
    c.point(244,15,RUST,6,"diamond")
    c.text(258,20,"Held workload",16,RUST,700)
    c.end(772,20,"New / old time  ·  log scale",16,GREY)
    groups=[[t for t in affected if t["frame"] in frames] for frames in ("ABCDEF","IJKLM")]
    assert list(map(len,groups))==[8,10]
    for j,group in enumerate(groups):
        offset=397*j
        x=pos(1/32,100,offset+145,offset+372,log2)
        c.text(offset+4,51,["Earlier sample","Later sample"][j],15,BLUE,700)
        start=61
        end=start+22*len(group)
        c.rect(x(1/32),start,x(1)-x(1/32),end-start,GBG)
        c.rect(x(1.2),start,x(100)-x(1.2),end-start,RBG)
        c.xaxis(x,[1/16,1/4,1,4,16,64],start,end,1,["1/16","1/4","1","4","16","64"],13)
        c.line(x(1.2),start,x(1.2),end,RUST,1.1,"3 3")
        for i,t in enumerate(group):
            y=start+i*22+11
            org=t["repository"].split("/")[-1]
            c.text(offset+4,y+4.6,PROJECTS.get(org,org)+" #"+t["pr"],14,INK,700)
            a=1/float(t["speed0"])
            z=min(float(t[k]) for k in ("alert_ratio1","alert_ratio2"))
            assert 1/32<a<1<1.2<z<100 and yes(t,"alert_confirmed")
            c.line(x(a),y,x(z),y,GREY,1.2)
            c.point(x(a),y,TEAL,4.2)
            c.point(x(z),y,RUST,5.4,"diamond")
    return c.finish()


def generalization(b):
    base=rows("change_index")
    keep=[x for x in base if yes(x,"admitted")]
    harmed=[x for x in keep if yes(x,"confirmed")]
    held=rows("workload_index",in_denominator=1)
    assert len(base)==len({t["url"] for t in base})==174
    assert len({t["repository"] for t in base})==14
    assert (sum(yes(t,"eligible") for t in base),len(keep),len(harmed))==(164,125,18)
    assert len({t["repository"] for t in harmed})==9
    assert sum(yes(t,"joint") for t in harmed)==17
    assert sum(yes(t,"plus2") for t in harmed)==18
    ext=one("pilot_exclusions",subset="git_new_repo",dropped="")
    assert (ext["admitted"],ext["confirmed"],ext["projects"])==("60","12","5")
    assert (sum(yes(t,"confirmed") for t in held),len(held))==(38,1533)
    extra=one("framework_summary",phase="graph",gate="dev",subset="all",selection="primary")
    assert tuple(int(extra[f]) for f in ("attempts","complete","primary","harm","adjusted"))==(40,37,22,8,7)
    public=rows("fw_published_panels",strict=1)
    assert (len(public),sum(yes(t,"harm") for t in public))==(6,3)
    b.add("changes","evidence","When does a passing optimization still regress?",f"""
    Of 174 landed changes from 14 repositories, 164 supported a paired comparison. **125 passed a replayed development test. Of these, 18 regressed elsewhere**, across nine repositories. Each of the 18 also delivered a confirmed speedup on another held workload.

    {figure(contrast_chart(harmed),"For each of the 18 PRs, select the largest slowdown in the initial screen and plot the smaller median from two fresh confirmation processes. A ratio above 1 means slower. The dashed line marks 1.20.")}

    **Decision rule.** Require numerical agreement and at least 1.10× speedup on the designated development input or panel. Both confirmation runs must put the lower endpoint of the paired 95% bootstrap interval for new/old time above 1.20. Of 1,533 held workloads, 38 met this rule. Requiring a further 2 µs still flags 18 changes. A simultaneous check across planned tests retains 17.

    **Replication.** Of 52 later changes within the 174, nine passed both a published panel and its local replay. Three regressed elsewhere. Even after excluding public extractions and the six pilot repositories, 12 of 60 passes regressed across five repositories.

    **Two additional projects.** We separately studied 40 OneFlow and Paddle changes. Of 37 comparable changes, 22 passed and **eight regressed**. Six passed every paired published and local example. Three of these regressed. Our gates simulate review. The targeted samples cannot establish prevalence or actual CI decisions.
    ""","change_index workload_index SIMULTANEOUS.md pilot_exclusions framework_summary fw_published_panels",kind="cover")


def controls(b):
    gn=[]
    for k in (2048,2049,4096,4097):
        def reading(name):
            return one("group_factorial",per_group=4,prep="evict",length=k,arm=name,baseline="old")
        v=reading("new")
        gn.append((f"{k:,}",f"{int(v['block']):,}",fmt(v["old_us"],1),fmt(v["new_us"],1),
                   fmt(reading("new_small")["new_us"],1),fmt(reading("both")["new_us"],1)))
    a=mixed_case(1,16)
    d=mixed_case(1,16,1)
    restore=mixed_case(1,16,arm="hybrid")
    reverse=mixed_case(1,16,arm="value")
    empty=mixed_case(1,16,arm="force_old")
    comparisons=rows("index_effect",pr=1046)+rows("index_effect",pr=4579)
    assert len(comparisons)==168 and not any(int(x["both_x10"]) for x in comparisons)
    assert sum(1/1.1<=float(x["both_lo"])<=float(x["both_hi"])<=1.1 for x in comparisons)==137
    m=one("later_grid_summary",view="primary",method="ordinary",pr="all")
    assert [int(m[k]) for k in ("prs","losses","cells","one_gain","one_gain_prs")]==[10,22,82,14,7]
    b.add("mechanism","controls","Which change in the workload matters?",f"""
    In a follow-up on all ten later PRs with regressions, we reproduced 22 pairs of slow and fast workloads. We then tested intermediate combinations. For **14 of 22 slow inputs across seven changes**, changing just one recorded parameter was sufficient to reach a confirmed speedup. The pairs share PRs.

    ### GroupNorm on either side of a tile boundary

    With {link("Liger",1112,"Liger #1112")}, one additional position adds four elements per group. Each row holds the input fixed while we change the implementation. We report warm latency in µs on an A100 after a 256 MiB sweep.

    {tab("Length|Tile|Parent|Merged|Low tile|Fixed sizes",gn,"rrrrrr")}

    Reusing the tile from length 2,048 eliminates most of the overhead at 2,049. Reusing the 4,096 tile at 4,097 barely helps. Specializing both the group size and channel count at compile time lowers latency to 32.8 µs. The compiler version stays fixed. These measurements exclude compilation cost.

    ### Paged attention with one extra query token

    For {link("vLLM",16828)}, hold the three final sequence lengths at 523, 37 and 2,011 and use 16 query heads. Moving the last request from one query token to two activates prefill work in the parent. The combined write/read time ratio changes from **{fmt(a["ratio"],3)} to {fmt(d["ratio"],3)}**. Launching the old prefill path without this work adds only {fmt(empty["delta"])} µs.

    At one token, giving the parent the new V layout alone yields a ratio of {fmt(reverse["ratio"],3)}. Restoring the old V layout in the merged implementation yields {fmt(restore["ratio"],3)}. Latency alone cannot identify cache hit rates. All 96 BF16 reference checks pass at relative L2 ≤ 0.005. Tightening to 0.002 excludes every setting.

    ### Embedding lookup and repeated indices

    Across two indexing changes, none of 168 comparisons of index distributions established a change beyond a factor of 1.10 in the relative effect of the PR. Intervals for 137 stayed within that band and 31 crossed a boundary. Absolute latency can still depend on the indices.
    ""","later_grid_summary group_factorial kv_mixed_summary kv_mixed_checks index_effect",kind="dense")


def prefixes():
    v=sorted(rows("gn_prefix_curves",model="resnet",batch=1,size=288,phase="graph",source="git"),
             key=lambda t:int(t["prefix"]))
    assert [int(t["prefix"]) for t in v]==list(range(1,54))
    assert all(yes(t,"valid") and yes(t,"stable") for t in v)
    c=Canvas("en-prefix","Full forward latency at all 53 GroupNorm replacement scopes",264)
    x=pos(0,54,58,756)
    y=pos(-23,6,223,35)
    c.text(2,18,"Change in full forward time (%)",16,INK,700)
    c.end(764,18,"ResNet-50 GN    /    288 × 288    /    batch 1",16,GREY)
    c.rect(x(0),y(1),x(54)-x(0),y(-1)-y(1),"#e9edf1")
    for j in (5,0,-5,-10,-15,-20):
        c.end(x(0)-10,y(j)+5,str(j).replace("-","−"),15,GREY)
        c.line(x(0),y(j),x(54),y(j),GREY if not j else LINE,1.2 if not j else .75)
    for i in (1,10,20,30,40,53):
        c.mid(x(i),248,i,15,INK)
        c.line(x(i),y(-23),x(i),y(-23)+6,GREY)
    for i,t in enumerate(v,1):
        if i>1:
            c.line(x(i-1),y(v[i-2]["pct"]),x(i),y(t["pct"]),GREY)
        colour={"gain":TEAL,"loss":RUST}.get(t["classification"],GREY)
        c.line(x(i),y(t["lo"]),x(i),y(t["hi"]),colour,1.5)
        c.point(x(i),y(t["pct"]),colour,3.6,"diamond" if colour==RUST else "circle")
    assert (fmt(v[0]["pct"]),fmt(v[-1]["pct"]))==("2.85","−21.28")
    assert all(t["classification"]=="gain" for t in v[14:])
    c.text(x(8),y(3.3),"+2.85% at one site",15,RUST,700)
    c.end(x(52),y(-9.0),"−21.28% at all sites",15,TEAL,700)
    c.line(x(53),y(-8.1),x(53),y(-20.3),TEAL,1.1,"3 2")
    return c.finish()


def impact(b):
    table=[]
    for label,pr,fields in (("SwiGLU · decode",29512,dict(study="lm_scope",path="decode",batch=1)),
                            ("Attention · 1 token",16828,dict(study="kv_history",length=2048,chunk=1)),
                            ("Attention · 2 tokens",16828,dict(study="kv_history",length=2048,chunk=2))):
        t=one("transfer_settings",pr=pr,model="q25_3",**fields)
        table.append((label,link("vLLM",pr,"#"+str(pr)),*(pct(t[k+"_ratio"]) for k in ("local","one","full"))))
    only=one("transfer_settings",pr=16828,model="q25_3",study="kv_history",length=2048,chunk=1)
    assert only["one"]=="unresolved" and only["full"]=="slower"
    assert [len(rows("model_settings",panel=p,status="eligible")) for p in ("first","later")]==[211,255]
    t5=[one("zoo_transport",batch=4,arm="new",entry=10,size=i) for i in (1023,1024,1025)]
    assert [pct(z["ratio"],3) for z in t5]==["+0.188%","+1.613%","+0.162%"]
    b.add("models","impact","How much reaches the model?",f"""
    We measured an isolated invocation, a forward with that position replaced, and a forward with all eligible positions replaced. In two selected panels, 211 of 227 settings across 12 changes and 255 of 314 across eight more met the comparison criteria. We use a **±1% band for model time**. A setting can remain unresolved.

    ### Dilution and accumulation on Qwen2.5-3B

    {tab("Operation|vLLM|Local|One site|All 36 sites",table,"llrrr")}

    Each baseline uses the parent throughout. The extracted SwiGLU call is in layer 19 with 128 cached tokens. For attention from Git, length stays at 2,048. All three point estimates switch sign at two query tokens. At one token the one-site interval spans {pct(only["one_lo"])} to {pct(only["one_hi"])}, crossing our 1% limit. Both all-site effects clear the limit. Runs use FP16 and batch one.

    ### Reversal as the replacement expands

    {figure(prefixes(),"The horizontal axis counts GroupNorm calls replaced in execution order (Liger #1112 from Git, CUDA graph). Shading marks ±1%. Orange diamonds and teal circles mark confirmed losses and gains. Other outcomes are grey.")}

    The first site slows down the network. Every measured prefix of 15 or more sites is faster. The remaining 52 sites alone save 24.04%. The same reversal was inconclusive in eager execution. In the wider deployment panels, a confirmed one-site versus all-site reversal occurred for just this PR.

    **One site can also be enough.** In the T5 decoder at batch four, ONNX Runtime {link("ort",11053,"#11053")} adds 0.188%, 1.613% and 0.162% at lengths 1,023, 1,024 and 1,025. These are warm forward times. They exclude service queues and network traffic.
    ""","transfer_settings model_settings gn_prefix_curves gn_prefix_estimates zoo_transport",kind="dense")


def testing(b):
    policies=[]
    for p,name in (("uniform","Uniform draw"),("minimum","Smallest"),("maximum","Largest"),
                   ("extremes","Both extremes"),("boundary","Boundary"),("path","Execution path")):
        q=one("frontier_decisions",target="relative",policy=p,subset="review",budget=2)
        assert q["n"]=="39" and q["harm"]=="10"
        policies.append((name,*(fmt(one("frontier_decisions",target="relative",policy=p,subset="review",
                                    budget=k)["located"]) for k in (1,2,5)),fmt(q["seconds"],1)))
    high=view("later","extremes")
    assert (high["covered"],high["located"])==("3.5","1.5")
    case=one("augment_panels",pr=11053)
    assert (case["panel"],case["losses"],case["first_reject"])==("18","4","2")
    assert len(rows("augment_sum_panels",sample="framework",strict_both=1))==4
    gates=one("ort_gates",phase="graph",pr=11053,gate="public")
    assert gates["examples"]=="18"
    for policy,cost,time in (("observed",6,2),("extremes",5,5)):
        assert float(one("framework_policies",phase="graph",subset="all",policy=policy,budget=2)["located"])==cost
        assert float(one("fw_budget_limits",panel="locked",policy=policy,limit="0.1")["located"])==time
    b.add("decisions","testing","What should a maintainer test before merging?",f"""
    **A counterexample can disappear in the average.** For ONNX Runtime {link("ort",11053,"#11053")}, all 18 published sizes improved on our A100. Four of 16 additional inputs regressed. Adding the worst input at **{fmt(case["maximum"])}× its parent latency** still left a {fmt(case["one"],3)}× geometric mean speedup in the screen. The project reported a customer slowdown in {link("ort",11187,"#11187")}. Those inputs remain unknown.

    **Can better input selection suffice?** In the separate extension, eight changes passed both published and local panels using a mean speedup of at least 1.10× and a 20% per-input cap. Five regressed elsewhere. For four, all 65,535 nonempty subsets of 16 extra tests, when added to the original panel, preserved a 1.10× gain by both geometric mean and summed median time. Checking individual tests exposed the losses.

    ### With two more operator tests per PR

    For 39 later passes, stop at the first alarm in a list of 16 extra tests. Count a hit only if that input confirms twice. Values count changes located out of ten. Random draws use exact expectations without replacement.

    {tab("Order|One test|Two|Five|Seconds at two",policies)}

    Seconds cover screening across 39 PRs. On the separate OneFlow and Paddle panel, grouping by observed launches locates six of eight with two tests, but only two with 100 ms per PR including capture. Extreme sizes locate five under both budgets. **No order consistently wins.**

    ### Selecting a deployment is only the first step

    Four of seven later admitted PRs studied in models have a model regression. In retrospective replay, testing two deployments per PR by extreme operator size reaches an expected 3.50 of those four. Requiring a local slowdown above 20% on the same deployment locates only 1.50. All seven slower settings of PyTorch [#144679](https://github.com/pytorch/pytorch/pull/144679) fall below this local threshold.

    **Before merging**, record the actual path and workload, cover changed branches on both sides of boundaries, confirm warnings on the same inputs and measure the intended replacement scope. We fixed the software and locked the SM clock at 1,215 MHz on one A100-SXM4-40GB. Other devices remain untested.
    ""","augment_panels augment_sum_panels AUGMENT.md frontier_decisions deployment_budget_summary deployment_warning_settings framework_policies fw_budget_limits",kind="dense")


def assemble():
    b=Book(english=True)
    generalization(b)
    controls(b)
    impact(b)
    testing(b)
    return b


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--preview",type=Path)
    args=cli.parse_args()
    result=assemble()
    result.save(args.preview/MD.name if args.preview else MD)
    render(result,args.preview/PDF.name if args.preview else PDF,proof=args.preview)
