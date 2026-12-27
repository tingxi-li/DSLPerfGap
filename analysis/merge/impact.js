(() => {
"use strict"
const el = id => document.getElementById(id)
const all = JSON.parse(el("dataset").textContent)
const labels = {faster:"耗时下降",slower:"耗时上升",inside:"幅度在范围内",unresolved:"区间跨线",
                unstable:"旧基线不稳",invalid:"数值未通过",measured:"有效"}
const roles = {zero:"假设无变化",aa:"重复旧模型",first:"首处",last:"末处",middle:"中间",
               quarter:"前四分之一",half:"前一半",even:"偶数层",all:"全部已测"}
const notes = {
  sites:"局部行按调用形状合并，只重放每种形状首次出现的真实张量。次数是该形状每次前向的调用次数。",
  awq:"独立测量的是打包权重的反量化。局部矩阵形状为打包后的维度。模块计时涵盖实际分支。默认路径在 256 个 token 起切到反量化。",
  lm_scope:"测量中间层的真实输入。模块包括 MLP 或归一化及其后续 MLP。解码保留 128 个历史 token，预填充用单条文本。",
  lookup:"局部只列真实索引，对应首个词嵌入位置。其他索引分布另见算子表。",
  air_model:"比较给定模型和上下文中的 Top‑P 归一化。保留 p = 1 调用，未计入随机采样。",
  kv_history:"固定总长度，按查询长度调整已有历史。分列只读注意力和本步写入再读取。历史预先设置。",
  attention_scope:"使用提取版内核复现。与 Git 版使用相同的模型和工作负载，不可计为另一条独立改动。"
}
const auxiliary = new Set(["trim","value","both","key","guard","specialized","hybrid"])
const margins = {half:0.5,material:1,double:2}
const group = v => v.pr+"."+v.study
const id = v => [v.study,v.pr,v.model,...Object.values(v.coordinates)].join("/")
const settings = new Map(all.map(v=>[id(v),v]))
const node = (tag,cls,text) => {
  const x=document.createElement(tag)
  if (cls) x.className=cls
  if (text!==undefined) x.textContent=text
  return x
}
const span = (cls,text) => node("span",cls,text)
const button = (text,action) => {
  const b=node("button","",text)
  b.type="button"
  b.onclick=action
  return b
}
function table(holder,head,body,chosen="") {
  const t=node("table")
  const tr=t.createTHead().insertRow()
  for (const h of head) {
    const th=node("th","",h)
    th.scope="col"
    tr.append(th)
  }
  const tb=t.createTBody()
  for (const row of body) {
    const r=tb.insertRow()
    if (row[0].id && row[0].id===chosen) r.className="selected"
    for(const v of row) {
      const cell=r.insertCell()
      if (v instanceof HTMLElement) cell.append(v)
      else cell.textContent=v
    }
  }
  const box=node("div","tablebox")
  box.append(t)
  el(holder).replaceChildren(box)
}
const formatter=new Intl.NumberFormat("zh-CN",{maximumFractionDigits:2,minimumFractionDigits:2})
const fmt=x=>formatter.format(x)
const signed=x=>(x>=0?"+":"−")+fmt(Math.abs(x))
const cent=x=>100*(x-1)
const pct=x=>signed(cent(x))+"%"
const interval=(a,b)=>pct(a)+" 至 "+pct(b)
const tag=p=>p[el("reference").value+"_"+el("margin").value]
const primary=v=>v.points.find(p=>p.primary)
const label=p=>span(tag(p),labels[tag(p)])
const pair=p=>el("reference").value==="main"?[p.lo,p.hi]:[p.lower,p.upper]
const intervalOf=p=>interval(...pair(p))
const spanFlag=p=>p?span(tag(p),pct(p.ratio)):"—"
const options=(k,items,value)=>{
  const box=el(k)
  const mapped=new Map(items)
  box.replaceChildren(...Array.from(mapped,([code,title])=>new Option(title,code)))
  if (mapped.has(value)) box.value=value
}
const examples=[
  ["GroupNorm · 首处与全网",v=>v.pr===1112 && v.model==="resnet" && v.coordinates.size==="288" && v.coordinates.batch==="1"],
  ["注意力 · 逐层累积",v=>v.study==="kv_history" && v.model==="tiny" && v.coordinates.length==="2048" && v.coordinates.chunk==="1"],
  ["SwiGLU · 局部与整模",v=>v.pr===29512 && v.model==="q3" && v.coordinates.tokens==="2048"],
  ["AWQ · 路径切换",v=>v.pr===63590 && v.model==="awq05" && v.coordinates.size==="255" && v.coordinates.op==="awq_default"]
]
const shortcuts=new Map()
for (const [title,test] of examples) {
  const row=all.find(test)
  if (!row) continue
  const b=button(title,()=>select(row))
  shortcuts.set(row,b)
  el("examples").append(b)
}
const scale = (v,room) => {
  const m=margins[el("margin").value]
  const a=v.points.flatMap(p=>[...pair(p).map(cent),cent(p.ratio)])
  let low=Math.min(-m*1.18,...a)
  let high=Math.max(m*1.18,...a)
  const pad=(high-low)*.075
  low-=pad
  high+=pad
  const incr=(high-low)/Math.max(2,Math.min(8,Math.floor(room/63)))
  const q=10**Math.floor(Math.log10(incr))
  const step=q*[1,2,2.5,5,10].find(n=>q*n>=incr-.0000001)
  const center=x=>100*(x-low)/(high-low)
  const left=x=>center(x)+"%"
  const width=(a,b)=>center(b)-center(a)+"%"
  const ticks=[]
  for(let i=Math.ceil(low/step);i<=Math.floor(high/step);i++) {
    const x=i*step
    const space=Math.min(center(x),100-center(x))*room/100
    if (x===0 || space>12+String(x).length*2.4)ticks.push(x)
  }
  return {left,width,ticks,m}
}
function plot(v) {
  const main=el("plot")
  const holder=node("div","tick-holder")
  main.replaceChildren(span("axis-name","替换范围 · 位置数"),holder,
                       span("axis-name num","耗时变化"),span("axis-name num","判定"))
  const room=holder.getBoundingClientRect().width
  const {left,width,ticks,m}=scale(v,room)
  function mark(parent,name,at,end) {
    const x=span(name)
    x.style.left=left(at)
    if (end!==undefined) x.style.width=width(at,end)
    parent.append(x)
    return x
  }
  for(const x of ticks) {
    const a=mark(holder,"tick",x)
    a.textContent=String(Number(x.toFixed(2))).replace("-","−")+"%"
  }
  let controls=false
  for(const p of v.points) {
    if (auxiliary.has(p.arm) && !controls) {
      main.append(node("div","subhead","机制对照"))
      controls=true
    }
    const title=p.label+" · "+p.n
    const cls=p.primary?" primary":""
    const row=node("div","paperrow"+cls)
    const line=node("div","marks "+tag(p))
    line.setAttribute("role","img")
    line.setAttribute("aria-label",title+"，区间 "+intervalOf(p))
    mark(line,"range",-m,m)
    for (const x of ticks) mark(line,x===0?"zero":"tickline",x)
    const [lo,hi]=pair(p).map(cent)
    mark(line,"interval",lo,hi)
    mark(line,p.primary?"dot main":"dot",cent(p.ratio))
    row.append(span("cell",title),line,span("cell num "+tag(p),pct(p.ratio)),
               span("cell num "+tag(p),labels[tag(p)]))
    main.append(row)
  }
}
function outputChecks(v,p) {
  const fails={ok:"通过",baseline:"旧基线未过",candidate:"替换后未过",both:"两侧均未过"}
  const captions={
    sites:"逐元素容差为 0.0001 × (1 + |旧值|)，分类和语言任务还检查首选结果。INT8 的参考为未量化模型。",
    lm_scope:"主门槛为相对旧版的 L2 误差不超过 0.005。逐元素检查单列，参考为未替换模型。",
    lookup:"两端都要求与原生查表模型输出逐值相等。",
    awq:"要求与旧管线逐值相等。另以独立解包后使用稠密投影的推理结果为参考。",
    air_model:"要求概率为非负数、概率和在容差内、logits 相同，并通过对旧版和排序参考的逐元素检查。"
  }
  const desc=captions[v.study]||"两端分别对原生 SDPA 检查相对 L2 误差 ≤ 0.005，另检查指定布局对照。首选结果仅与 SDPA 比较。"
  const note=el("quality-note")
  const exact=p.held_exact==="1"?"逐值相等":p.held_strict==="1"?"通过逐元素检查":"未通过逐元素检查"
  const status=tag(p)==="invalid"?"。仅展示原始计时，不判定性能方向。":
     tag(p)==="unstable"?"。两次旧版计时相差过大，暂不判定方向。":"。"
  note.replaceChildren("全换数值检查　筛查轮"+fails[p.screen]+"，确认轮"+fails[p.held]+"。新旧输出"+exact+status)
  const count=(n,t)=>t?n+" / "+t:"—"
  const ratio=x=>x===""?"—":Number(x)===0?"0":Number(x).toPrecision(3)
  const ok=x=>x==="1"?"是":"否"
  table("accuracy",["范围","筛查轮","旧失败","重复旧失败","替换失败","逐值相等","逐元素通过",
       "对旧 L2","旧对参考 L2","替换对参考 L2","对旧首选变化","对参考首选变化"],
    v.points.map(t=>[t.label,fails[t.screen],t.held_old_fail,t.held_aa_fail,t.held_candidate_fail,
         ok(t.held_exact),ok(t.held_strict),ratio(t.held_pair_l2),ratio(t.held_old_l2),ratio(t.held_ref_l2),
         count(t.held_top_changed,t.held_top_total),count(t.held_ref_changed,t.held_ref_total)]))
  el("accuracy").append(node("p","caption",desc+" 除筛查列，其余按两个确认进程共 12 个请求或批次汇总。失败按请求数，逐元素与逐值均与旧版比较，L2 为最大相对误差。首选变化按实际检查过的输出个数计算。未记录的比较用横线表示。"))
}
function mainResult(v) {
  const p=primary(v)
  outputChecks(v,p)
  el("heading").textContent=v.title+" · "+v.input
  el("origin").href=v.url
  el("origin").textContent=v.label+" #"+v.pr+" ↗"
  const n=v.n
  const scope=v.study==="awq"?"候选投影 "+n+" 处，全换调用改动后的反量化 "+v.active+" 次":"全部符合条件的位置共 "+n+" 处"
  el("intro").textContent="全旧路径耗时 "+fmt(v.scale)+" μs。"+scope+"。"
  el("status").replaceChildren(span("stamp","全换"),node("strong",tag(p),pct(p.ratio)),
    span(tag(p),labels[tag(p)]),"　区间 "+intervalOf(p))
  plot(v)
  el("scale-note").textContent="向左表示更快，向右表示更慢。菱形代表全换。灰带为 "+el("margin").selectedOptions[0].textContent+
    "。各行均与全旧模型比较。重复旧模型在两轮中分别偏离 "+pct(v.aa1)+" 和 "+pct(v.aa2)+"。"
  let note=""
  if (v.study==="awq" && v.active===0) note="当前分支绕过本次改动。下方独立测量只能说明如果调用反量化会发生什么。"
  if (v.pr===4733) note="该版本的旧路径有冗余尾部工作。仅作诊断，不能把这里的差异推广到正常的起点。"
  if (v.pr===20331) note="使用受控的 W8A8 管线，激活量化输入为 FP32。单独报告实际部署精度下的结果。"
  if (v.pr===1112) note="宽度规则只在组内元素数不超过 8192 时改用新路径。对照行的位置数按实际替换计划统计。"
  if (v.pr===16828) note="偶数层从第 0 层开始。恢复旧 V 保留新算法，仅换回 V 的布局。历史的初始构造不计时。"
  el("model-note").textContent=note
  el("model-note").hidden=!note
  table("details",["范围","主基线 1","主基线 2","重复基线 1","重复基线 2","当前区间","逐条剔除¹","每条均满足¹"],
    v.points.map(p=>[p.label,pct(p.ratio1),pct(p.ratio2),pct(p.alt1),pct(p.alt2),intervalOf(p),
      span(p.without_one,labels[p.without_one]),span(p.every,labels[p.every])]))
  el("details").append(node("p","caption","¹ 两列都固定用两份旧基线和 ±1%。逐条剔除每次少用一个请求重算区间。最后一列比较所有请求的中位数与阈值。"))
}
function chain(v) {
  const m=v.matched
  const src=({native:"E",cohort:"A",history:"B",dispatch:"C"})[m.frame]
  const provenance=m.model_source==="extracted"?"公开提取版":"Git 版本"
  const old=m.local_duplicate==="1"?"两份旧基线":"一份旧基线"
  const labels3={...labels,other:"未确认大变化",bypass:"当前分支未调用",eligible:"可比较"}
  const bypass=m.status==="bypass"
  const loss=m.outside_harm==="True"?"有确认回归":"没有确认回归"
  el("source-note").textContent="RQ1 的 "+src+" 组开发输入加速 "+fmt(+m.development)+"×，"+
    (m.admitted==="1"?"通过":"未通过")+"模拟门槛，额外测试中"+loss+"。模型使用"+provenance+"。开发输入与下面的模型输入分开测量。"
  const series=[["local",bypass?"未调用 · 单测":"单测位置 "+(+m.site+1)],["one","仅换该处 · 整模"]]
  if (v.n>1) series.push(["full","全换 · 整模"])
  else series[1][1]="唯一位置 · 整模"
  table("matched",["比较","配对差值 μs","耗时变化","区间包络","固定判据"],
    series.map(([k,title])=>[title,signed(+m[k+"_delta"]),pct(+m[k+"_ratio"]),
      interval(+m[k+"_lo"],+m[k+"_hi"]),span(m[k],labels3[m[k]])]))
  const msg=[]
  if (m.status!=="eligible") msg.push(labels3[m.status]+"，不计入三阶段比较。")
  else {
    if (v.n>1) msg.push("从一处扩到全部，按块内差值估计再变化 "+signed(+m.extra_us)+" μs，占全旧时间 "+
      signed(+m.extra_pp)+" 个百分点（"+signed(+m.extra_lo)+" 至 "+signed(+m.extra_hi)+"）。")
    for(const [k,txt] of [["diluted","局部大变化被稀释到 ±1% 内"],["accumulated","多处累积越过 1 个百分点"],
                     ["reversed","单处与全换方向相反"],["local_to_all","单测与全换方向相反"]]) {
      if (m[k]==="1") msg.push(txt+(m["every_"+k]==="1"?"，逐请求检查整模后仍成立。":"，逐请求检查整模时未全部满足。"))
    }
    if (m.local2!==m.local) msg.push("若还要求两轮单测差值至少 2 μs，局部变化不再通过。")
  }
  el("relative").textContent=msg.join("")
  el("relative").hidden=msg.length===0
  el("chain-note").textContent="单测使用"+old+"，加速要求超过 1.10×，回归要求耗时增加超过 20%。整模用两份旧基线和 ±1%。调用序号从 1 开始。三阶段都要求包含筛查轮的数值检查。"
  el("adopt").hidden=!v.stock.length
  if (v.stock.length) {
    const name={old:"全旧",all:"全换",guard:"宽度规则",specialized:"尺寸特化"}
    table("stock",["使用路径","原生 μs","耗时变化","对原生的区间","±1% 判定"],
      v.stock.map(r=>[name[r.arm],fmt(+r.old_us),pct(+r.ratio),interval(+r.lower,+r.upper),
        span(r.decision,labels[r.decision])]))
  } else el("stock").replaceChildren()
}
function local(v) {
  el("op-label").textContent="独立算子计时前触及 256 MiB 缓冲区"
  el("op-note").textContent=notes[v.study]
  table("local",["阶段及输入","出现次数","旧版 μs","新版 μs","耗时变化","主基线区间","数值检查"],
    v.op.map(u=>[u.name,u.count??"—",fmt(u.old_us),fmt(u.new_us),pct(u.ratio),interval(u.lower,u.upper),
      u.valid?(u.exact==="1"?"逐值相等":"通过门槛"):span("invalid","未通过")]))
  el("forecasting").hidden=v.forecast.length===0
  if (!v.forecast.length) {
    el("forecast").replaceChildren()
    return
  }
  table("forecast",["筛查时替换","位置数","预估全换变化","绝对误差 · 百分点","最坏误差 · 百分点","计时与数值"],
    v.forecast.map(f=>{
      const show=f.status==="measured"
      return [roles[f.scope],f.k,show?signed(f.estimate)+"%":"—",show?fmt(f.err):"—",show?fmt(f.worst):"—",
              span(f.status,labels[f.status])]
    }))
}
let current,collection=[]
function matrix(v) {
  const counts=Object.fromEntries(Object.keys(labels).map(k=>[k,0]))
  const multiple=v.n>1
  const names=["模型与工作负载","执行 / 候选",...(multiple?["首处","前一半"]:[]),"全换","全换判定","区间"]
  const body=collection.map((u,i)=>{
    const p=primary(u)
    const a=button(u.title+" · "+u.input,()=>{
      select(u)
      el("choice").scrollIntoView({block:"start"})
      el("setting").focus({preventScroll:true})
    })
    a.id="setting-"+i
    if (u===v) a.setAttribute("aria-current","true")
    const find=(...names)=>u.points.find(x=>names.includes(x.arm))
    counts[tag(p)]++
    const subset=multiple?[spanFlag(find("first","first1")),spanFlag(find("half","first"+Math.floor(u.n/2)))]:[]
    return [a,u.active+" / "+u.n,...subset,spanFlag(p),label(p),intervalOf(p)]
  })
  const include=Object.entries(counts).filter(([,n])=>n).map(([k,n])=>labels[k]+" "+n)
  el("pool").textContent=collection.length+" 个设置中，全换判定为 "+include.join("、")+"。点击任一行的设置名称查看详情。"
  table("matrix",names,body,"setting-"+collection.indexOf(v))
}
function render() {
  const v=current
  for (const [row,b] of shortcuts) b.setAttribute("aria-pressed",String(v===row))
  mainResult(v)
  chain(v)
  local(v)
  matrix(v)
}
function select(v,write=true) {
  current=v
  collection=all.filter(r=>group(r)===group(v))
  el("change").value=group(v)
  options("model",collection.map(u=>[u.model,u.title]),v.model)
  options("setting",collection.filter(u=>u.model===v.model).map(u=>[id(u),u.input]),id(v))
  render()
  if (write) {
    const hash=[id(v),el("margin").value,el("reference").value].join("~")
    if(location.hash!=="#"+hash)location.hash=hash
  }
}
function restore() {
  const [key,band,mode]=location.hash.slice(1).split("~")
  el("margin").value=Object.hasOwn(margins,band)?band:"material"
  el("reference").value=mode==="main"?mode:"both"
  select(settings.get(key)||shortcuts.keys().next().value||all[0],false)
}
function exportCSV() {
  const heads=["study","pr","model","workload","eligible","active","aa1","aa2","url",...Object.keys(current.points[0]),...Object.keys(current.matched).map(k=>"matched_"+k)]
  const quote=v=>'"'+String(v).replaceAll('"','""')+'"'
  const body=collection.flatMap(v=>v.points.map(p=>[v.study,v.pr,v.model,v.input,v.n,v.active,v.aa1,v.aa2,v.url,...Object.values(p),...Object.values(v.matched)]))
  const raw=[heads,...body].map(row=>row.map(quote).join(",")).join("\r\n")
  const url=URL.createObjectURL(new Blob(["\uFEFF"+raw+"\r\n"],{type:"text/csv;charset=utf-8"}))
  const link=node("a")
  link.download=current.study+"-"+current.pr+".csv"
  link.href=url
  link.click()
  setTimeout(()=>URL.revokeObjectURL(url),1200)
}
function activateStudy(view){
  for(const btn of el("views").querySelectorAll("button[aria-controls]")){
    const visible=btn.id==="view-"+view
    btn.setAttribute("aria-pressed",String(visible))
    el(btn.getAttribute("aria-controls")).hidden=!visible
  }
}
%%crossjs%%
%%mixjs%%
%%warningjs%%
%%prefixjs%%
options("change",all.map(v=>[group(v),v.label+" · #"+v.pr]))
el("change").onchange=()=>select(all.find(v=>group(v)===el("change").value))
el("model").onchange=()=>select(collection.find(v=>v.model===el("model").value))
el("setting").onchange=()=>select(settings.get(el("setting").value))
el("margin").onchange=el("reference").onchange=()=>select(current)
el("csv").onclick=exportCSV
el("coverage").textContent=all.length+" 个整模设置来自 "+new Set(all.map(v=>v.pr)).size+
  " 个有目的选取的 PR。分页注意力按 Git 原版和提取版分列。这些设置共享模型、输入和实现，不能据此估计一般 PR 的回归率。"
window.addEventListener("hashchange",()=>{
  if(location.hash.startsWith("#gn~") && prefixStudy.available)return prefixStudy.restore()
  if(location.hash.startsWith("#warn~") && warnings.available)return warnings.restore()
  if(location.hash.startsWith("#grid~"))return restoreMap()
  if(location.hash.startsWith("#mix~") && mix.available)return mix.restore()
  if(el("position-study").hidden||location.hash.slice(1).split("~")[0]!==id(current)||
     !location.hash.endsWith("~"+el("margin").value+"~"+el("reference").value)){
    switchView(false)
    restore()
  }
})
window.addEventListener("resize",()=>{if(!el("position-study").hidden)plot(current)})
restore()
if(location.hash.startsWith("#grid~"))restoreMap()
if(location.hash.startsWith("#mix~") && mix.available)mix.restore()
if(location.hash.startsWith("#warn~") && warnings.available)warnings.restore()
if(location.hash.startsWith("#gn~") && prefixStudy.available)prefixStudy.restore()
})()
