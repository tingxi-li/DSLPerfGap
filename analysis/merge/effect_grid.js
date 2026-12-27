// Included in impact.js to reuse tables, labels, accessors and navigation.
const gridData=JSON.parse(el("gridset").textContent)
const short={faster:"变快",slower:"变慢",unresolved:"跨线",inside:"范围内",other:"未达门槛"}
const groups={eligible:"可比较",bypass:"分支绕过",unstable:"基线不稳",invalid:"数值未通过"}
const effects={diluted:"单处稀释",diluted_all:"全换稀释",accumulated:"多处累积",
               reversed:"单处与全换反转",local_to_all:"单测与全换反转",local_to_one:"单测与单处反转"}
const gates={pass:"通过，附加未确认回归",harm:"通过，附加确认回归",below:"未通过开发输入"}
const names={local:"单测",one:"单处",full:"全换"}
const context={
  distinct:"首批主分析用 CUDA Graph 事件计时，每轮 6 条请求。保留 Git 版分页注意力，去掉相同改动的提取版和 #4733 诊断对照。共 12 个 PR。",
  released:"复核首批主分析，分页注意力改用公开提取版。仍移除 #4733 诊断对照。整模每轮 6 条请求，用 CUDA Graph 事件计时。",
  first:"首批用 CUDA Graph 事件计时，每轮 6 条请求。分页注意力的历史版和提取版分别计设置，同一个 PR 只计一次。一个模型可贡献多种形状、路径和批量。",
  later:"扩展组保留各实验的计时方式。T5 只计解码器打分，GAT 含图副本，显式 Softmax 包含所需转换，分页注意力包含当步写入。重复精度和工作负载都不增加 PR 数。"
}
const hints={
  zoo_replay:"首个实际执行的 Tile。整模含同步派发，T5 仅计解码器打分。",
  guard:"只换第一个 GroupNorm 或全网替换。非正方形为压力输入。",
  flat:"单测匹配首个 LayerNorm。紧排设置改变了参数存储，不能代表所有原生模型。",
  score_path:"使用显式注意力，包含 Softmax 所需转换。默认 SDPA 分支另测。",
  score_fp:"FP32 补充实验。使用显式注意力，包含 Softmax 所需转换。",
  backend:"模型调用历史分页注意力实现，包括本步写入和读出。没有服务排队。",
  gat:"局部计首个 CSR 指针转换。模型使用适配权重，前向计时含同步，副本为互不连接的图。"
}
const byCount=z=>new Set(z.map(x=>x.url)).size
const fullStates=["faster","inside","unresolved","slower"]
const series=()=>el("series").value
const floor=()=>el("which-floor").value==="floor"
const keyAt=p=>p==="local" && floor()?"local2":p
const matches=(x,k)=>x[(floor()?"floor_":"")+k]==="1"
const limits=10
let selection="eligible", subset=[], page=0, selectedCase=""
const controls=["series","which-pr","which-gate","which-floor","compare","which-sort","where"]
function inSeries(x) {
  if(series()==="later"||series()==="first")return x.series===series()
  return x.series==="first"&&x.pr!=="4733"&&
    (x.pr!=="16828"||x.study===(series()==="distinct"?"kv_history":"attention_scope"))
}
function installPr(keep="all") {
  const counts=gridData.filter(inSeries)
  const titles=new Map()
  for(const x of counts){
    const label=x.pr==="16828"?"分页注意力":x.op
    titles.set(x.pr,label+" · #"+x.pr)
  }
  options("which-pr",[["all","全部 "+titles.size+" 个 PR"],...titles],keep)
  el("group-context").textContent=context[series()]
}
function filtered(){
  const pr=el("which-pr").value, g=el("which-gate").value
  const mode=el("where").value
  return gridData.filter(x=>inSeries(x)&&(mode==="all"||(mode==="one"&&x.active===1)||(mode==="many"&&x.active>1))&&(pr==="all"||x.pr===pr)&&
    (g==="all"||x.gate===g||(g==="entered"&&x.gate!=="below")))
}
function selectGroup(key){
  selection=selection===key?"eligible":key
  selectedCase=""
  page=0
  updateGrid()
  const slot=Array.from(document.querySelectorAll("[data-choice]")).find(x=>x.dataset.choice===selection)
  if(slot)slot.focus({preventScroll:true})
}
function optionButton(k,txt,z) {
  const b=button(txt+" "+z.length,()=>selectGroup(k))
  b.dataset.choice=k
  b.disabled=!z.length
  b.setAttribute("aria-pressed",String(selection===k))
  b.title=z.length+" 个设置，涉及 "+byCount(z)+" 个 PR"
  return b
}
function makeMap(options) {
  const list=options.eligible
  const [source,dest]=el("compare").value.split("-")
  const t=node("table")
  t.setAttribute("aria-label",names[source]+"到"+names[dest]+"的设置数和 PR 数")
  const top=t.createTHead().insertRow()
  const corner=node("th","",names[source]+" ↓")
  corner.append(node("br"),span("",names[dest]+" →"))
  top.append(corner)
  for(const k of fullStates) {
    const th=node("th")
    th.append(span(k+" label",short[k]))
    th.scope="col"
    top.append(th)
  }
  const body=t.createTBody()
  const starts=source==="local"?["faster","other","slower"]:fullStates
  for(const from of starts){
    const row=body.insertRow()
    const head=node("th")
    head.append(span(from+" label",short[from]))
    head.scope="row"
    row.append(head)
    for(const to of fullStates){
      const k=from+"_"+to
      const z=list.filter(x=>x[keyAt(source)]===from&&x[dest]===to)
      options[k]=z
      const b=optionButton(k,"",z)
      b.replaceChildren(span("",String(z.length)),span("",byCount(z)+" PR"))
      b.setAttribute("aria-label",names[source]+short[from]+"，"+names[dest]+short[to]+"，"+b.title)
      b.style.setProperty("--shade",to==="faster"?"var(--good)":to==="slower"?"var(--bad)":"var(--mid)")
      b.style.setProperty("--intensity",String(5+22*Math.sqrt(z.length/Math.max(list.length,1)))+"%")
      row.insertCell().append(b)
    }
  }
  el("transitions").replaceChildren(t)
}
function updateGrid(write=true) {
  const base=filtered()
  const pool={}
  for(const k of Object.keys(groups))pool[k]=base.filter(x=>x.status===k)
  makeMap(pool)
  for(const k of Object.keys(effects))pool[k]=pool.eligible.filter(x=>matches(x,k))
  if(!Object.hasOwn(pool,selection))selection="eligible"
  for(const [set,labels] of [["gate-filter",groups],["phenomena",effects]]){
    el(set).replaceChildren(...Object.entries(labels).map(([k,txt])=>optionButton(k,txt,pool[k])))
  }
  const sort=el("which-sort").value
  const diff=x=>Math.abs(+x[sort]-(sort.endsWith("ratio")?1:0))
  subset=pool[selection].sort((a,b)=>diff(b)-diff(a)||a.case.localeCompare(b.case,"en"))
  const [from,to]=selection.split("_")
  const title=groups[selection]||effects[selection]||short[from]+" → "+short[to]
  el("map-count").textContent=title+" · "+subset.length+" 个设置，涉及 "+byCount(subset)+" 个 PR。当前分组筛选后共 "+base.length+" 个设置。"
  const choice=subset.findIndex(x=>x.case===selectedCase)
  page=choice>=0?Math.floor(choice/limits):Math.max(0,Math.min(page,Math.ceil(subset.length/limits)-1))
  showRows(choice>=0?choice:page*limits,write)
}
function showRows(picked,write=true) {
  el("download-grid").disabled=!subset.length
  el("paging").hidden=subset.length<=limits
  el("picked").hidden=!subset.length
  if(!subset.length) {
    el("cross-data").replaceChildren(node("p","caption","该组合没有记录。可更改上方筛选条件。"))
    selectedCase=""
  } else {
    const x=subset[picked]
    selectedCase=x.case
    const start=page*limits,end=Math.min(subset.length,start+limits)
    const rows=subset.slice(start,end).map((t,i)=>{
      const b=button(t.op+" · #"+t.pr+" · "+t.title,()=>{
        showRows(i+start)
        el("picked").focus({preventScroll:true})
        el("picked").scrollIntoView({block:"nearest"})
      })
      b.id="show-row-"+(i+start)
      if(t===x)b.setAttribute("aria-current","true")
      b.append(node("small","",t.input))
      const good=t.status==="eligible"
      const cell=k=>span(good?t[keyAt(k)]:"inside",pct(+t[k+"_ratio"]))
      const verdict=good?span(t.full,short[t.full]):span(t.status,groups[t.status])
      return [b,t.active+" / "+t.sites,cell("local"),cell("one"),cell("full"),
        t.sites>1?signed(+t.extra_pp):"—",verdict]
    })
    table("cross-data",["改动、模型与输入","执行 / 候选","单测","单处","全换","增量 · 百分点","全换判定"],
          rows,"show-row-"+picked)
    el("shown-rows").textContent=(start+1)+"–"+end+" / "+subset.length
    el("prev-rows").disabled=start===0
    el("next-rows").disabled=end===subset.length
    focusCase(x)
  }
  if(write)saveMap()
}
function focusCase(x){
  const show=x.status==="eligible"
  el("picked-title").textContent=x.title+" · "+x.input
  el("picked-link").href=x.url
  el("review-link").href="merge-explorer.html#review~"+x.url.slice(19)
  el("picked-link").textContent=x.op+" · #"+x.pr+" ↗"
  const clock=x.timer==="host"?"主机同步计时":"GPU 事件计时"
  el("picked-scope").textContent="RQ1 "+x.frame+" 组"+gates[x.gate]+"。"+(hints[x.study]||notes[x.study])+
    " 每轮单测 "+x.local_inputs+" 条输入，整模 "+x.requests+" 条，整模用"+clock+"。"
  const data=["local","one","full"].filter(k=>k!=="full"||x.sites>1).map(k=>{
    const s=x[keyAt(k)]
    const label=k==="local"?"单测 · 位置 "+x.site:k==="one"?(x.sites===1?"唯一位置 · 整模":"单处 · 整模"):"全换 · 整模"
    return [label,fmt(+(k==="local"?x.ref_local_us:x.ref_model_us)),signed(+x[k+"_delta"]),
      pct(+x[k+"_ratio"]),interval(+x[k+"_lo"],+x[k+"_hi"]),
      show?span(s,short[s]):"—"]
  })
  if(x.sites>1)data.push(["单处至全换","—",signed(+x.extra_us),signed(+x.extra_pp)+" 点",
                           signed(+x.extra_lo)+" 至 "+signed(+x.extra_hi)+" 点","—"])
  table("picked-numbers",["阶段","旧版 μs","差值 μs","耗时变化","区间包络","判定"],data)
  const lines=[]
  if(show){
    const current=Object.keys(effects).filter(k=>matches(x,k))
    lines.push(current.length?"符合"+current.map(k=>effects[k]).join("、")+"。":"未确认上列现象。")
    if(x.local!==x.local2)lines.push("单测的最小绝对差值为 "+fmt(+x.min_us)+" μs，增加 2 μs 门槛会改变判定。")
  }else lines.push(groups[x.status]+"，只保留实测数值。")
  if(x.duplicate!=="1")lines.push("单测只有一份旧基线。")
  if(x.sites>1)lines.push("增量单位为整模耗时的百分点。")
  el("picked-note").textContent=lines.join("")
  el("more-positions").hidden=x.series!=="first"
  el("more-positions").onclick=()=>openPositions(settings.get(x.case))
}
function saveMap(){
  const key=["grid",...controls.map(k=>el(k).value),selection,selectedCase].join("~")
  if(location.hash.slice(1)!==key)history.replaceState(null,"","#"+key)
}
function switchView(map){
  activateStudy(map?"grid":"pos")
}
function openPositions(v){
  switchView(false)
  select(v)
  el("choice").scrollIntoView({block:"start"})
  el("change").focus({preventScroll:true})
}
function restoreMap(){
  const keys=location.hash.slice(1).split("~")
  switchView(true)
  for(const [i,control] of controls.entries()){
    if(control==="which-pr")installPr()
    const field=el(control)
    field.value=keys[i+1]||""
    if(!field.value)field.selectedIndex=0
  }
  selection=keys[controls.length+1]||"eligible"
  selectedCase=keys[controls.length+2]||""
  page=0
  updateGrid(false)
}
function exportGrid(){
  if(!subset.length)return
  const heads=[...Object.keys(subset[0]),"selected_floor","selection","compare","panel","placement_filter"]
  const quote=v=>'"'+String(v).replaceAll('"','""')+'"'
  const raw=[heads,...subset.map(x=>[...Object.values(x),el("which-floor").value,selection,el("compare").value,series(),el("where").value])].
      map(r=>r.map(quote).join(",")).join("\r\n")
  const url=URL.createObjectURL(new Blob(["\uFEFF"+raw+"\r\n"],{type:"text/csv;charset=utf-8"}))
  const a=node("a")
  a.href=url
  a.download="transfer-"+series()+".csv"
  a.click()
  setTimeout(()=>URL.revokeObjectURL(url),1200)
}
el("view-pos").onclick=()=>{switchView(false);select(current)}
el("view-grid").onclick=()=>{switchView(true);updateGrid()}
el("prev-rows").onclick=()=>{page--;showRows(page*limits)}
el("next-rows").onclick=()=>{page++;showRows(page*limits)}
el("download-grid").onclick=exportGrid
el("reset-group").onclick=()=>{
  for(const c of controls.slice(1))el(c).selectedIndex=0
  page=0
  selectedCase=""
  selection="eligible"
  updateGrid()
}
for(const c of controls)el(c).onchange=()=>{
  if(c==="series")installPr()
  if(c!=="which-sort")selection="eligible"
  page=0
  selectedCase=""
  updateGrid()
}
installPr()
