// Reuse the development admission and per-input labels. All gates below have the full screen.
const aggregateRules=[
  ["mean","几何平均"],
  ["sum","耗时求和"],
  ["maximum","逐项无报警"],
  ["mean_guard","几何平均 + 无报警"],
  ["sum_guard","耗时求和 + 无报警"],
  ["every","逐项达标"]
]
const allChanges=subjects.filter(p=>p.series!=="check")
const fullInputs=allChanges.length===174&&new Set(allChanges.map(p=>p.evidence.url)).size===174
let summaryGate="mean"
function initSummary(){
  const scopes=[["sample","当前样本组"]]
  if(joint)scopes.unshift(["review","I–M 的 52 项"])
  if(fullInputs)scopes.unshift(["inventory","全部 174 项（按 PR 去重）"])
  opts($("agg-scope"),scopes)
  $("agg-scope").addEventListener("change",drawSummary)
  $("agg-list").addEventListener("change",drawSummary)
  $("full-screen").addEventListener("toggle",drawSummary)
  $("go-all").addEventListener("click",()=>{
    $("full-screen").open=true
    drawSummary()
    $("agg-scope").focus({preventScroll:true})
    $("aggregation").scrollIntoView({block:"start"})
  })
}
function compareSummaries(p){
  const input=p.held
  const sorted=input.slice().sort((a,b)=>b.time[0][0]-a.time[0][0]||a.i-b.i)
  const largest=sorted[0]
  const meanSpeed=input.length===1?1/largest.time[0][0]:Math.exp(-mean(input.map(z=>Math.log(z.time[0][0]))))
  const totalSpeed=sum(input.map(z=>z.time[0][3]))/sum(input.map(z=>z.time[0][4]))
  const maximum=!input.some(z=>z.alarm)
  const avg=meanSpeed>=state.gain, total=totalSpeed>=state.gain
  const every=largest.time[0][0]<=1/state.gain
  const confirmed=input.every(z=>z.time.slice(1).every(t=>t[2]<=1/state.gain))
  return {p,largest,meanSpeed,totalSpeed,confirmed,gate:{mean:avg,sum:total,maximum,
      mean_guard:avg&&maximum,sum_guard:total&&maximum,every}}
}
function jumpSummary(row){
  // Use the largest process-zero ratio even if another cell has stronger confirmation evidence.
  const p=row.p
  if(!belongs(p,state.sample))$("sample").value=p.series
  selected=p.uid
  focusId=row.largest.i
  redraw(true)
  const target=document.querySelector("#casegrid button[aria-pressed=true]")
  target.focus({preventScroll:true})
  target.scrollIntoView({block:"center"})
}
function drawSummary(){
  if(!$("full-screen").open||!state)return
  const scope=$("agg-scope").value
  const group=scope==="sample"?current.tests:allChanges.filter(p=>scope==="inventory"||later.includes(p.series))
                      .map(p=>simulate(p,state,true))
  const list=group.filter(p=>p.passed).map(compareSummaries)
  const loss=list.filter(t=>t.p.risk).length
  const n=sum(list.map(x=>x.p.held.length))
  const gate=fmt(state.gain,2)+"×", ceiling=fmt(100*(state.cut-1),0)+"%"
  const nOK=list.filter(t=>t.confirmed).length
  const src=scope==="sample"?info[state.sample][0]+"。":""
  $("agg-info").textContent=src+"按开发门槛放行 "+list.length+" 项，留出 "+fmt(n,0)+" 个输入。"+
       "其中 "+loss+" 项 PR 确认有回归，"+nOK+" 项在全部留出输入上都能确认达到 "+gate+" 加速。"+
       "沿用上方门槛，报警要求增时超过 "+ceiling+(state.floor?" 且超过 2 µs":"")+"。这里不限制输入个数。"
  $("agg-info").dataset.held=n
  $("agg-info").dataset.admitted=list.length
  $("agg-info").dataset.verified=nOK
  $("agg-rules").replaceChildren()
  for(const [k,label] of aggregateRules){
    const admitted=list.filter(t=>t.gate[k])
    const retained=admitted.length
    const leak=admitted.filter(t=>t.p.risk).length
    const blocked=list.length-retained-loss+leak
    const node=document.createElement("button")
    node.type="button"
    node.dataset.gate=k
    node.setAttribute("aria-pressed",String(k===summaryGate))
    const bar=x=>100*x/Math.max(list.length,1)
    node.innerHTML='<span>'+label+'</span><span aria-hidden="true" class="agg-bar"><i style="width:'+
      bar(retained-leak)+'%"></i><i style="width:'+bar(leak)+'%"></i></span>'+
      '<b>'+retained+'</b><b class="'+(leak?"bad":"")+'">'+leak+'</b><b>'+blocked+'</b>'
    node.setAttribute("aria-label",label+"，仍放行 "+retained+"，漏报 "+leak+"，误拦 "+blocked)
    node.addEventListener("click",()=>{
      summaryGate=k
      drawSummary()
      document.querySelector('#agg-rules [aria-pressed="true"]').focus({preventScroll:true})
    })
    $("agg-rules").append(node)
  }
  const view=$("agg-list").value
  const pass=t=>t.gate[summaryGate]
  const match=t=>view==="all"||(view==="miss"?pass(t)&&t.p.risk:!pass(t)&&!t.p.risk)
  const chosen=list.filter(match).sort((a,b)=>b.largest.time[0][0]-a.largest.time[0][0]||a.p.uid.localeCompare(b.p.uid))
  $("agg-chosen").textContent=aggregateRules.find(([k])=>k===summaryGate)[1]+"　·　"+chosen.length+" 项"
  $("agg-values").replaceChildren()
  $("agg-grid").hidden=!chosen.length
  $("agg-blank").hidden=!!chosen.length
  $("agg-blank").textContent=list.length?"当前规则与筛选下没有相符的改动。":"没有通过开发门槛的改动。"
  for(const row of chosen){
    const p=row.p, worst=row.largest
    const tr=document.createElement("tr")
    const a=document.createElement("button")
    a.type="button"
    a.dataset.subject=p.uid
    a.dataset.case=worst.i
    a.textContent=p.project+" #"+p.pr
    a.addEventListener("click",()=>jumpSummary(row))
    tr.insertCell().append(a)
    for(const v of [p.held.length,fmt(row.meanSpeed,3)+"×",fmt(row.totalSpeed,3)+"×",fmt(worst.time[0][0],3),
                     worst.label?"是":"否",pass(row)?"放行":"拦下",p.risk?"有":"无"]){
      tr.insertCell().textContent=v
    }
    $("agg-values").append(tr)
  }
}
