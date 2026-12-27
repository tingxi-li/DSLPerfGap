(() => {
"use strict"
const $ = id => document.getElementById(id)
const subjects = JSON.parse($('dataset').textContent)
const plans = ["minimum","maximum","extremes","boundary","path","uniform"]
const captions = ["最小优先","最大优先","两端交替","边界优先","路径优先","随机期望","QUICK"]
const methods = s=>s.budget==="quick"?plans.concat(["quick"]):plans
function order(a,b,j){return j===5?a.i-b.i:j===6?(a.quick||1e5)-(b.quick||1e5)||a.i-b.i:a.ranks[j]-b.ranks[j]}
const field = {table:"PR 表中尺寸",model:"模型尺寸",benchmark:"项目基准",pilot:"沿用先导输入",proxy:"研究代理输入",grid:"配置网格",dimensions:"公开尺寸"}
const later=["ggml","ort","aten","lanes","lm"]
const joint=later.every(k=>subjects.some(x=>x.series===k))
const review={
  ggml:["I · llama.cpp","CUDA 调用直接计时，每个改动按一项开发输入和 16 项留出输入审查。Cumsum #18362 只作诊断，Argsort #18930 已撤回。"],
  ort:["J · ONNX Runtime","20 项改动的 CUDA 图回放。主比较仅使用合并前后实现，每项的留出输入均为 16 个。另行诊断的修订和对照不计入。"],
  aten:["K · PyTorch 归一化","原始 ATen 历史中的 8 项落地改动，按单输入门槛和 16 项留出输入重放。包含偏移地址，不含另设的干预网格。"],
  lanes:["L · PyTorch 张量操作","7 项后续改动，每项在 16 个留出输入上复核。图回放覆盖直方图、累积求和、切片索引、深度卷积等操作。"],
  lm:["M · LMDeploy","8 项改动由同一账号提交。图回放覆盖 6 类操作，只有一项主开发输入来自项目的计时代码。"],
  ...(joint?{review:["I–M · 统一预算复核","每项改动各有 16 个留出输入。I 采用直接计时，J–M 采用图回放。按 PR 汇总用于检查预算决策，不能视作独立随机样本。"]}:{})
}
Object.assign(field,{body:"PR 正文",repository:"仓库示例",public:"公开输入线索",predecessor:"前序基准",linked:"关联材料",partial:"部分尺寸线索",script:"项目脚本","timer input":"仓库计时输入","intent proxy":"意图代理输入"})
const info = {
  new:["A · 新增改动","SWE-Kernel-Bench 的历史实现提取，首次测量的 CUDA 或混合路径。合并与通过研究门槛是两项不同的观察。"],
  new_table:["A · 新增且有表内尺寸","仅包括开发输入可匹配 PR 性能表尺寸的条目。形状重合不保证精度、分布、测时方式或代码完全相同。"],
  new_documented:["A · 新增且有相关输入依据","开发输入匹配到表格、项目基准或模型维度。包含表内尺寸子集。"],
  pilot:["A · 原试验中符合口径的改动","原先 32 个 PR 中保留 17 个，用统一条件重新测量。"],
  short:["A · 先前短列表","先前已测、每个 PR 的可用输入较少。"],
  released:["A · 全部提取改动","合计包括新增、原试验保留样本和短列表。它们来自同一个经过筛选的发布版本。"],
  history:["B · FlagGems 历史改动","使用合并前后 Git 版本和定向设计的输入。未完成或曾被撤回的 PR 留在列表，不进入分母。"],
  dispatch:["C · FlashInfer 分派","比较历史 Git 分派实现。多项改动涉及相近代码。"],
  lineage:["D · Attention 演变","vLLM 和 SGLang 的定向代码历史，部分改动属于同一实现。"],
  native:["E · 其他 CUDA 改动","采用多输入开发门槛。几何平均加速达标且开发集没有超过所选回归幅度的输入。与 A 重复的 #20331 单列。"],
  check:["E · #20331 一致性复核","与 A 中的 vLLM #20331 属于同一个 PR。本组改用原始 Git 实现，多输入门槛同 E，不能重复计数。"],
  replication:["F · 跨项目复核","来自 flash-linear-attention 和 bitsandbytes。各自选择适配的推理输入，保留共同确认规则。"],
  ...review
}
const warnings = {
  "ggml-18362":"后来的修订更改了同步屏障。这一项始终只用于诊断，所有门槛下均不贡献计数。",
  "ggml-18930":"预检中旧版的排序索引出现错误，随后观察到设备报错。整项撤回，不对未完成的计时作估计。",
  "aten-107287":"本表只纳入主开发输入与留出输入。整模的参数地址干预和代码中附带的计时网格独立报告。",
  "cohort-8":"这是提取版的接口计时。包装层的同步条件会改变结论，不能推断上游生产构建也变慢。",
  "cohort-41":"发布版使用归一化均匀随机数。原 PR 使用正态 logits 的 softmax，两个分布的结果应分开解释。",
  "cohort-56":"GroupNorm 先导案例。每组的总元素数及通道数都会改变启动和寻址开销。",
  "cohort-106":"M=1、N=K=128、group=128 的上投影可单测。建权重代码会将 group 降至 64，下投影又不能被当前默认块宽整除。",
  "cohort-111":"此处是提取的注意力调用。模型侧另行比较含缓存更新的历史后端，区分单步与多 token 路径。",
  "cohort-116":"提取版新代码缺少 Git 合并版的写回快速路径。下方按同一输入复核两版。E 组另有多输入门槛。",
  "cohort-139":"旧路径在 Python 循环中从设备读取数据。此项会显著拉高本组测试总开销。图回放对照预先排除了它。",
  "history-1174":"运行中出现索引不一致，已撤出性能比较。没有用替代输入补齐。",
  "history-12859":"核查到的 CI 作业选中了 any 标记。按指定轴归约的 any_dim 路径有独立的测试标记。",
  "dispatch-4733":"旧尾部处理涉及重复写入。独立控制实验另行检查该段代码，应谨慎解释相同输出。"
}
const fmt = (v, d=2) => Number.isFinite(v) ? v.toLocaleString("en-US",{minimumFractionDigits:d, maximumFractionDigits:d}) : "—"
const count = v => fmt(v, Math.abs(v - Math.round(v))<1e-10 ? 0 : 2)
const signed = v => (v > 0 ? "+" : "")+fmt(v)
const esc = s => String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c])
const sum = a => a.reduce((s,v)=>s+v,0)
const mean = a => a.length ? sum(a)/a.length : 0
const opts = (node,a) => node.replaceChildren(...a.map(([v,t])=>new Option(t,String(v))))
const src = ["new","pilot","short"]
const belongs = (p,group) => {
  if(group==="review") return later.includes(p.series)
  if(group==="released") return src.includes(p.series)
  if(group==="new_table") return p.series==="new" && p.source==="table"
  if(group==="new_documented") return p.series==="new" && p.source!=="proxy"
  return p.series===group
}
const filters = ['sample','gain','cut','budget','floor']
const preset = {sample:"new",gain:1.1,cut:1.2,budget:2,floor:false}
opts($("sample"), Object.entries(info).filter(([k])=>subjects.some(x=>belongs(x,k))).map(([k,v])=>[k,v[0]]))
for(const [name,values,format] of [
  ['gain',[1,1.05,1.1,1.2,1.25,1.5,2,3,5],v=>fmt(v)+'×'],
  ['cut',[1.1,1.2,1.3,1.5],v=>'+'+Math.round(100*(v-1))+'%'],
  ['budget',[1,2,3,5],v=>v+' 个 / PR']
])opts($(name),values.map(v=>[v,format(v)]))

function chance(items,k){
  const positives = items.filter(x=>x.alarm)
  const negatives = items.filter(x=>!x.alarm)
  const n = items.length, b = negatives.length
  let calls = 0, left = 1
  for(let j=0;j<Math.min(n,k);j++){
    calls += left
    left *= Math.max(0,b-j)/(n-j)
  }
  const alarm = 1-left
  const located = alarm*mean(positives.map(x=>+x.label))
  const seconds = alarm*mean(positives.map(x=>x.seconds)) + (calls-alarm)*mean(negatives.map(x=>x.seconds))
  return {alarm,located,seconds,calls,chosen:[]}
}

function fixed(items,k,idx){
  const sorted = [...items].sort((a,b) => order(a,b,idx))
  const selected = sorted.slice(0,k)
  const alarm = selected.findIndex(x=>x.alarm)
  const used = selected.slice(0,alarm<0?k:alarm+1)
  return {alarm:+(alarm>=0),located:+(alarm>=0&&selected[alarm].label),
    seconds:sum(used.map(x=>x.seconds)),calls:used.length,chosen:used.map(v=>v.i)}
}

function simulate(p,settings,screenOnly=false){
  const {cut,floor,gain,budget} = settings
  const cells = p.items.map(([i,name,stratum,dev,valid,ranks,time,seconds,exact,quick])=>{
    const alarm = Boolean(valid && time[0][0] > cut && (dev || !floor || time[0][5]>2))
    const label = Boolean(valid && time.slice(1).every(row=>row[1]>cut && (!floor||row[6]>2)))
    return {i,name,stratum,dev,valid,ranks,time,seconds,exact,quick,alarm,label}
  })
  const dev = cells.filter(x=>x.dev)
  const held = cells.filter(x=>!x.dev)
  const ok = p.eligible!==false && cells.every(c=>c.valid)
  const primary = dev.every(x=>x.valid)
  const speed = !primary ? null : dev.length===1 ? 1/dev[0].time[0][0] :
    Math.exp(-mean(dev.map(c=>Math.log(c.time[0][0]))))
  const multi = ['native','check'].includes(p.series)
  const passed = ok && speed>=gain && (!multi||dev.every(x=>!x.alarm))
  const losses = held.filter(c=>c.label)
  const risk = passed && losses.length>0
  if(screenOnly)return {...p,held,passed,risk}
  const severity = c=>Math.min(c.time[1][5],c.time[2][5])
  const worst = [...losses].sort((a,b)=>severity(b)-severity(a)||a.i-b.i)[0]
  const cap = budget==="quick"?held.filter(x=>x.quick!=null).length:budget
  const performance = methods(settings).map((plan,j)=>{
    if(!passed)return null
    const trial = plan==="uniform" ? chance(held,cap) : fixed(held,cap,j)
    const hit = risk?trial.alarm:0
    return {...trial,hit,miss:+risk-hit,false:risk?0:trial.alarm}
  })
  return {...p,cells,dev,held,ok,speed,passed,risk,worst,performance,losses}
}
function compute(settings){
  const tests = subjects.filter(p=>belongs(p,settings.sample)).map(p=>simulate(p,settings))
  const complete = tests.filter(t=>t.ok)
  const admitted = tests.filter(t=>t.passed)
  const positives = admitted.filter(t=>t.risk)
  const lost = sum(positives.map(t=>t.losses.length))
  const held = sum(admitted.map(t=>t.held.length))
  const scores = methods(settings).map((plan,j)=>{
    const out = {plan}
    for(const field of ["hit","located","miss","false","seconds","calls"]){
      out[field] = sum(admitted.map(p=>p.performance[j][field]))
    }
    return out
  })
  const byState = x => x.risk?0:x.passed?1:x.ok?2:3
  tests.sort((a,b)=>byState(a)-byState(b))
  return {tests,complete,admitted,positives,lost,held,scores}
}

let state, current, selected, focusId, plan=3
/* cost */
/* aggregate */
/* width */
function reset(){
  $("deadline").value="q"
  $("full-screen").open=false
  $("agg-scope").selectedIndex=0
  $("agg-list").value="miss"
  summaryGate="mean"
  for(const k of filters){
    if(k==="floor")$(k).checked=false
    else $(k).value=String(preset[k])
  }
  $("mix").value=500
  plan = 3
  selected = "cohort-116"
  focusId = null
  redraw(true)
}
function redraw(resetSelection=false){
  const previous=state
  const released = src.includes($("sample").value)||["new_table","new_documented","released"].includes($("sample").value)
  const menu=$("budget")
  const quick=menu.querySelector('option[value="quick"]')
  if(released&&!quick)menu.add(new Option("QUICK 配额","quick"))
  if(!released&&quick){
    if(menu.value==="quick")menu.value="2"
    quick.remove()
  }
  if(menu.value!=="quick" && plan===6) plan=3
  state={sample:$('sample').value,gain:+$('gain').value,cut:+$('cut').value,
         budget:menu.value==='quick'?'quick':+menu.value,floor:$('floor').checked}
  current=compute(state)
  const {tests,complete,admitted,positives,lost,held} = current
  if(!tests.some(p=>p.uid===selected)||previous && previous.sample!==state.sample && !resetSelection){
    selected=tests[0].uid
    focusId=null
  }
  $("origin").textContent=info[state.sample][1]
  const counter=(title,n,den,bad) => '<div class="metric'+(bad?' bad':'')+'"><span class="caption">'+title+
          '</span><b>'+fmt(n,0)+' <span>/ '+fmt(den,0)+'</span></b></div>'
  $("counters").innerHTML=counter("可评估 / 尝试",complete.length,tests.length)+
    counter("通过 / 可评估",admitted.length,complete.length)+counter("回归 PR / 通过",positives.length,admitted.length,positives.length)+
    counter("回归输入 / 全部留出",lost,held,lost)
  strategy()
  opts($("change"), tests.map(p=>[p.uid,(p.risk?'有回归':p.passed?'通过':p.ok?'未通过':'未纳入')+
    '　'+p.project+' #'+p.pr+' · '+p.operation]))
  $("shortcuts").replaceChildren()
  if(positives.length){
    const t=document.createElement("span")
    t.className="note"
    t.textContent="确认回归"
    t.style.marginTop="0px"
    $("shortcuts").append(t)
    for(const p of positives){
      const b=document.createElement("button")
      b.type="button"
      b.textContent=p.project+" #"+p.pr
      b.dataset.uid=p.uid
      b.addEventListener("click",()=>choose(p.uid))
      $("shortcuts").append(b)
    }
  }
  drawSummary()
  detail()
}
function strategy(){
  const {scores, positives} = current
  const n=positives.length
  const share=v=> (n?100*v/n:0)+"%"
  $("strategies").innerHTML='<div class="method head"><span>取样顺序</span><span>回归 PR 去向</span><span>命中</span><span>定位</span><span>漏检</span><span>误报</span><span>合计秒</span></div>'+
    scores.map((s,i)=>'<button type="button" class="method" aria-pressed="'+(i===plan)+'" data-rank="'+i+'" '+
      'aria-label="'+captions[i]+'，命中 '+count(s.hit)+'，定位 '+count(s.located)+'，漏检 '+count(s.miss)+'，误报 '+count(s.false)+'，'+fmt(s.seconds)+' 秒">'+
      '<span class="methodname">'+captions[i]+'</span><span class="track" aria-hidden="true">'+
      '<i class="located" style="width:'+share(s.located)+'"></i><i class="flagged" style="width:'+share(s.hit-s.located)+'"></i></span>'+
      [s.hit,s.located,s.miss,s.false].map(v=>'<span>'+count(v)+'</span>').join('')+
      '<span>'+fmt(s.seconds,1)+'</span></button>').join('')
  for(const el of $("strategies").querySelectorAll("button")){
    el.addEventListener("click",()=>{
      plan=+el.dataset.rank
      for(const b of $("strategies").querySelectorAll("button")) b.setAttribute("aria-pressed",b===el)
      explain()
      detail()
    })
  }
  if(!n) for(const el of $("strategies").querySelectorAll(".track"))el.style.background="none"
  explain()
}
function speedOnly(items,s){
  const bySpeed=new Map()
  for(const p of items){
    const bucket=bySpeed.get(p.speed)||[0,0]
    bucket[p.risk?1:0]++
    bySpeed.set(p.speed,bucket)
  }
  let falseBlocks=0, hits=0
  const frontier=new Map([[0,0]])
  for(const speed of Array.from(bySpeed.keys()).sort((a,b)=>a-b)){
    const [bad,good]=bySpeed.get(speed)
    falseBlocks+=bad
    hits+=good
    frontier.set(falseBlocks,hits)
  }
  const pts=Array.from(frontier)
  const left=pts.filter(([x])=>x<=s.false+1e-10)
  const right=pts.slice(left.length)
  const best=left.at(-1)[1]
  let mixed=best
  for(const [x,y] of left)for(const [u,v] of right){
    mixed=Math.max(mixed,y+(v-y)*Math.max(0,(s.false-x)/(u-x)))
  }
  const cost=pts.find(([x,y])=>y===hits)[0]
  const el=$("threshold")
  Object.assign(el.dataset,{cost,best,mixed})
  el.hidden=!hits
  if(!hits)return
  el.textContent="只提高加速门槛，要拦下全部 "+hits+" 项回归，至少也会挡住 "+cost+" / "+falseBlocks+
    " 项没有确认回归的改动。若误拦不超过当前策略的 "+count(s.false)+" 项，事后最优的单一门槛最多拦下 "+
    count(best)+" 项回归，随机混用两道门槛的期望上限为 "+count(mixed)+" 项。"
}
function explain(){
  const s=current.scores[plan], n=current.positives.length
  speedOnly(current.admitted,s)
  const prefix=state.budget==="quick"?"每个 PR 取独立 QUICK 列表扣除开发输入后的条数。":""
  $("reading").textContent=prefix+(current.admitted.length?
    captions[plan]+"预计运行 "+count(s.calls)+" 个额外输入。"+(n?
    "在 "+n+" 个有回归的 PR 中，"+count(s.located)+" 个能定位到具体输入，"+count(s.miss)+" 个没有报警。":
    "通过门槛的改动中没有确认回归，无法比较召回率。"):"没有完整通过门槛的 PR。不能用空分母判断策略效果。")
}
function choose(uid){selected=uid;focusId=null;detail()}
function trialText(p){
  const trial=p.performance[plan]
  if(!trial)return p.ok?"未通过开发门槛，未安排补测":"未纳入主比较，整项排除"
  if(plan===5)return "随机报警概率 "+fmt(trial.alarm*100,1)+"%，定位概率 "+fmt(trial.located*100,1)+"%"
  return captions[plan]+"测试 "+trial.calls+" 个输入，"+(trial.located?"定位回归":trial.hit?"命中但未定位":trial.false?"误报":p.risk?"漏检":"未报警")
}
const levels={op:"算子有数值比较",model:"模型或请求有数值比较",both:"算子和整模均有数值比较",
  other:"缺少可比的新旧基线",display:"仅见定性、图片或外链线索","-":"未识别到正文中的数值比较"}
const bases={pair:"含前后两端数值",gain:"只列相对变化",normalized:"按参照值归一化","-":"未确定"}
function showEvidence(p){
  const q=p.evidence
  const status=q.merged?"GitHub 已合并 · "+q.date:"Git 已落地主线 · GitHub 未标为合并"
  $("trail").textContent="核对上游证据　"+status+"　/　"+levels[q.level]
  const commit=q.url.split("/pull/")[0]+"/commit/"+q.commit
  const href=(u,t)=>'<a href="'+esc(u)+'" target="_blank" rel="noopener noreferrer">'+esc(t)+' ↗</a>'
  const line=q.lines && q.lines!=="-"?"，记录行号 "+esc(q.lines):""
  const origin=src.includes(p.series)?"计时使用公开任务的提取版，原始落地提交仅供查证。":"实测基线及适配细节见本组方法记录。"
  const lead='<p>'+href(commit,(q.merged?"合并提交 ":"落地提交 ")+q.commit.slice(0,10))+
    '　'+href(q.url,"上游 PR #"+p.pr)+'　提交账号组 '+q.account+'。'+origin+'</p>'
  const note='<p>'+esc(levels[q.level])+"，"+esc(bases[q.basis])+line+'。<span lang="en">'+esc(q.note)+'</span></p>'
  let extra=""
  if(q.panel){
    const r=q.panel
    const result=r.reported_pass===""?"近似数值不判定":r.reported_pass==="1"?"原文数字达标":"原文数字未达标"
    const measured=r.eligible==="0"?"排除":(r.repeated==="1"?"本机三轮放行":r.admitted==="1"?"本机首轮放行":"本机首轮未通过")+
      "，首轮几何平均 "+fmt(Number(r.speed0),3)+"×"+(r.admitted==="1"?"，确认回归输入 "+r.held_harmed+" / 16":"")
    extra="<p><b>另按公开测试评估</b>　"+esc(r.inputs)+" 个输入，"+result+"。"+measured+"。"+
      (r.alternatives==="1"?"原文采用不同基线。":"")+"这里固定使用平均加速至少 1.10× 且最差增时不超过 20% 的门槛，不随上方设置变化。</p>"
  }
  $("provenance").innerHTML=lead+note+extra+
    "<p>依据 PR 正文快照做一次辅助标注。正文可能在合并后更新。数值存在与否不能说明维护者执行过哪些 CI。账号组只标记同一提交账号。<br>正文摘要 SHA-256　<code>"+esc(q.sha)+"</code></p>"
}
function detail(){
  const p=current.tests.find(x=>x.uid===selected)
  showCost(p)
  $("change").value=p.uid
  for(const b of $("shortcuts").querySelectorAll("button"))b.setAttribute('aria-pressed',b.dataset.uid===selected)
  $("link").href=p.evidence.url
  showEvidence(p)
  const d=p.deployments
  $("model-bridge").hidden=!d
  if(d){
    $("model-link").href=["model-impact.html#grid",d.series,p.pr,"all","","","","all",d.selection].join("~")
    $("model-link").textContent="查看这个 PR 的模型实测 ↗"
    $("model-note").textContent="　"+d.eligible+" / "+d.total+" 个设置可比较单测、单处与全换。保留原始门槛，含单列的复核或诊断设置。"
  }else{
    $("model-link").removeAttribute("href")
    $("model-link").textContent=$("model-note").textContent=""
  }
  $("warning").textContent=warnings[p.uid]||""
  $("meta").textContent=(field[p.source]||p.source)+"　·　"+p.scope+"　·　开发加速 "+fmt(p.speed,3)+"×　·　"+trialText(p)
  const all=p.dev.concat([...p.held].sort((a,b)=>order(a,b,plan)))
  if(!p.cells.some(c=>c.i===focusId))focusId=(p.worst||p.dev[0]).i
  const trial=p.performance[plan]
  const ratio=(x,k)=>'<span class="c'+k+'" data-label="确认 '+k+'">'+
     (x.valid?fmt(x.time[k][0],3)+'<br><span class="sub">('+fmt(x.time[k][1],3)+' – '+fmt(x.time[k][2],3)+')</span>':'—')+'</span>'
  $("casegrid").innerHTML='<div class="test head"><span class="name">输入名 · 分层</span><span>补测</span><span>第 0 轮</span><span>确认 1</span><span>确认 2</span><span>首轮秒</span></div>'+
    all.map(c=>{
      const j=trial?trial.chosen.indexOf(c.i):-1
      const status=!c.valid?"不完整":c.dev?"开发":!trial?"未安排":plan===5?"随机池":j<0?"未选":(j+1)+(c.alarm?" · 报警":" · 通过")
      return '<button type="button" data-i="'+c.i+'" class="test" aria-pressed="'+(c.i===focusId)+'">'+
      '<span class="name"><b>'+esc(c.name)+'</b><span class="sub">'+esc(c.stratum)+(c.quick?' · QUICK '+c.quick:'')+
      '</span>'+(!c.dev&&c.label?' <b class="flag">两轮确认</b>':'')+'</span>'+
      '<span class="state'+(j>=0&&c.alarm?' uncertain':'')+'">'+status+'</span>'+
      '<span class="screen" data-label="第 0 轮">'+(c.valid?fmt(c.time[0][0],3):'—')+'</span>'+
      ratio(c,1)+ratio(c,2)+'<span class="cost" data-label="首轮秒">'+(c.valid?fmt(c.seconds,3):'—')+'</span></button>'
    }).join('')
  for(const b of $("casegrid").querySelectorAll("button")){
    b.addEventListener("click",()=>{
      focusId=+b.dataset.i
      for(const item of $("casegrid").querySelectorAll("button"))item.setAttribute("aria-pressed",item===b)
      showInput(p)
      if($("detail").getBoundingClientRect().top>innerHeight-130)$("detail").scrollIntoView({block:"center"})
    })
  }
  showInput(p)
}
function sourceCheck(p,row){
  const z=p.match[row.i]
  const labels=["筛查","确认一","确认二"]
  const text=(v)=>fmt(v[0],3)+'　('+fmt(v[1],3)+' – '+fmt(v[2],3)+')'
  const sourceRows=labels.map((q,j)=>'<tr><th>'+q+'</th><td>'+text(z.task[j])+'</td><td>'+text(z.git[j])+
     '</td><td>'+fmt(z.git[j][3])+'</td><td>'+fmt(z.git[j][4])+'</td></tr>').join('')
  const flag=k=>{
    const pass=1/p.match[p.dev[0].i][k][0][0]>=state.gain
    if(!pass)return '开发未放行'
    if(row.dev)return '开发放行'
    const harm=z[k].slice(1).every(r=>r[1]>state.cut&&(!state.floor||r[6]>2))
    return harm?'确认回归':'未确认回归'
  }
  const eq=z.before&&z.after?'父端和合并端均跨来源同值。':'满足数值容差，合并端有非零误差。'
  const extra=p.uid==="cohort-8"?"Git 端使用定义 NDEBUG 的发布式构建。":""
  return '<div id="match"><h3>相同输入，换成合并前后 Git 代码</h3><p>'+
     '提取版重放 · <b id="tGate">'+flag("task")+'</b>　Git 重放 · <b id="gGate">'+flag("git")+'</b></p>'+
     '<div class="table-wrap"><table><thead><tr><th>配对轮</th><th>提取 r（95% 区间）</th><th>Git r（95% 区间）</th>'+
     '<th>Git 旧 µs</th><th>Git 新 µs</th></tr></thead><tbody>'+sourceRows+'</tbody></table></div>'+
     '<p class="note">仅对 A 组原先确认回归的 6 个 PR 另行交错重测。上方计数和下方占比推演仍按原试验。'+extra+eq+
     ' 两轮 Git r / 提取 r 的多重比较区间外沿为 '+fmt(z.bounds[0],3)+' – '+fmt(z.bounds[1],3)+
     '，基于每轮 31 对的第 5 与第 27 顺位。</p></div>'
}
function showInput(p){
  const link=$("case-href")
  link.hidden=p.series==="check"
  if(!link.hidden)link.href="#case~"+p.evidence.url.slice(19)+"~"+focusId
  const row=p.cells.find(x=>x.i===focusId)
  const headline='<h3>'+esc(p.project)+' #'+p.pr+' · '+esc(row.name)+'</h3>'
  let html=headline
  if(!row.valid)html+='<p>该输入没有完整的三轮有效配对数据。</p>'
  else{
    const lines=row.time.map(([v,l,h,a,b,d,dl],j)=>'<tr><th>'+(j?'确认 '+j:'筛查')+
      '</th><td>'+fmt(a)+'</td><td>'+fmt(b)+'</td><td class="'+(d>0?'bad':d<0?'good':'')+'">'+signed(d)+'</td><td>'+
      fmt(dl)+'</td><td>'+fmt(v,4)+'</td><td>'+fmt(l,4)+' – '+fmt(h,4)+'</td></tr>').join('')
    html+='<div class="table-wrap"><table><thead><tr><th>轮次</th><th>旧 µs</th><th>新 µs</th><th>配对差 µs</th>'+
      '<th>差值下界</th><th>耗时比</th><th>95% 区间</th></tr></thead><tbody>'+lines+'</tbody></table></div>'+
      '<p class="note">'+(row.exact==null?"通过该组预设数值检查。":row.exact?"三轮抽查的输出均完全一致。":"通过该组数值检查，至少一次存在非零误差。")+
      " 旧、新各列为各自的中位数，差值和比值先配对计算再取中位数。"+'</p>'
  }
  if(p.match)html+=sourceCheck(p,row)
  $("detail").innerHTML=html
  $("mixture").hidden=!(p.passed&&p.dev.length===1&&!row.dev&&row.label&&[1,2].every(j=>p.dev[0].time[j][5]<0 && row.time[j][5]>0))
  mix()
}
function mix(){
  if($("mixture").hidden)return
  const p=current.tests.find(x=>x.uid===selected), row=p.cells.find(x=>x.i===focusId)
  const f=Number($("mix").value)/1000
  $("mixlabel").textContent="回归输入占比 "+fmt(f*100,1)+"%"
  $("answer").innerHTML=[1,2].map(j=>{
    const d=p.dev[0].time[j][5],h=row.time[j][5],v=d*(1-f)+h*f
    return '<div><strong class="'+(v<0?'good':v>0?'bad':'')+'">'+signed(v)+' µs</strong> 确认 '+j+
           '　平衡点 '+fmt(-100*d/(h-d),2)+'%</div>'
  }).join('')
}
function download(){
  const quote=x=>'"'+String(x??"").replaceAll('"','""')+'"'
  const header=["group","gain","ratio_cut","abs_floor","budget","policy","subject","url","admitted","pr_loss",
    "hit","located","miss","false","input","dev","valid","measured_at","alarm","confirmed","screen_seconds","round",
    "median_ratio","lo","hi","parent_us","new_us","median_delta","delta_lo"]
  const additions=["ratio","lo","hi","old_us","new_us","delta","delta_lo"]
  for(const side of ["task","git"])header.push(...additions.map(col=>"match_"+side+"_"+col))
  header.push("case_index","eligible","timing","source")
  header.push("match_before_equal","match_after_equal","match_ratio_lo","match_ratio_hi")
  header.push("canonical_url","github_merged","merged_date","landing_sha","account_group","body_level",
    "body_basis","body_sha256","paired_panel_n","reported_pass_fixed","local_panel_pass_fixed")
  const all=[header]
  for(const p of current.tests){
    const score=p.performance[plan]
    for(const t of p.cells){
      const index=score?score.chosen.indexOf(t.i):-1
      const match=p.match?.[t.i]
      for(const j of [0,1,2])all.push([state.sample,state.gain,state.cut,state.floor?2:"",state.budget,methods(state)[plan],
        p.uid,p.url,+p.passed,+p.risk,score?.hit,score?.located,score?.miss,score?.false,t.name,t.dev,t.valid,
        index<0?"":index+1,t.valid?+t.alarm:"",t.valid?+t.label:"",t.seconds,j,...(t.time?.[j]||Array(7).fill("")),
        ...(match?[...match.task[j],...match.git[j]]:Array(14).fill("")),t.i,+p.ok,p.scope,p.source,
        ...(match?[match.before,match.after,...match.bounds]:Array(4).fill("")),p.evidence.url,p.evidence.merged,p.evidence.date,
        p.evidence.commit,p.evidence.account,p.evidence.level,p.evidence.basis,p.evidence.sha,
        p.evidence.panel?.inputs,p.evidence.panel?.reported_pass,p.evidence.panel?.admitted])
    }
  }
  const blob=new Blob(["\ufeff"+all.map(r=>r.map(quote).join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"})
  const a=document.createElement("a")
  a.href=URL.createObjectURL(blob)
  a.download="a100-"+state.sample+"-"+methods(state)[plan]+".csv"
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
for(const k of filters)$(k).addEventListener("change",()=>redraw())
$("reset").addEventListener("click",reset)
$("mix").addEventListener("input",mix)
$("change").addEventListener("change",e=>choose(e.target.value))
$("save").addEventListener("click",download)
$("filters").addEventListener("submit",e=>e.preventDefault())
function jumpToReview(){
  const key=location.hash.slice(1)
  if(key==="width"){widths.open();return}
  if(key==="aggregate"){$("go-all").click();return}
  if(key.startsWith("case~")){
    const [,slug,row]=key.split("~")
    const p=allChanges.find(t=>t.evidence.url==="https://github.com/"+slug)
    if(!p||!/^[0-9]+$/.test(row)||!p.items.some(t=>t[0]===+row))return
    reset()
    $("sample").value=p.series
    selected=p.uid
    focusId=+row
    redraw(true)
    const witness=$("casegrid").querySelector('button[aria-pressed="true"]')
    witness?.focus({preventScroll:true})
    witness?.scrollIntoView({block:"center"})
    return
  }
  const p=subjects.find(t=>t.deployments && key==="review~"+t.evidence.url.slice(19))
  if(!p)return
  $("sample").value=p.series
  selected=p.uid
  focusId=null
  redraw(true)
  $("change").scrollIntoView({block:"center"})
  $("change").focus({preventScroll:true})
}
initSummary()
reset()
jumpToReview()
window.addEventListener("hashchange",jumpToReview)
})()
