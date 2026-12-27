// For a URL-level warning, one random draw covers all deployments of that change.
const warnings=(()=>{
  const data=JSON.parse(el("warning-set").textContent)
  const grid=new Map(gridData.map(t=>[t.case,t]))
  const view=el("view-warning")
  if(!data.length){view.hidden=true;return {available:false}}
  const fields=["series","scope","pr","band","review","model","opposed","limit"]
  const field=id=>el("warn-"+id)
  const input=id=>field(id).value
  const measure=t=>grid.get(t.case)
  const present=t=>measure(t).status==="eligible"
  const count=x=>Number.isInteger(x)?String(x):fmt(x)
  const study={first:"前组 · A 至 E",later:"后组 · J 至 M"}
  const outcome=x=>short[x]||groups[x]
  const layers=()=>new Set(data.map(t=>measure(t).series))
  const rate=u=>u===1?"报":u===0?"—":(u*100).toFixed(1)+"%"
  const items=8
  let shown=[],rows=[],chosen=null,offset=0
  options("warn-series",Array.from(layers(),p=>[p,study[p]]))
  function panel(){
    const scope=input("scope")
    return data.filter(t=>measure(t).series===input("series")&&t.rule===input("band")&&(
      scope==="all"||scope==="clocks"&&measure(t).timer==="events"||
      scope==="source"&&!t.changed||scope==="multiple"&&measure(t).active>1))
  }
  function install(keep){
    const ids=new Map()
    for(const t of panel()){
      const m=measure(t)
      ids.set(m.pr,m.op+" · #"+m.pr)
    }
    options("warn-pr",[["all","全部 "+ids.size+" 个 PR"],...ids],keep)
    const opt=field("model").querySelector('option[value="projected"]')
    opt.disabled=input("scope")!=="clocks"
    if(opt.disabled&&input("model")==="projected")field("model").value="local20"
  }
  function save(){
    const hash=["warn",...fields.map(input),chosen?chosen.case:""].join("~")
    if(location.hash.slice(1)!==hash)history.replaceState(null,"","#"+hash)
  }
  function draw(){
    const settled=shown.filter(present)
    const frequency=k=>settled.filter(t=>t.label===k).length
    const active=settled.filter(t=>t.label!=="unresolved"&&!(t.label==="inside"&&input("opposed")==="1"))
    const costs=new Map()
    for(const t of active){
      const key=measure(t).url
      if(!costs.has(key))costs.set(key,[0,0])
      costs.get(key)[Number(t.label==="slower")]++
    }
    const lower=[...costs.values()].reduce((s,[a,b])=>s+Math.min(a,b),0)
    const loss=frequency("slower")
    const score=field("score")
    score.textContent="计错范围内 "+active.length+" 个设置，涉及 "+costs.size+" 个 PR。每项改动统一作一个决定，至少错 "+lower+" 个。"
    score.dataset.decided=active.length
    score.dataset.lower=lower
    const area=node("div","warn-block")
    area.append(...["报警结果","统一 · 算子补测","单独 · 模型输入"].map(v=>span("warn-title",v)))
    const metrics=[
      ["hit","报中变慢",loss,x=>x.label==="slower",false],
      ["miss","漏掉变慢",loss,x=>x.label==="slower",true],
      ["gain","标记加速",frequency("faster"),x=>x.label==="faster",false],
      ["neutral","标记持平",frequency("inside"),x=>x.label==="inside",false],
      ["unclear","标记未决",frequency("unresolved"),x=>x.label==="unresolved",false],
      ["error","合计错判",active.length,x=>active.includes(x),null]]
    for(const [id,title,n,match,invert] of metrics){
      area.append(span("warn-title",title))
      for(const control of ["review","model"]){
        const k=input(control)
        const sum=settled.reduce((s,t)=>{
          if(!match(t))return s
          return s+((invert===null?t.label==="slower":invert)?1-t[k]:t[k])
        },0)
        const value=Math.abs(sum-Math.round(sum))<1e-8?Math.round(sum):sum
        const container=node("div","warn-cell")
        const meter=node("div","warn-meter")
        const fill=node("div","warn-fill"+(id==="hit"?"":" extra"))
        fill.style.width=(n?100*value/n:0)+"%"
        meter.append(fill)
        container.append(meter,span("warn-count",count(value)+" / "+n))
        container.id="warn-"+control+"-"+id
        container.dataset.count=value
        area.append(container)
      }
    }
    field("plot").replaceChildren(area)
    const num=t=>shown.filter(s=>measure(s).status===t).length
    field("explain").textContent=shown.length+" 个设置中，路径绕过 "+num("bypass")+" 个，数值未通过 "+num("invalid")+
      " 个，基线不稳 "+num("unstable")+" 个。未决单列。"+
      (input("opposed")==="1"?"当前计错范围也排除持平设置。":"错判包括漏掉变慢、标记变快或持平。")+
      (input("review")==="review_uniform"?"随机栏是无放回两次测试的期望，行内为报警概率。":"")+
      (input("scope")!=="clocks"?"选择“局部与整模均用设备事件”的范围可检查按次数外推。":"")+
      "不同筛查的实际成本有差异。"
  }
  function examine(v){
    chosen=v
    for(const row of field("table").querySelectorAll("tbody tr"))row.classList.remove("current")
    const txt=field("record")
    txt.replaceChildren()
    if(!v){
      txt.textContent="当前条件下没有匹配的设置。"
      return
    }
    const m=measure(v)
    const btn=document.getElementById("warning-row-"+rows.indexOf(v))
    if(btn)btn.closest("tr").classList.add("current")
    const link=node("a","","#"+m.pr+" · "+m.op)
    link.href=m.url
    link.target="_blank"
    link.rel="noreferrer"
    txt.append(link,"　"+m.title+"，"+m.input+"。活跃位置 "+m.active+"。原算子补测包含 "+v.n+" 个输入。"+
      (v.changed?"算子筛查用公开提取版，模型用 Git 版。":""))
    if(present(v)){
      txt.append(" 首轮单次调用 "+pct(v.local)+"（"+signed(v.local_delta)+" μs），只换一处 "+pct(v.single)+
        "，全换 "+pct(v.full)+"。"+(v.forecast==null?"":"按次数估计 "+pct(v.forecast)+"。")+
        " 确认全换 "+pct(m.full_ratio)+"，范围 "+interval(m.full_lo,m.full_hi)+"。")
    }else txt.append(" "+groups[m.status]+"，不作报警判定。")
  }
  function list(v=null,write=true){
    const m=input("model")
    const r=input("review")
    const visible=rows.slice(offset,offset+items)
    table("warn-table",["改动","工作负载","统一","单独","确认全换","判定"],visible.map((t,i)=>{
      const g=measure(t)
      const choice=button(g.title+" · "+g.input,()=>{examine(t);save()})
      choice.id="warning-row-"+(offset+i)
      return ["#"+g.pr,choice,present(t)?rate(t[r]):"排除",present(t)?rate(t[m]):"排除",
              present(t)?pct(g.full_ratio):"—",outcome(t.label)]
    }))
    field("number").textContent=rows.length?(offset+1)+"–"+(offset+visible.length)+" / "+rows.length:"0 / 0"
    field("back").disabled=offset===0
    field("next").disabled=offset+items>=rows.length
    examine(v||visible[0])
    if(write)save()
  }
  function choose(key="",write=true){
    shown=panel().filter(t=>input("pr")==="all"||measure(t).pr===input("pr"))
    draw()
    const mode=input("limit")
    const method=input("model")
    rows=shown.filter(t=>mode==="any"||(mode==="loss"&&t.label==="slower")||
      (mode==="gain"&&t.label==="faster")||(mode==="miss"&&t.label==="slower"&&t[method]===0)||
      (mode==="marked"&&t.label==="faster"&&t[method]===1)||
      (mode==="excluded"&&(!present(t)||t.label==="unresolved")))
    rows.sort((a,b)=>Number(present(b))-Number(present(a))||measure(b).full_ratio-measure(a).full_ratio)
    const item=rows.find(t=>t.case===key)
    offset=item?Math.floor(rows.indexOf(item)/items)*items:0
    list(item,write)
  }
  function activate(){
    activateStudy("warning")
  }
  function restoreWarnings(){
    const state=location.hash.slice(1).split("~")
    activate()
    for(const [j,name] of fields.entries()){
      if(name==="pr")install("all")
      const e=field(name)
      e.value=state[j+1]||""
      if(e.selectedIndex<0||e.selectedOptions[0].disabled)e.selectedIndex=0
    }
    choose(state[1+fields.length]||"",false)
  }
  function exportWarnings(){
    if(!shown.length)return
    const headers=[...Object.keys(shown[0]),"pr","url","model","workload","sites","active","full_ratio","full_lo","full_hi"]
    const quote=u=>'"'+String(u??"").replaceAll('"','""')+'"'
    const body=shown.map(t=>{
      const x=measure(t)
      return [...Object.values(t),x.pr,x.url,x.title,x.input,x.sites,x.active,x.full_ratio,x.full_lo,x.full_hi]
    })
    const text=[headers,...body].map(v=>v.map(quote).join(",")).join("\r\n")
    const url=URL.createObjectURL(new Blob(["\uFEFF"+text+"\r\n"],{type:"text/csv;charset=utf-8"}))
    const a=node("a")
    a.href=url
    a.download="deployment-"+input("series")+"-"+input("pr")+"-"+input("band")+".csv"
    a.click()
    setTimeout(()=>URL.revokeObjectURL(url),1200)
  }
  view.onclick=()=>{activate();install(input("pr"));choose(chosen?.case)}
  for(const k of fields)field(k).onchange=()=>{
    if(k==="scope"||k==="series")install(k==="scope"?input("pr"):"all")
    choose()
  }
  field("back").onclick=()=>{offset-=items;list()}
  field("next").onclick=()=>{offset+=items;list()}
  field("export").onclick=exportWarnings
  return {restore:restoreWarnings,available:true}
})()
