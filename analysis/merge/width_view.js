const widths=(()=>{
  const data=JSON.parse($("width-data").textContent)
  if(!data.length)return {open:()=>{}}
  const method=$("width-method")
  const range=$("width-choice")
  const panel=$("coverage-detail")
  const holder=$("width-bars")
  const labels={mean:"几何平均",mean_guard:"平均 + 逐项上限",maximum:"只看逐项上限"}
  $("coverage-study").hidden=false
  function describe(k,t){
    return "补测 "+k+" 个输入，几何平均漏报 "+fmt(t.missed,3)+" 项，其中没抽到问题输入 "+fmt(t.unselected,3)+
       " 项，已抽到且报警但仍放行 "+fmt(t.visible,3)+" 项。"
  }
  function update(k){
    range.value=k
    $("width-current").textContent=k
    for(const t of holder.children)t.setAttribute("aria-pressed",String(+t.dataset.k===k))
    const records=data.filter(t=>t.method===method.value&&t.k===k)
    const m=records.find(t=>t.rule==="mean")
    $("width-readout").textContent="39 个 PR 中有 "+m.harm+" 个确认回归。"+describe(k,m)
    const body=$("width-comparison")
    body.replaceChildren()
    for(const [key,label] of Object.entries(labels)){
      const r=records.find(t=>t.rule===key)
      const row=body.insertRow()
      row.dataset.rule=key
      row.insertCell().textContent=label
      for(const s of ["missed","other_blocked","blocked","threshold","upper"]){
        row.insertCell().textContent=fmt(r[s],3)
      }
    }
  }
  function draw(){
    holder.replaceChildren()
    for(const t of data.filter(r=>r.rule==="mean"&&r.method===method.value)){
      const b=document.createElement("button")
      b.type="button"
      b.setAttribute("aria-label",describe(t.k,t))
      b.dataset.k=t.k
      const area=document.createElement("span")
      area.className="width-meter"
      area.setAttribute("aria-hidden","true")
      for(const key of ["visible","unselected"]){
        const layer=document.createElement("i")
        layer.style.height=20*t[key]+"%"
        area.append(layer)
      }
      b.append(area,document.createTextNode(t.k))
      b.title=describe(t.k,t)
      b.onclick=()=>update(t.k)
      holder.append(b)
    }
    update(+range.value)
  }
  method.onchange=draw
  range.oninput=()=>update(+range.value)
  draw()
  function open(){
    panel.open=true
    $("coverage-study").scrollIntoView({block:"start"})
    range.focus({preventScroll:true})
  }
  return {open}
})()
