// The Git prefix sweep repeats the same PR in the same eight deployments.
const prefixStudy=(()=>{
  const group=JSON.parse(el("prefix-set").textContent)
  const page=el("prefix-study")
  const view=el("view-prefix")
  view.hidden=!group.length
  if(!group.length)return {available:false}
  const status={gain:"变快",loss:"变慢",bounded:"界内",unresolved:"未定",unstable:"旧版漂移",invalid:"数值未通过"}
  const tone={gain:"good",loss:"bad",bounded:"mid",unresolved:"ink",unstable:"tag",invalid:"tag"}
  const field=k=>el("prefix-"+k)
  const ratio=x=>signed(x)+"%"
  const mode=()=>field("mode").value
  const prediction=()=>field("pred").value
  const text=(key,value)=>field(key).textContent=value
  const read=()=>group.find(v=>v.key===field("setting").value)
  const accept=t=>t.valid&&t.stable
  const bounds=t=>mode()==="curve"?[t.curve_lo,t.curve_hi]:[t.lo,t.hi]
  const range=t=>bounds(t).map(v=>signed(v)).join(" 至 ")
  const mark=(id,value,t)=>{text(id,value);field(id).dataset.class=t[mode()]}
  const count=field("count")
  options("prefix-setting",group.map(v=>[v.key,v.label]))
  let last=""
  function contexts(panel){
    const rows=panel.contexts.map(t=>[
      (t.source==="git"?"Git":"提取")+" · "+(t.phase==="graph"?"图回放":"直接"),
      ...["first","rest","all","interaction"].map(k=>{
        const v=t[k]
        const z=span("",ratio(v.pct)+"　"+status[v.classification])
        z.dataset.class=v.classification
        z.title=signed(v.lo)+" 至 "+signed(v.hi)+"%"
        return z
      })
    ])
    table("prefix-comparison",["来源与提交","只换首处","其余全换","全换","残差"],rows)
  }
  function detail(panel){
    if(!field("roll").open)return
    const key=panel.key+"~"+mode()
    if(key!==last){
      const data=panel.items.map(t=>[
        button(t.prefix,()=>render(t.prefix)),t.site,fmt(t.width).split(".")[0],
        ratio(t.pct),range(t),status[t[mode()]],ratio(t.add_pct),ratio(t.first_pct)
      ])
      table("prefix-table",["k","最后换到","每组元素","实测","区间（%）","判定","逐处相加","首处乘 k"],data)
      last=key
    }
    for(const [j,tr] of field("table").querySelectorAll("tbody tr").entries()){
      tr.classList.toggle("selected",j+1===+count.value)
      tr.cells[0].firstChild.setAttribute("aria-pressed",String(j+1===+count.value))
    }
  }
  function plot(){
    if(page.hidden)return
    const panel=read(), data=panel.items, n=data.length
    const k=+count.value, t=data[k-1], pred=prediction()
    const vals=data.flatMap(z=>[z.pct,...bounds(z),...(pred==="off"?[]:[z[pred]])])
    const lo=Math.min(-3,...vals), hi=Math.max(3,...vals)
    const step=[1,2,4,5,10,20,25,50,100,200,500,1000].find(x=>(hi-lo)/x<=6)||2000
    const a=Math.floor(lo/step)*step, b=Math.ceil(hi/step)*step
    const box=field("plot"), w=Math.max(230,box.clientWidth), h=w<560?245:277
    const left=w<440?44:58, right=w-18, bottom=h-31
    const x=i=>left+i*(right-left)/n, y=v=>bottom-(v-a)/(b-a)*(bottom-19)
    const scene=document.createElementNS("http://www.w3.org/2000/svg","svg")
    scene.setAttribute("viewBox","0 0 "+w+" "+h)
    scene.setAttribute("role","img")
    scene.setAttribute("aria-label",panel.label+"，前 "+k+" 处合并版，变化 "+ratio(t.pct)+"。用下方滑块切换位置。")
    const add=(type,attrs,value)=>{
      const e=document.createElementNS(scene.namespaceURI,type)
      for(const [key,v] of Object.entries(attrs))e.setAttribute(key,v)
      if(value!==undefined)e.textContent=value
      scene.append(e)
    }
    const color=key=>"var(--"+key+")"
    const line=(x1,y1,x2,y2,stroke="line",width=1)=>add("line",{x1,y1,x2,y2,stroke:color(stroke),"stroke-width":width})
    const label=(xx,yy,v,anchor)=>add("text",{x:xx,y:yy,fill:color("sub"),"text-anchor":anchor},v)
    const m=mode()==="at2"?2:1
    add("rect",{x:left,y:y(m),width:right-left,height:y(-m)-y(m),fill:color("highlight")})
    for(let u=a;u<=b;u+=step){
      line(left,y(u),right,y(u),u===0?"mid":"line")
      label(left-8,y(u)+4,(u>0?"+":"")+u,"end")
    }
    const stepX=w<520?10:5
    for(let j=0;j<=n;j++){
      if(j!==n && (j%stepX||n-j<stepX*.55))continue
      label(x(j),bottom+21,j,"middle")
    }
    const points=data.map(z=>[x(z.prefix),y(z.pct)])
    for(const z of data){
      const [low,high]=bounds(z)
      line(x(z.prefix),y(low),x(z.prefix),y(high),"mid",1.45)
    }
    if(pred!=="off"){
      const curve=[[left,y(0)],...data.map(z=>[x(z.prefix),y(z[pred])])]
      add("polyline",{fill:"none",stroke:color("tag"),"stroke-width":1.6,"stroke-dasharray":"6 4",points:curve.join(" ")})
    }
    const curve=[[left,y(0)],...points]
    for(let j=0;j<n;j++){
      if(accept(data[j]) && (!j||accept(data[j-1])))line(...curve[j],...curve[j+1],"ink",1.55)
    }
    line(x(k),15,x(k),bottom,"pick",1.4)
    for(const [i,[cx,cy]] of points.entries()){
      const z=data[i], m=z[mode()]
      if(accept(z)){
        add("circle",{cx,cy,r:i+1===k?5.3:w<480?1.8:2.8,fill:color(tone[m]),stroke:color("paper"),
                      "stroke-width":i+1===k?1.5:.6,"data-k":z.prefix})
      }else{
        line(cx-2,cy-2,cx+2,cy+2,"tag",2)
        line(cx+2,cy-2,cx-2,cy+2,"tag",2)
      }
    }
    scene.onclick=e=>{
      const box=scene.getBoundingClientRect()
      const pixel=(e.clientX-box.left)*w/box.width
      render(Math.round(n*(pixel-left)/(right-left)))
    }
    box.replaceChildren(scene)
  }
  function render(pos,write=true){
    activateStudy("prefix")
    const panel=read(), n=panel.items.length
    const k=Number.isInteger(pos)?Math.min(n,Math.max(1,pos)):1
    count.max=n
    count.value=k
    const t=panel.items[k-1]
    const pred=prediction()
    text("n",k+" / "+n)
    mark("effect",ratio(t.pct),t)
    mark("state",status[t[mode()]],t)
    text("bounds",range(t))
    text("processes","两轮 "+ratio(t.process1)+"、"+ratio(t.process2))
    field("baseline").hidden=pred==="off"
    text("forecast",pred==="off"?"已隐藏":ratio(t[pred]))
    text("error",pred==="off"?"只显示整模结果":t.usable?"绝对误差 "+fmt(Math.abs(t[pred]-t.pct))+" 个百分点":"未通过有效性检查")
    text("here","最后换到 "+t.site+"，每组 "+t.width.toLocaleString("zh-CN")+" 个元素。计时组 "+(t.panel+1)+"，两轮旧版对照最大偏差 "+fmt(t.max_drift)+"%。图中淡色带表示判定范围。")
    field("split").hidden=!(panel.model==="resnet" && panel.batch===16)
    text("split","该批量的图分三组采集。每组有独立的两份旧版对照，所有组重放相同输入。")
    const states=panel.items.map(z=>z[mode()])
    const first=states.indexOf("gain")+1
    const permanent=states.findLastIndex(label=>label!=="gain")+2
    const start=first?"首个确认加速的位置数是 "+first+"。":"没有确认加速的替换范围。"
    const durable=permanent<=n?"从 "+permanent+" 处到全换的每一步都确认加速。":"没有一直保持确认加速到全换的区间。"
    text("plan",start+durable+"这里的先后顺序按一次前向的调用次序固定。")
    plot()
    contexts(panel)
    detail(panel)
    if(write){
      const hash=["gn",panel.key,mode(),pred,k].join("~")
      if(location.hash!=="#"+hash){
        if(location.hash.startsWith("#gn~"))history.replaceState(null,"","#"+hash)
        else location.hash=hash
      }
    }
  }
  function restore(){
    const [,name,method,pred,i]=location.hash.slice(1).split("~")
    for(const [key,v] of [["setting",name],["mode",method],["pred",pred]]){
      const control=field(key)
      control.value=v||""
      if(control.selectedIndex===-1)control.selectedIndex=0
    }
    render(Number(i),false)
  }
  function download(){
    const panel=read()
    const columns=Object.keys(panel.items[0])
    const head=["pr","model","size","batch",...columns]
    const values=panel.items.map(t=>[1112,panel.model,panel.size,panel.batch,...columns.map(key=>t[key])])
    const quote=s=>'"'+String(s).replaceAll('"','""')+'"'
    const csv=[head,...values].map(r=>r.map(quote).join(",")).join("\r\n")
    const href=URL.createObjectURL(new Blob(["\uFEFF"+csv+"\r\n"],{type:"text/csv;charset=utf-8"}))
    const a=node("a")
    a.download="gn-1112-"+panel.key+".csv"
    a.href=href
    a.click()
    setTimeout(()=>URL.revokeObjectURL(href),1000)
  }
  field("setting").onchange=()=>render(1)
  field("mode").onchange=field("pred").onchange=count.oninput=()=>render(+count.value)
  field("first").onclick=()=>render(1)
  field("last").onclick=()=>render(read().items.length)
  field("roll").ontoggle=()=>detail(read())
  field("csv").onclick=download
  view.onclick=()=>render(+count.value)
  window.addEventListener("resize",plot)
  return {restore,available:true}
})()
