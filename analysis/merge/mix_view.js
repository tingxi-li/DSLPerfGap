// All chart marks use measured k/8 levels. Do not fit a curve through missing points.
const mix=(()=>{
  const data=JSON.parse(el("mixset").textContent)
  const keys=Object.keys(data)
  const view=el("view-mix")
  if(!keys.length){view.hidden=true;return {available:false}}
  const fields=["mix-model","mix-arm","mix-style","mix-test"]
  const panel=()=>data[el("mix-model").value]
  const arm=()=>el("mix-arm").value
  const test=()=>el("mix-test").value
  const layout=()=>el("mix-style").value
  const banner={lower:"耗时下降",higher:"耗时上升",inside:"在范围内",invalid:"数值未通过",unstable:"旧版漂移",unresolved:"区间跨线"}
  const emission={lower:"差值为负",higher:"差值为正"}
  const order=()=>arm().startsWith("order_")
  const pp=()=>arm()==="route_vs_new"||order()
  const suffix=()=>pp()?" 个百分点":"%"
  const label=t=>((arm()==="order_effect"||arm()==="aa")&&emission[t])||banner[t]
  const effect=u=>signed(u)+suffix()
  let count=2
  let rows=[]
  let active=null
  options("mix-model",keys.map(k=>[k,data[k].name+" · "+data[k].op]))
  const svg=(tag,attrs,txt)=>{
    const obj=document.createElementNS("http://www.w3.org/2000/svg",tag)
    for(const [k,v] of Object.entries(attrs))obj.setAttribute(k,v)
    if(txt!==undefined)obj.textContent=txt
    return obj
  }
  function plotMix(){
    if(el("mix-study").hidden||!rows.length)return
    const frame=el("mix-curves")
    const w=Math.max(210,frame.clientWidth),h=w>490?250:212
    const space=w>490?55:41,r=w>490?22:15
    const margin=test()==="material"?1:0
    const abs=rows.flatMap(t=>[t.low,t.high,t.prior_pct,t.pct])
    const high=Math.max(.04,margin,...abs),low=Math.min(-.04,-margin,...abs)
    const exp=(high-low)/5
    const m=10**Math.floor(Math.log10(exp))
    const gap=m*[1,2,2.5,5,10].find(t=>t*m>=exp)
    const offset=Math.min(18,Math.max(6,(w-space-r)/(rows.length-1)/2))
    const room=w-space-r,step=room/(rows.length-1)
    const x=i=>space+step*(i-rows[0].k)
    const y=v=>17+(h-34)*(high-v)/(high-low)
    const box=svg("svg",{viewBox:"0 0 "+w+" "+h,role:"img",
      "aria-label":"横轴为第二类调用的次数。纵轴按全旧版时间归一化。可用图下按钮逐点查看原始读数。"})
    const add=(tag,attrs,txt)=>box.append(svg(tag,attrs,txt))
    const line=(x1,y1,x2,y2,col,width=1)=>add("line",{x1,y1,x2,y2,stroke:col,"stroke-width":width})
    if(margin)add("rect",{x:space-offset,y:y(1),width:room+offset*2,height:y(-1)-y(1),fill:"var(--soft)"})
    const textSize=w<=360?11:12
    for(let i=Math.ceil(low/gap);i<=Math.floor(high/gap);i++){
      const v=i*gap
      line(space-offset,y(v),w-r+offset,y(v),i===0?"var(--mid)":"var(--line)",i===0?1.3:.8)
      add("text",{x:space-offset-5,y:y(v)+4,"text-anchor":"end",style:"font-size:"+textSize+"px"},String(+v.toFixed(4)).replace("-","−"))
    }
    line(x(count),5,x(count),h-4,"var(--mid)")
    const coords=(key,g)=>g.map(t=>x(t.k)+","+y(t[key])).join(" ")
    add("polyline",{points:coords("prior_pct",rows),stroke:"var(--tag)","stroke-width":2,fill:"none","stroke-dasharray":"5 4"})
    const good=t=>t.valid&&t.stable
    for(let j=1;j<rows.length;j++){
      const a=rows[j-1],b=rows[j]
      if(good(a)&&good(b))line(x(a.k),y(a.pct),x(b.k),y(b.pct),"var(--ink)",1.8)
    }
    for(const t of rows){
      const i=x(t.k),j=y(t.pct)
      const ink=good(t)?"var(--ink)":"var(--mid)"
      const cap=Math.min(6,step/4)
      line(i,y(t.low),i,y(t.high),ink,2)
      for(const v of [t.low,t.high])line(i-cap,y(v),i+cap,y(v),ink,1.6)
      if(t===active)add("circle",{cx:i,cy:j,r:8,fill:"var(--paper)",stroke:"var(--pick)","stroke-width":2})
      add("circle",{cx:i,cy:j,r:t===active?4.5:3.8,fill:good(t)?ink:"var(--paper)",stroke:ink,"stroke-width":1.8})
      const left=t===rows[0]?offset:step/2
      const right=t===rows[rows.length-1]?offset:step/2
      const hit=svg("rect",{x:i-left,y:0,width:left+right,height:h,fill:"transparent",class:"hit"})
      hit.append(svg("title",{},t.k+" / 8　"+effect(t.pct)+" · "+label(t[test()])))
      hit.onclick=()=>pick(t.k)
      box.append(hit)
    }
    frame.replaceChildren(box)
    const selectors=el("mix-picks")
    const half=Math.min(16,step/2)
    selectors.style.marginLeft=(space-half)+"px"
    selectors.style.marginRight=(r-half)+"px"
    for(const cell of selectors.children)cell.style.width=(2*half)+"px"
  }
  function show(){
    const u=panel(), t=active, status=t[test()]
    el("mix-title").textContent=order()?"同一组调用换个顺序，时间差有多大？":"连续 8 次前向，合计耗时会怎样变？"
    el("mix-pr").textContent=u.op+" #"+u.pr+" ↗"
    el("mix-pr").href=u.url
    el("mix-note").textContent=u.name+"。"+u.note+" 第一类为"+u.left+"，第二类为"+u.right+"。"
    el("mix-clock").textContent="第二类调用　"+count+" / 8"
    el("mix-change").className=status
    el("mix-change").textContent=signed(t.pct)+(pp()?" pp":"%")
    el("mix-state").className=status
    el("mix-state").textContent=label(status)
    el("mix-band").textContent="包络 "+signed(t.low)+" 到 "+signed(t.high)+(pp()?" 个百分点":"%")
    el("mix-delta").textContent="8 次合计 "+signed(t.delta)+" μs"
    el("mix-scale").textContent=pp()?"单位为百分点":"单位为 %"
    el("mix-axis").textContent="第二类（"+u.right+"）调用次数"
    const slots=Array.from({length:8},(_,j)=>layout()==="group"?j<count:
        Math.floor((j+1)*count/8)>Math.floor(j*count/8))
    el("mix-slots").replaceChildren(...slots.map(s=>node("i",s?"second":"")))
    el("mix-recipe").textContent=u.left+" × "+(8-count)+"　"+u.right+" × "+count
    el("mix-order").textContent="示例顺序。8 次轮换中有一半按反向运行。"
    el("mix-cue").hidden=Boolean(t.valid&&t.stable)
    el("mix-cue").textContent=!t.valid?"这个组合使用了未通过数值检查的输入。图中空心点仅供核对耗时，不能据此判定加速或回归。":"两份旧版的漂移达到 1%，暂不判定性能方向。"
    const f=u.balance,l=Math.floor(8*f),h=Math.ceil(8*f)
    const numerator=arm()==="new"?"全换新版相对全旧版":arm()==="route_vs_new"?"按输入选择相对全换新版":
                     arm()==="route"?"按输入选择相对全旧版":arm()==="aa"?"两份旧版之间":
                     arm()==="order_effect"?"两种顺序下的新版减旧版之差":"集中相对分散"
    let reading=numerator+"，事前估计 "+effect(t.prior_pct)+"，实测 "+effect(t.pct)+"。"
    if(!t.valid||!t.stable)reading="未通过的组合不参与分界检验。"
    else if(arm()==="new"&&layout()==="spread"){
      const a=rows[l][test()],b=rows[h][test()]
      const sides=[l+" 次时"+label(a),h+" 次时"+label(b)]
      reading+="先前的两次单类测量预计，第二类占 "+fmt(f*100)+"% 时两版本耗时相等。"+sides.join("，")+"。"
    }else if(arm().startsWith("route")){
      reading+="这里预先决定了每次调用选用的图。这个对照需要同时备齐两种实现所需的资源。"
    }
    el("mix-reading").textContent=reading
    const source=u.model==="q3"?"旧实验的首轮筛查值":"旧实验的两轮确认值"
    el("mix-explain").textContent="使用"+source+"。每次"+u.left+"，新版减旧版为 "+signed(u.anchor[0])+
        " μs。每次"+u.right+"，时间差为 "+signed(u.anchor[1])+" μs。两类旧版各需 "+
        u.prior_old.map(t=>fmt(t)+" μs").join("、")+"。"
    el("mix-compare").textContent=(pp()?"单位为占全旧版耗时的百分点。":"单位为相对全旧版的百分比。")+
       "旧版漂移取两轮确认中最大的绝对值。点击次数可切换上方读数。"
    el("mix-source").textContent=u.checks.toLocaleString("zh-CN")+" 项数值检查，涉及两类各 96 个输入批次。"+
      (u.failed?u.failed+" 项未通过，涉及 "+u.bad_inputs+" 个输入批次。":"检查全部通过。")+
      "每批检查三种实现和三个阶段。导出含本组全部 81 个比较，保留两轮数值、均值敏感性分析、冻结预测和同期端点估计。"
    const body=rows.map(q=>{
      const link=button(String(q.k)+" / 8",()=>{pick(q.k);el("mix-title").scrollIntoView({block:"start"})})
      link.id="mix-raw-"+q.k
      return [link,...["prior_pct","pct","low","high","run1","run2"].map(k=>signed(q[k])),
              fmt(q.max_drift)+"%",span("mix-"+q[test()],label(q[test()]))]
    })
    table("mix-numbers",["第二类","事前估计","实测","下界","上界","确认 1","确认 2","旧版漂移","判定"],body,"mix-raw-"+count)
    const picks=el("mix-picks")
    if(picks.childElementCount!==rows.length){
      picks.replaceChildren(...rows.map(q=>{
        const x=button(q.k,()=>pick(q.k))
        x.setAttribute("aria-label","第二类共 "+q.k+" 次")
        return x
      }))
    }
    for(const b of picks.children)b.setAttribute("aria-pressed",String(Number(b.textContent)===count))
    plotMix()
  }
  function pick(k,write=true){
    const choice=el("mix-style")
    if(order())choice.value="group"
    choice.disabled=order()
    rows=panel().cells.filter(t=>t.contrast===arm()&&t.style===layout()).sort((a,b)=>a.k-b.k)
    count=Math.max(rows[0].k,Math.min(rows.at(-1).k,k))
    active=rows.find(t=>t.k===count)
    show()
    if(write){
      const hash=["mix",...fields.map(n=>el(n).value),count].join("~")
      if(location.hash!=="#"+hash)location.hash=hash
    }
  }
  function switchMix(){
    activateStudy("mix")
  }
  function restoreMix(){
    const vals=location.hash.slice(1).split("~")
    switchMix()
    fields.forEach((name,i)=>{
      const field=el(name)
      field.value=vals[i+1]||""
      if(field.selectedIndex<0)field.selectedIndex=0
    })
    const j=Number(vals.at(-1))
    pick(Number.isInteger(j)?j:2,false)
  }
  function downloadMix(){
    const item=panel()
    const fields=Object.keys(item.cells[0])
    const head=[...fields,"stratum0","stratum1","url","balance","selected"]
    const body=item.cells.map(t=>[...fields.map(key=>t[key]),item.left,item.right,item.url,item.balance,t===active?1:0])
    const encode=s=>'"'+String(s).replaceAll('"','""')+'"'
    const value=[head,...body].map(t=>t.map(encode).join(",")).join("\r\n")
    const url=URL.createObjectURL(new Blob(["\uFEFF"+value+"\r\n"],{type:"text/csv;charset=utf-8"}))
    const link=node("a")
    link.href=url
    link.download="mixed-"+item.pr+".csv"
    link.click()
    setTimeout(()=>URL.revokeObjectURL(url),1200)
  }
  el("download-mix").onclick=downloadMix
  view.onclick=()=>{switchMix();pick(count)}
  for(const name of fields)el(name).onchange=()=>{
    if(name==="mix-arm"&&!order())el("mix-style").value="spread"
    pick(name==="mix-model"?Math.ceil(panel().balance*8):count)
  }
  window.addEventListener("resize",plotMix)
  return {restore:restoreMix,available:true}
})()
