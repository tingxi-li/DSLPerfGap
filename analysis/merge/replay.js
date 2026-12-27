// S. Rule 0 only screens, 1 verifies the first alert, 2 continues after a false alert.
const rules=["只计初筛","复核首报即停","未复现就继续"]
const metrics=["found","unresolved","repeats","seconds","over","started"]
const allCost=joint&&later.every(group=>subjects.some(x=>x.series===group&&x.ns))
function charged(p,method,rule,key){
  if(method===5)return {values:p.randomCost[key][rule]}
  const n=Number(key.slice(2))
  const timed=key[1]==="s"
  const end=timed?Math.round(n*1e9):Infinity
  const ordered=[...p.held].sort((a,b)=>order(a,b,method))
  let spent=0, repeats=0, found=0, unresolved=0
  const steps=[]
  for(const c of ordered){
    if((!timed&&steps.length>=n)||spent>=end)break
    const cost=p.ns[c.i]
    const step={name:c.name,i:c.i,dt:cost[0]}
    spent+=cost[0]
    steps.push(step)
    if(spent>end){step.note="首测超时";break}
    if(!c.alarm){step.note="未报警";continue}
    unresolved=1
    if(!rule){step.note="报警";found=+c.label;break}
    step.note="复核未完成"
    for(let i=1;i<=2&&spent<end;i++){
      spent+=cost[i]
      step.dt+=cost[i]
      repeats++
      if(i===2&&spent<=end){
        unresolved=0
        found=+c.label
        step.note=found?"确认回归":"未复现"
      }
    }
    if(rule===1||unresolved||found)break
  }
  if(!Number.isSafeInteger(spent))throw RangeError("Cost outside safe integer range")
  return {values:[found,unresolved,repeats,spent/1e9,+(spent>end),steps.length],steps}
}
function showCost(subject){
  const allowed=state.gain===1.1&&state.cut===1.2&&plan<6&&current.admitted.length>0&&
    current.admitted.every(p=>p.ns)
  $("cost").hidden=!allowed
  $("steps").hidden=!allowed||!subject.passed
  if(!allowed)return
  const time=$("deadline").value
  const key=(state.floor?"a":"r")+(time==="q"?"q"+state.budget:"s"+time)
  const cap=time==="q"?state.budget+" 个新输入":time+" 秒"
  const n=current.positives.length
  const first=plan===5?"随机无放回抽样":captions[plan]
  $("costbasis").textContent="每项限额为 "+cap+"，按"+first+"计算。"+current.admitted.length+" 个放行 PR 中有 "+n+" 个确认回归。"
  const col=plan===5?"":"<th>随机定位</th>"
  const title="<thead><tr><th>处理方式</th><th>定位</th>"+col+
    "<th>待定</th><th>复测次</th><th>超时 PR</th><th>合计秒</th></tr></thead>"
  const stats=rules.map((name,r)=>{
    const chosen=current.admitted.map(p=>charged(p,plan,r,key).values)
    const rand=sum(current.admitted.map(p=>charged(p,5,r,key).values[0]))
    return {name,rand,fields:metrics.map((_,j)=>sum(chosen.map(c=>c[j])))}
  })
  $("fees").innerHTML='<table>'+title+'<tbody>'+stats.map(({name,rand,fields},r)=>{
    const [found,unresolved,repeats,seconds,over]=fields
    const compare=plan===5?"":"<td>"+count(rand)+"</td>"
    return '<tr data-result="'+[...fields,rand].join(",")+'"><th>'+name+'</th><td><b>'+count(found)+'</b></td>'+
      compare+'<td>'+(r?count(unresolved):"—")+'</td><td>'+count(repeats)+'</td><td>'+count(over)+
      '</td><td>'+fmt(seconds)+'</td></tr>'
  }).join("")+'</tbody></table>'
  const [base,check,follow]=stats.map(s=>s.fields)
  $("surcharge").textContent=(n?"计入两次复测，首报定位数从 "+count(base[0])+" 变为 "+count(check[0])+
    "。未复现后继续查找，"+(follow[0]-check[0]>1e-8?"多定位 "+count(follow[0]-check[0])+" 项":"定位数不变")+
    (follow[3]-check[3]>0.005?"，多花 "+fmt(follow[3]-check[3])+" 秒。":"。"):
    "当前没有确认回归，仅比较复核负担。")+(plan===5?"全部列为精确期望。":"随机定位列是相同预算下随机顺序的期望值。")
  if(!subject.passed)return
  const {values,steps}=charged(subject,plan,2,key)
  const [found,unresolved,repeats,seconds]=values
  $("steps").innerHTML="<h3>未复现就继续 · "+cap+"</h3>"
  if(!steps){
    $("steps").innerHTML+='<p>随机抽样预计做 '+count(repeats)+' 次复测，花费 '+fmt(seconds,3)+' 秒。按时确认概率 '+
      fmt(found*100,1)+'%，到期仍待复核的概率 '+fmt(unresolved*100,1)+'%。</p>'
    return
  }
  $("steps").innerHTML+='<p>合计 '+fmt(seconds,3)+' 秒，含 '+repeats+' 次复测。按测试次序查看计时。</p>'+
    '<div class="picks">'+steps.map((step,j)=>
    '<button type="button" data-step="'+step.i+'" aria-label="'+esc(step.name)+'，'+step.note+'">'+
    (j+1)+" · "+step.note+" "+fmt(step.dt/1e6,1)+" ms</button>").join("")+'</div>'
  for(const button of $("steps").querySelectorAll("button"))
    button.addEventListener("click",()=>{
      $("casegrid").querySelector('button[data-i="'+button.dataset.step+'"]').click()
      $("detail").scrollIntoView({block:"center"})
    })
}
$("deadline").addEventListener("change",()=>showCost(current.tests.find(x=>x.uid===selected)))
$("goCost").hidden=!allCost
$("goCost").addEventListener("click",()=>{
  $("sample").value="review"
  $("gain").value="1.1"
  $("cut").value="1.2"
  $("deadline").value="0.25"
  if(plan===6)plan=3
  redraw()
  $("cost").scrollIntoView({block:"center"})
})
