"use strict";
const $=id=>document.getElementById(id);
const {items,methods,projects}=JSON.parse($("payload").textContent);
const q=id=>items.find(a=>a.id===id);
const esc=s=>String(s).replace(/[&<>"']/g,ch=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
const fmt=(x,k=2)=>x==null?"—":x.toFixed(k);
const ms=x=>x>=1?fmt(x)+" 秒":fmt(x*1000,1)+" ms";
const sign=(x,k=2)=>x==null?"—":(x>0?"+":"")+fmt(x,k)+"%";
const tags={hit:"定位",miss:"漏报",noise:"报警未确认",neutral:"两者皆无"};
const marks={hit:"✓",miss:"×",noise:"!",neutral:"·"};
const status={loss:"回归",gain:"加速",bounded:"界内",unresolved:"未定",open:"未定",inside:"界内",invalid:"不可比",unstable:"对照不稳"};
const modelNames={tiny:"TinyLlama 1.1B",qwen:"Qwen2.5 0.5B",pythia:"Pythia 410M",q25_3:"Qwen2.5 3B",smol17:"SmolLM2 1.7B"};
const initial={pr:"11053",rule:"extremes",budget:1,method:"actual"};
let state={...initial};
const score=(test,i,job,summary)=>{
  const before=summary==="replay";
  const [idx,cost,ratio,alarm]=test;
  const base=i.examples[idx];
  return {...base,cost:before?base.prevCost:cost,ratio:before?base.prevRatio:ratio,alarm:before?base.prevAlarm:alarm};
};
function outcome(i,job,summary,budget) {
  const flags=job.flags[budget+(summary==="replay"?6:0)];
  const count=1+(flags&1);
  const found=!!(flags&4);
  const alarm=!!(flags&2);
  const over=!!(flags&8);
  const seq=job.tests.map(x=>score(x,i,job,summary));
  const charges=seq.slice(0,count).reduce((a,b)=>a+b.cost,0);
  const suite=summary==="replay"?job.prevCost:job.cost;
  const gate=summary==="replay"?job.prevGate:job.gate;
  const speed=summary==="replay"?job.prevSpeed:job.speed;
  const status=found?"hit":alarm?"noise":i.loss?"miss":"neutral";
  return {count,found,alarm,over,charges,suite,seq,gate,speed,status};
}
const current=(i,r)=>i.trials[r].map(test=>outcome(i,test,state.method,state.budget));
const losses=i=>i.settings.filter(x=>x[2]==="loss").length;
function tabList(){
  $("panels").innerHTML=Object.entries(projects).map(([name,label])=>'<button data-id="'+name+'">'+label+
       " · "+items.filter(x=>x.panel===name).length+" 项</button>").join("");
}
function select(patch,link=true) {
  const selected={...state,...patch};
  if (!q(selected.pr)) selected.pr=initial.pr;
  if (!Object.hasOwn(methods,selected.rule)) selected.rule=initial.rule;
  if (!["actual","replay"].includes(selected.method)) selected.method=initial.method;
  if (!Number.isInteger(selected.budget)||selected.budget<0||selected.budget>5) selected.budget=initial.budget;
  state=selected;
  if(link){
    const id=new URLSearchParams(state).toString();
    if(location.hash.slice(1)!==id) history.replaceState(null,"","#"+id);
  }
  const i=q(state.pr);
  $("budget").value=state.budget;
  for(const [el,value] of [["panels",i.panel],["methods",state.method]])
    for(const b of $(el).querySelectorAll("button"))b.setAttribute("aria-pressed",b.dataset.id===value);
  grid(i);
  inspector(i);
}
function fromLink(){
  const h=new URLSearchParams(location.hash.slice(1));
  const choice={...initial};
  for (const k of Object.keys(initial)) if (h.has(k)) choice[k]=k==="budget"?Number(h.get(k)):h.get(k);
  select(choice,false);
}
function grid(item) {
  const group=items.filter(i=>i.panel===item.panel);
  const positive=group.filter(i=>i.loss).length;
  const deployed=group.filter(i=>i.settings.length).length;
  const risk=group.filter(i=>i.model==="loss").length;
  $("caption").textContent=group.length+" 项中 "+positive+" 项在增测表内确认回归。组内 "+deployed+" 项接入模型，其中 "+risk+" 项确认整模变慢。";
  let text='<thead><tr><th scope="col">补测顺序</th>';
  for (const i of group) {
    const style=[i.id===item.id?"pick":"",i.model==="loss"?"modelLoss":""].join(" ");
    text+='<th scope="col" class="'+style+'" title="'+esc(i.repo+" · "+i.op)+(i.model==="loss"?" · 有整模回归":"")+'"><small>'+esc(i.op)+'</small>#'+i.id+'</th>';
  }
  text+='<th scope="col">定位数</th><th scope="col">总秒数</th></tr></thead><tbody>';
  for(const [rule,name] of Object.entries(methods)){
    let total=0,hits=0;
    text+='<tr class="'+(rule===state.rule?'selected':'')+'"><th scope="row">'+esc(name)+'</th>';
    for(const i of group) {
      const pts=current(i,rule);
      total+=pts.reduce((a,b)=>a+b.charges,0)/3;
      hits+=pts.filter(a=>a.found).length/3;
      const chosen=i.id===item.id && rule===state.rule;
      const label=esc(name+" · "+i.repo+" #"+i.id+" · "+pts.map(x=>tags[x.status]).join("、"));
      text+='<td class="'+(item.id===i.id?"pick":"")+'"><button data-rule="'+rule+'" data-id="'+i.id+'" aria-pressed="'+chosen+
         '" title="'+label+'" aria-label="'+label+'">'+pts.map(x=>'<i class="'+x.status+'">'+marks[x.status]+'</i>').join("")+"</button></td>";
    }
    text+='<td class="score number">'+fmt(hits)+'</td><td class="number">'+fmt(total)+'</td></tr>';
  }
  const old=$("grid").parentElement.scrollLeft;
  $("grid").innerHTML=text+"</tbody>";
  const box=$("grid").parentElement;
  box.scrollLeft=old;
  const chosen=$("grid").querySelector('button[aria-pressed="true"]').getBoundingClientRect();
  const edge=box.getBoundingClientRect();
  const sticky=$("grid").querySelector('th').getBoundingClientRect().right;
  if(chosen.left<sticky || chosen.right>edge.right)
    box.scrollLeft+=chosen.left-sticky-(edge.right-sticky-chosen.width)/2;
}
function fields(x){
  return Object.entries(x).map(([k,v])=>esc(k)+" = "+esc(JSON.stringify(v))).join("\n");
}
function inputRow(u,j,v) {
  const taken=j<v.count;
  const late=v.over&&j===v.count-1;
  const ratio=u.ratio==null?"无有效值":fmt(u.ratio,3)+" 倍";
  const prefix=(j+1)+" · "+esc(u.edit);
  const action=!taken?"未计入":late?"超时":u.ratio==null?"校验未通过":u.alarm?"报警":"未报警";
  const evidence=u.lo==null?"校验未通过":fmt(u.lo,3)+" 至 "+fmt(u.hi,3);
  const badge=u.loss?(u.joint?"确认回归，同时界限通过":"确认回归"):(status[u.status]||"未定");
  const sources=u.origins.map(([id,edit,flip,reported,s,params])=>'<details><summary>原例 '+id+' · '+esc(edit)+'</summary>'+
     '<p>公开加速比 '+fmt(reported,3)+'×，本机复测'+status[s]+(flip?'。与该补测确认方向反转。':'。')+'</p>'+
     '<pre>'+fields(params)+'</pre></details>').join("");
  return '<details class="probe '+(taken?"":"inactive")+'"><summary>'+prefix+
    '<span>'+action+'　新 / 旧 '+ratio+'　'+ms(u.cost)+'</span></summary>'+
    '<p>复测区间 '+evidence+' · '+badge+'</p><p>补测 '+u.index+' 可由 '+u.alternatives+' 个原例得到</p>'+
    '<pre>'+fields(u.params)+'</pre>'+sources+'</details>';
}
function trialCard(v,r) {
  const title=v.found?"定位":v.alarm?"报警未确认":v.over?(v.status==="miss"?"超时漏报":"超时"):v.status==="neutral"?"未报，无已知回归":"漏报";
  const tested=v.seq.slice(0,v.count);
  let explanation="";
  if(v.over) explanation="最后一项超时，按全额计费。";
  else if(v.status==="miss")
    explanation=tested.some(x=>x.loss)?"测到了已确认的回归输入，本轮未报警。":
      v.seq.slice(v.count).some(x=>x.loss)?"未执行到能确认回归的下一项。":"计入的输入均未确认回归，表中另有回归输入。";
  else if(v.status==="noise") explanation="首次报警的输入未通过独立确认。";
  const hz=v.speed==null?"无有效比值":fmt(v.speed)+"×";
  const probes=v.seq.map((x,j)=>inputRow(x,j,v)).join("");
  return '<article class="trial"><div class="label"><strong>第 '+(r+1)+' 轮</strong><b class="'+v.status+'">'+title+
    '</b></div><p class="muted">原例 '+hz+'，'+(v.gate?"通过":"未通过")+' · '+ms(v.suite)+'</p><p>计入 '+v.count+
    ' 项，共 '+ms(v.charges)+'</p>'+probes+(explanation?'<p class="muted">'+explanation+'</p>':'')+'</article>';
}
function deployment(i) {
  if (!i.settings.length) return "<h3>没有纳入这组整模验证</h3><p>原先另测的 16 个输入未确认这项改动回归，因此没有入选。这不能说明模型上一定安全。</p>";
  const context={original:"最初 16 个留出输入中有确认回归。",additional:"补充组。最初 16 个留出输入和后续的单参数增测都没有确认回归。",rms:"补充组。最初 16 个留出输入没有确认回归，单参数增测中出现了回归。"}[i.group];
  const count=kind=>i.settings.filter(t=>t[2]===kind).length;
  const valid=i.settings.length-count("invalid")-count("unstable");
  const gain=count("gain"), bounded=count("bounded");
  const slow=losses(i);
  const sorted=i.settings.slice().sort((a,b)=>(b[3]??-Infinity)-(a[3]??-Infinity));
  const lines=sorted.map(([model,k,s,x])=>'<tr><th scope="row">'+esc(modelNames[model]||model)+'</th><td>'+esc(k)+'</td><td>'+
     sign(x)+'</td><td class="'+(s==="gain"?"hit":s==="loss"?"miss":"")+'">'+status[s]+"</td></tr>").join("");
  return '<h3>同一 PR 的整模结果</h3><p>'+context+i.settings.length+" 个设置中 "+valid+" 个可比。确认慢逾 1% 有 "+slow+" 个，快逾 1% 有 "+
    gain+" 个，界内 "+bounded+" 个，未定 "+count("unresolved")+" 个。另有 "+count("invalid")+" 个不可比，"+count("unstable")+" 个对照不稳。整模的工作负载可能不同于上面的补测。</p>"+
    '<details><summary>查看全部设置，按耗时增幅排列</summary><div id="deploy" class="scroller" tabindex="0"><table>'+
    "<thead><tr><th>模型</th><th>设置</th><th>耗时变化</th><th>结论</th></tr></thead><tbody>"+lines+"</tbody></table></div></details>";
}
function inspector(i) {
  const data=current(i,state.rule);
  $("selected").textContent=i.repo+" #"+i.id+"　"+i.op+"　/　"+methods[state.rule];
  $("source").href=i.url;
  $("origin").textContent=i.note;
  const stat=(a,b,c)=>'<div class="stat"><small>'+a+'</small><strong>'+b+'</strong><p>'+c+"</p></div>";
  $("facts").innerHTML=stat("原始面板 · 公开 / A100",fmt(i.printed)+"× / "+fmt(i.local)+"×",i.public+" 个原例 · 加速比")+
   stat("增测表中确认回归",i.loss+" / "+i.count,"单参数变化 · "+(i.phase==="direct"?"直接调用":"图回放"))+
   stat("该顺序定位到回归",data.filter(a=>a.found).length+" / 3",data.filter(a=>a.gate).length+" 轮原例再次达标")+
   stat("整模确认回归",i.settings.length?losses(i)+" / "+i.settings.length:"未纳入","另测 16 项有 "+i.first+" 项回归");
  $("trials").innerHTML=data.map(trialCard).join("");
  $("model").innerHTML=deployment(i);
}
tabList();
$("panels").addEventListener("click",event=>{
  const b=event.target.closest("button");if (!b||b.dataset.id===q(state.pr).panel)return;
  const target=items.find(x=>x.panel===b.dataset.id && x.model==="loss")||items.find(x=>x.panel===b.dataset.id);
  $("grid").parentElement.scrollLeft=0;
  select({pr:target.id});
});
$("methods").addEventListener("click",event=>{
  const b=event.target.closest("button");if(b) select({method:b.dataset.id});
});
$("budget").addEventListener("change",()=>select({budget:Number($("budget").value)}));
$("grid").addEventListener("click",event=>{
  const b=event.target.closest("button");if(!b)return;
  select({pr:b.dataset.id,rule:b.dataset.rule});
  $("grid").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  if(window.innerWidth<760)$("inspector").scrollIntoView({block:"start"});
});
window.addEventListener("hashchange",fromLink);
fromLink();
