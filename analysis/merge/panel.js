"use strict";
(() => {
  const D = JSON.parse(document.querySelector("#archive").textContent);
  const $ = id => document.getElementById(id);
  const controls = [...document.querySelectorAll("[data-mode]")];
  const newTag = (key, value, container) => {
    const t = document.createElement(key);
    if (value != null) t.textContent = value;
    if (container) container.append(t);
    return t;
  };
  const format = v => v.toLocaleString("zh-CN",{minimumFractionDigits:3,maximumFractionDigits:3});
  const mult = v => format(v) + "×";
  const round = v => Number(v.toPrecision(3)).toString();
  let chosen = new Set(), record, mode = 0;
  const presets = (tag) => {
    switch (tag) {
      case "slow": return [record.held[0].i];
      case "empty": return [];
      case "all": return record.held.map(t=>t.i);
      case "loss": return record.held.filter(t=>t.loss).map(t=>t.i);
      case "least": return record.curves[0][record.gk].ids;
      case "total": return record.curves[1][record.tk].ids;
    }
    throw Error(tag);
  };
  // Each binary64 x equals scaled(x) / (2 ** 1074) exactly.
  const view = new DataView(new ArrayBuffer(8));
  const scale = 1n<<1074n;
  function scaled(x) {
    view.setFloat64(0,x);
    const v = view.getBigUint64(0);
    const power = (v>>52n)&2047n, frac=v&((1n<<52n)-1n);
    if (power===0n) return frac;
    return ((1n<<52n)+frac)<<(power-1n);
  }
  function verdict(rows) {
    const input = rows.map(t=>t.ratio);
    const total = field => rows.reduce((m,t)=>m+t[field],0);
    const exact = field => rows.reduce((m,t)=>m+scaled(t[field]),0n);
    const geomean = Math.exp(-input.reduce((s,x)=>s+Math.log(x),0)/rows.length);
    const gpass = input.reduce((s,x)=>s*11n*scaled(x),1n)<=(10n*scale)**BigInt(input.length);
    return {geomean, gpass, summed:total("old")/total("new"), tpass:10n*exact("old")>=11n*exact("new"),
            worst:Math.max(...input), alarms:rows.filter(t=>t.alarm).length};
  }
  function chart(current) {
    const trace = record.curves[mode];
    const k = chosen.size, svg = $("curve"), values=trace.map(t=>t.speed);
    const low=Math.min(1,...values,current)*.967,high=Math.max(1.1,...values,current)*1.067;
    const log=high/low>3, fn=log?Math.log:x=>x;
    const X = n=>47+18.7*n;
    const Y = r=>162-145*(fn(r)-fn(low))/(fn(high)-fn(low));
    svg.replaceChildren();
    const make = (tag,attrs,text) => {
      const z=document.createElementNS("http://www.w3.org/2000/svg",tag);
      for (const key in attrs) z.setAttribute(key,attrs[key]);
      if (text!=null) z.textContent=text;
      svg.append(z);
      return z;
    };
    const title="补测 "+k+" 项，当前 "+mult(current)+"，最低 "+mult(values[k]);
    svg.setAttribute("aria-label",title);
    make("title",{},title);
    const ticks=[1.1];
    for (const t of [1,...(log?[.5,1.5,2,3,5,10,20,40,80,160]:[.8,.9,1.2,1.4,1.6,1.8,2,2.5,3,3.5])]) {
      if (t>=low&&t<=high&&ticks.every(r=>Math.abs(Y(r)-Y(t))>15)) ticks.push(t);
    }
    for (let j=0;j<=16;j+=4) {
      make("line",{class:"guide",x1:X(j),y1:17,x2:X(j),y2:162});
      make("text",{x:X(j),y:180,"text-anchor":"middle"},j);
    }
    for (const value of ticks) {
      make("line",{class:value===1.1?"gate":"guide",x1:X(0),x2:X(16),y1:Y(value),y2:Y(value)});
      make("text",{x:X(0)-7,y:Y(value)+4,"text-anchor":"end"},round(value)+"×");
    }
    make("polyline",{class:"lowest",points:values.map((v,i)=>X(i)+","+Y(v)).join(" ")});
    values.forEach((v,i)=>{
      const dot=make("circle",{cx:X(i),cy:Y(v),r:3.1,class:"dot"});
      const tag=document.createElementNS(svg.namespaceURI,"title");
      tag.textContent="补测 "+i+" 项，最低 "+mult(v);
      dot.append(tag);
    });
    const x=X(k), y=Y(current);
    make("path",{class:"active",d:"M"+x+","+(y-6)+"l6,6 -6,6 -6,-6Z"});
    $("quota").value=k;
    $("apply").disabled=trace[k].ids.every(i=>chosen.has(i));
    $("sliderText").textContent="补测 "+k+" 项　当前 "+mult(current)+" · 最低 "+mult(values[k]);
    $("rangeHint").textContent="拖动选择该数量中加速最低的组合。"+(log?"纵轴为对数刻度。":"")+
      (mode===1&&record.t0<1.1?"按总耗时，未加测时已经低于门槛。":"");
    $("g").setAttribute("aria-pressed",mode===0);
    $("t").setAttribute("aria-pressed",mode===1);
  }
  function selectDisplay(id,number,passed,description) {
    const t=$(id);
    t.dataset.value=String(number);
    t.classList.toggle("refuse",!passed);
    t.querySelector("strong").textContent=mult(number);
    t.querySelector("p").textContent=(passed?"放行":"拦下")+"　"+description;
  }
  function refresh(writeHash=true) {
    const extra=record.held.filter(t=>chosen.has(t.i));
    const selected=[...record.panel,...extra];
    const v=verdict(selected);
    $("size").textContent=record.panel.length+" 个公开输入 ＋ "+extra.length+" 个补测";
    selectDisplay("mean",v.geomean,v.gpass,"原表 "+mult(record.g0)+" · 至少 1.10×");
    selectDisplay("sum",v.summed,v.tpass,"原表 "+mult(record.t0)+" · 至少 1.10×");
    selectDisplay("cap",v.worst,!v.alarms,"新版 / 父版 · 逐项不超过 1.20×");
    const exposed=extra.filter(t=>t.loss).length, all=record.held.filter(t=>t.loss).length;
    const comment = !all ? "这 16 项中没有确认回归。" :
      !exposed ? "当前未选中回归输入。还有 "+all+" 项已在复测中确认。" :
      v.gpass&&v.tpass ? "两种汇总都放行，逐项检查能发现回归。" :
      v.gpass ? "几何平均仍会放行。" : v.tpass ? "总耗时加速仍会放行。" : "两种汇总都低于门槛。";
    $("verdict").textContent="补测报警 "+v.alarms+" 项，复测确认 "+exposed+" 项。"+comment;
    $("smallCount").textContent="补测 "+chosen.size+" 项";
    $("smallMean").textContent="平均 "+mult(v.geomean);
    $("smallTotal").textContent="总计 "+mult(v.summed);
    $("smallRisk").textContent="报警 "+v.alarms+" 项";
    $("smallMean").classList.toggle("bad",!v.gpass);
    $("smallTotal").classList.toggle("bad",!v.tpass);
    $("smallRisk").classList.toggle("bad",v.alarms!==0);
    for(const b of controls) {
      const list=presets(b.dataset.mode);
      b.disabled=b.dataset.mode==="loss"&&!list.length;
      b.setAttribute("aria-pressed",!b.disabled&&list.length===chosen.size&&list.every(i=>chosen.has(i)));
    }
    const scenario=record.example;
    $("added").hidden=!scenario;
    if(scenario) {
      const p=(scenario.prob*100).toFixed(3);
      const note=scenario.limit?"两轮复测的同时区间均支持这次翻转。":
        scenario.repeat?"两轮复测均重现这次翻转，同时区间不足以确认。":"仅首轮翻转。";
      $("scenario").textContent="保留确认慢点 "+scenario.signals+"，几何平均从拒绝变为放行。"+
        note+"随机补测顺序中，有 "+p+"% 至少出现一次同样标准的翻转。";
      for(const [id,ids] of [["fewer",scenario.left],["more",[...scenario.left,scenario.added]]]) {
        const btn=$(id);
        btn.textContent=(id==="more"?"再加输入 "+scenario.added:"先选 "+scenario.left.join("、"));
        btn.setAttribute("aria-pressed",ids.length===chosen.size && ids.every(i=>chosen.has(i)));
      }
    }
    for (const box of $("candidates").querySelectorAll("input")) {
      box.checked=chosen.has(Number(box.value));
      box.closest(".entry").classList.toggle("chosen",box.checked);
    }
    chart(mode===0?v.geomean:v.summed);
    if (writeHash) {
      const part="#"+record.pr+"/"+([...chosen].sort((a,b)=>a-b).join(",")||"-")+"/"+(mode?"t":"g");
      if (location.hash!==part) {
        try {history.replaceState(null,"",part);} catch { location.hash=part; }
      }
    }
  }
  function choose(indices) {
    chosen=new Set(indices);
    refresh();
  }
  const timing = x => x.note+"　首轮父版 "+format(x.old)+" µs · 合并版 "+format(x.new)+" µs";
  function inputs() {
    const root=$("candidates");
    root.replaceChildren();
    for(const x of record.held) {
      const row=newTag("div",null,root);
      row.className="entry";
      const box=newTag("input",null,row);
      box.type="checkbox";
      box.value=x.i;
      box.setAttribute("aria-label","补测输入 "+x.i+"，"+x.title);
      box.addEventListener("change",()=>{
        box.checked?chosen.add(x.i):chosen.delete(x.i);
        refresh();
      });
      const details=newTag("details",null,row);
      const head=newTag("summary",null,details);
      const name=newTag("b",null,head);
      newTag("small","ID "+x.i,name);
      name.append(x.title);
      newTag("output",mult(x.ratio),head).className=x.alarm?"bad":"";
      newTag("span",x.loss?"确认回归":"未确认",head).className=x.loss?"bad":"";
      newTag("p",timing(x),details);
      x.bounds.forEach((z,j)=>{
        newTag("p","复测 "+(j+1)+"　"+mult(z[1])+"　区间 ["+format(z[0])+", "+format(z[2])+"]",details);
      });
    }
    $("originalTitle").textContent="原表保留的 "+record.panel.length+" 个公开输入";
    const group=$("base");
    group.replaceChildren();
    for(const x of record.panel) {
      const row=newTag("div",null,group);
      row.className="example";
      newTag("b","ID "+x.i+"　"+x.title,row);
      newTag("p",timing(x),row);
      newTag("p","公开加速　"+x.reports.map(([name,v])=>name+" "+mult(v)).join(" · "),row);
      newTag("p","本机配对加速 "+mult(1/x.ratio),row);
    }
  }
  function load(pr,ids,metric) {
    record=D.find(z=>z.pr===Number(pr))||D.find(t=>t.pr===11053);
    mode=metric==="t"?1:0;
    $("which").value=record.pr;
    $("upstream").href=record.url;
    const focus=record.strict?"两种汇总在所有补测组合下都通过，另有已确认的单项回归。":"";
    $("docket").textContent=(record.sample==="later"?"后续样本":"两框架扩样")+"　·　"+
          (record.phase==="graph"?"图重放":"直接提交")+"　·　每个输入独立运行三轮。"+
          (record.alt?"原文比较基线与本机的父版本不同。":"")+focus;
    $("floors").replaceChildren(newTag("b","复测中的保守下界"),
        "　对这个 PR 的原表以及所有加测组合，几何平均加速下界为 "+mult(record.low)+
        "，总耗时加速下界为 "+mult(record.sumlow)+
        "。比较两轮复测及两份父版，校正多个输入和指标后取最不利的界限。下界没到 1.10× 只能说明证据不足。");
    inputs();
    const nums=/^\d+(,\d+)*$/.test(ids||"")?ids.split(",").map(Number):[];
    const ok=nums.length>0&&nums.every(i=>record.held.some(t=>t.i===i));
    choose(ids==="-"?[]:(ok?nums:presets("slow")));
  }
  for(const [subset,title] of [["later","后续样本 · 9 项"],["framework","框架扩样 · 8 项"]]) {
    const group=newTag("optgroup",null,$("which"));
    group.label=title;
    for(const x of D.filter(t=>t.sample===subset)) {
      const z=newTag("option",x.project+" #"+x.pr+" · "+x.op,group);
      z.value=x.pr;
    }
  }
  for (const id of ["fewer","more"]) $(id).addEventListener("click",()=>{
    const scenario=record.example;
    if(!scenario) return;
    mode=0;
    choose(id==="more"?[...scenario.left,scenario.added]:scenario.left);
  });
  for (const button of controls) button.addEventListener("click",()=>{
    const tag=button.dataset.mode;
    if (tag==="least"||tag==="total") mode=Number(tag==="total");
    choose(presets(tag));
  });
  $("quota").addEventListener("input",e=>choose(record.curves[mode][Number(e.target.value)].ids));
  for (const [index,id] of ["g","t"].entries()) $(id).addEventListener("click",()=>{mode=index;refresh();});
  $("apply").addEventListener("click",()=>choose(record.curves[mode][chosen.size].ids));
  function follow() {
    $("mini").hidden=$("verdict").getBoundingClientRect().bottom>25;
  }
  window.addEventListener("scroll",follow,{passive:true});
  window.addEventListener("resize",follow);
  $("which").addEventListener("change",e=>load(e.target.value));
  function navigate() {load(...location.hash.slice(1).split("/"));}
  window.addEventListener("hashchange",navigate);
  navigate();
  follow();
})();
