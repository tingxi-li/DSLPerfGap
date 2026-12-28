"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const el = id => document.getElementById(id);
const esc = x => String(x ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const fmt = (v, digits=3) => {
  if (v === null || v === undefined || v === "") return "—";
  return Number(v).toLocaleString("en-US", {maximumFractionDigits: digits});
};
const ratio = x => x == null ? "—" : x > 0 && x < .001 ? x.toPrecision(3) : fmt(x);
// A lower endpoint of 1.200000078 passes the strict gate even though three digits would show 1.2.
const endpoint = x => x != null && (Math.abs(x-1.2)<.0005 || Math.abs(x-1/1.1)<.0005) ? fmt(x,9) : ratio(x);
const count = (items, fn) => items.filter(fn).length;
const tag = (v, cls="") => `<span class="badge ${cls}">${esc(v)}</span>`;
const n = v => `<td class="num">${v}</td>`;
const col = v => `<td>${v}</td>`;
const btn = (name, id, label) => `<button type="button" class="text" data-${name}="${esc(id)}">${esc(label)}</button>`;
const link = (obj,text) => `<a href="${esc(obj.url)}" target="_blank" rel="noopener noreferrer">${esc(text)}</a>`;
const table = (head, rows, style="") =>
  `<table class="${style}"><thead><tr>${head.map(x => x.startsWith(">") ?
    `<th class="num" scope="col">${esc(x.slice(1))}</th>` : `<th scope="col">${esc(x)}</th>`).join("")}</tr></thead>
    <tbody>${rows.join("") || `<tr><td colspan="${head.length}">这个范围内没有记录。</td></tr>`}</tbody></table>`;
const row = (cells, flag=false) => `<tr${flag ? ' class="selected"' : ''}>${cells.join("")}</tr>`;
const card = (title, value, text, cls="") => `<div class="count"><div class="label">${title}</div>
  <div class="big ${cls}">${value}</div><div class="note">${text}</div></div>`;
const fraction = (a,b) => `${fmt(a)} <small>/ ${fmt(b)}</small>`;
const labels = {loss:"回退", gain:"加速", other:"未定", missing:"缺失", withdrawn:"已撤回",
  invalid:"无效", support:"支持", refute:"反驳", unresolved:"未定", parity:"相当",
  confirmed:"确认", no_confirmation:"通过 · 未确认", below_gate:"未通过", ineligible:"无资格"};
const why = {resource:"共享内存不足", execution:"执行失败", numeric:"数值不合格", probe_error:"预检失败",
  probe_numeric:"预检数值不合格", withdrawn:"撤回", rejected_reference:"参考实现未通过", ok:"有效"};
const reasons = x => x.split(" ").map(v => why[v] || v).join("、");
const badge = x => tag(labels[x] || x || "缺失", ({confirmed:"loss", no_confirmation:"neutral", missing:"error",
  ineligible:"error", invalid:"error", withdrawn:"error"})[x] || x);
const tests = {component:"受控干预", native_direction:"历史方向", native_prediction:"完整预测", reversal:"端点反转"};
const judgement = x => x === "" ? tag("不适用") : badge(x);
const gpu = ["A100","GPU 0","GPU 1","GPU 2","GPU 3"];
const records = D.pairs;
const change = p => D.changes[p.id];
const key = p => p.id + ":" + p.i;
const category = p => !p.common ? "excluded" : p.state.join("/");
const states = ["gain","other","loss"];
const tone = (a,b) => a===b && a!=="other" ? a : a==="loss" && b==="gain" ? "reverse" : b==="loss" ? "new" : "rest";
const color = p => tone(...p.state);
const rank = {reverse:0, new:1, loss:2, rest:3, gain:4};
const lower = v => v.toLocaleLowerCase();
const searchable = new Map(records.map(p => {
  const c = change(p);
  return [key(p),lower([c.repo,c.pr,c.f,c.op,p.name,p.params,"#"+c.pr,"@"+p.i].join(" "))];
}));
const byKey = new Map(records.map(p => [key(p),p]));
const state = {range:[], view:[], pick:null, cell:"", full:false, limit:50, prId:null};
const what = p => `${change(p).repo} #${change(p).pr} · 输入 ${p.i}`;
el("sha").textContent = D.revision.slice(0,12);

function showTab(name) {
  document.querySelectorAll("main>section").forEach(s => s.hidden = s.id !== name);
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.tab === name)));
  if (name === "changes") renderChanges();
  if (name === "alerts") renderAlerts();
  if (name === "matched") renderMatched();
  if (name === "neighbors") renderEdits();
  if (name === "transfer") renderTransfer();
  if (name === "isolation") renderHost();
  if (name === "coverage") coverage();
  if (name === "models") renderModels(true);
}
el("repeatLabel").hidden=!records.some(p=>p.replays);
function fourBoards(p) {
  return p.replays?.length===4 && p.replays.every(w=>states.includes(w[0])) &&
    change(p).replays.every(t=>t!=="ineligible");
}
function boardMatch(p,filter) {
  if (!filter) return true;
  if (!fourBoards(p)) return false;
  const tags=new Set(p.replays.map(w=>w[0]));
  if (filter==="vary") return tags.size>1;
  if (filter==="partLoss") return tags.has("loss") && tags.size>1;
  if (tags.size!==1) return false;
  if (filter==="reverse") return !!p.common &&
    ((p.state[0]==="gain" && tags.has("loss")) || (p.state[0]==="loss" && tags.has("gain")));
  return filter==="same" || tags.has(filter.slice(0,-1));
}
function refresh(reset=false) {
  if (reset) {
    state.cell = ""; state.limit = 50; state.pick = null;
  }
  const scope = el("scope").value, repeat=el("repeatFilter").value;
  const terms = lower(el("find").value.trim()).split(/\s+/).filter(Boolean);
  state.range = records.filter(p => (scope === "all" || p[scope]) && boardMatch(p,repeat) &&
    (state.prId === null || p.id === state.prId) && terms.every(t => searchable.get(key(p)).includes(t)));
  const complete = state.range.filter(p => p.common);
  const a = count(complete, p => p.state[0] === "loss");
  const b = count(complete, p => p.state[1] === "loss");
  const both = count(complete,p => category(p) === "loss/loss");
  const reversed = count(complete,p => category(p) === "loss/gain");
  const changed = count(complete, p => p.state[0] !== p.state[1]);
  const prs = new Set(complete.map(p => p.id)).size;
  state.view = state.range.filter(p => !state.cell || category(p) === state.cell)
    .sort((u,v) => v.common-u.common || rank[color(u)]-rank[color(v)] || u.id-v.id || u.i-v.i);
  if (!state.view.some(q => q === state.pick)) state.pick = state.view[0] || null;
  el("counts").innerHTML = card("完整可比的留出输入", fmt(complete.length), `覆盖 ${fmt(prs)} 个 PR`) +
    card("A100 → Ada 回退数", `${a} <small>→</small> ${b}`, `Ada 新增 ${b-both} 条回退`) +
    card("同一输入复现回退", fraction(both,a), `另有 ${reversed} 条从回退转为加速`, "loss") +
    card("两台设备判定相同", complete.length ? fmt(100*(1-changed/complete.length),1)+"%" : "—",
      `${fmt(changed)} 条判定有变化`);
  el("clear").disabled = !state.cell;
  el("matrix").innerHTML = '<span>A100 ↓</span>' + states.map(x=>`<span>Ada ${labels[x]}</span>`).join("") +
    states.map(a => `<span>${labels[a]}</span>` + states.map(b => {
      const k = a+"/"+b, v = count(complete, p => category(p) === k);
      return `<button class="cell-${tone(a,b)}" aria-label="A100 ${labels[a]}，Ada ${labels[b]}，${v} 条"
        data-cell="${k}" aria-pressed="${state.cell === k}" ${v ? "" : "disabled"}>${fmt(v)}</button>`;
    }).join("")).join("");
  const rest = state.range.length - complete.length;
  el("noPair").innerHTML = rest ? btn("cell","excluded",`另有 ${rest} 条不具共同资格 · 查看`) : "";
  draw();
  showDetails();
  renderRows();
}
function draw() {
  const r = +el("round").value;
  const points = state.view.filter(p => p.common);
  const scaled = v => Math.log2(v);
  const exponents = points.flatMap(p => [scaled(p.x[r]), scaled(p.y[r])]);
  const left = 78, top = 24, size = 475, right=left+size, bottom=top+size;
  const low = state.full ? Math.floor(Math.min(-3,...exponents)) : -3;
  const high = state.full ? Math.ceil(Math.max(3,...exponents)) : 3;
  const dx = v => (v-low)/(high-low)*size;
  const xx = v => left+dx(v), yy = v => bottom-dx(v);
  const guide = (x1,y1,x2,y2,cls) => `<line class="${cls}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
  const tx = (x,y,text,cls="")=>`<text class="${cls}" x="${x}" y="${y}" text-anchor="middle">${text}</text>`;
  let svg = `<svg viewBox="0 0 580 562" role="img" aria-label="两台设备的耗时比对数散点图。下方表格包含全部数据。">
    <rect x="${left}" y="${top}" width="${size}" height="${size}" fill="#f7f9f9" stroke="#d9e4e3"/>
    <rect x="${left}" y="${yy(0)}" width="${dx(0)}" height="${dx(0)}" fill="#edf7f3"/>
    <rect x="${xx(0)}" y="${top}" width="${right-xx(0)}" height="${yy(0)-top}" fill="#fcf0ea"/>`;
  const step = Math.ceil((high-low)/7);
  for (let i=low;i<=high;i++) {
    if (i%step) continue;
    const label = i < -3 ? "2^"+i : ratio(2**i);
    svg+=guide(xx(i),top,xx(i),bottom,i?"base":"divider") + guide(left,yy(i),right,yy(i),i?"base":"divider");
    svg+=tx(xx(i),bottom+23,label) + tx(50,yy(i)+4,label);
  }
  svg+=guide(left,bottom,right,top,"guide")+tx(left+size/2,551,"A100  ·  新版 / 旧版","axis")+
    `<text class="axis" transform="translate(17,${top+size/2}) rotate(-90)" text-anchor="middle">RTX 6000 Ada  ·  新版 / 旧版</text>`;
  let out=0, ring="";
  for (const p of [...points].reverse()) {
    const a=scaled(p.x[r]), b=scaled(p.y[r]);
    if (Math.min(a,b)<low || Math.max(a,b)>high) {out++; continue}
    const c=color(p), x=xx(a), y=yy(b), minor=c==="rest" || c==="gain";
    svg+=`<circle class="pt" data-item="${key(p)}" cx="${x}" cy="${y}" r="${minor ? 2.9 : 4.6}" fill="var(--${c})"
      fill-opacity="${minor ? .51 : .88}"><title>${esc(what(p))} · ${ratio(p.x[r])} → ${ratio(p.y[r])}</title></circle>`;
    if (p === state.pick) ring=`<circle class="ring" cx="${x}" cy="${y}" r="8"/>`;
  }
  if (!points.length) svg+=tx(316,214,"当前选择没有可比数据","axis");
  el("plot").innerHTML = svg + ring + "</svg>";
  el("zoom").textContent = state.full ? "放大中心" : "全范围";
  el("zoom").setAttribute("aria-pressed", String(state.full));
  el("plotNote").textContent = `画出 ${fmt(points.length-out)} 条可比输入，重合点会叠加。两轴为对数刻度，越靠右上方回退越大。` +
    (out ? `另有 ${out} 条在图外，可切到全范围。` : "") + "点击散点或清单查看详情。";
}
function showDetails() {
  const p=state.pick;
  if (!p) {el("details").innerHTML="<p>未找到匹配的留出输入。可更换搜索词或重置筛选。</p>";return}
  const c=change(p);
  const stats = (v,h) => v[h] == null ? "—" : `${endpoint(v[h])} <small>[${endpoint(v[h*2+2])}, ${endpoint(v[h*2+3])}]</small>`;
  let html=`<div class="heading"><h2>${link(c,c.repo+" #"+c.pr)} · 输入 ${p.i}</h2><span class="note">${c.f} 组 · ${esc(p.phase)}</span></div>
    <p class="sub">${esc(c.op)} · ${esc(p.name)}</p>`;
  if (!p.common) html+='<p class="note">此 PR 在至少一台设备上无资格，以下记录不进入跨设备计数。</p>';
  html+='<div class="scroller">'+table(["设备","判定",">首轮",">验证 1 与区间",">验证 2 与区间"],[p.x,p.y].map((v,i) =>
    row([col(i ? (p.g==null?"Ada":"GPU "+p.g):"A100"), col(badge(p.state[i])), n(ratio(p.screen[i])), n(stats(v,0)), n(stats(v,1))])
  ),"compact")+'</div>';
  if (!p.common) html+=`<p class="note">输入状态 · ${esc(p.why.map(reasons).join(" / "))}</p>`;
  if (p.replays) {
    const open = el("repeatFilter").value==="partLoss" ? " open" : "";
    const trial = (w,g,i) => stats(w.slice(1),i) + (p.blocks ?
      '<span class="above">'+p.blocks[2*g+i].above+' / 31 块</span>' : "");
    html+='<details id="boardDetail"'+open+'><summary>四卡明细 · GPU 0 至 3　'+
      p.replays.map(w=>esc(labels[w[0]] || w[0])).join(" / ")+'</summary><div class="scroller">'+
      table(["物理卡","判定",">验证 1 与区间",">验证 2 与区间"],p.replays.map((w,g)=>row([
        col("GPU "+g+(p.g===g?' <span class="origin">首次</span>':"")),col(badge(w[0])),n(trial(w,g,0)),n(trial(w,g,1))],p.g===g)),"compact")+
      '</div>';
    if (p.blocks) {
      const samples=p.blocks.reduce((n,q)=>n+Number(q.samples),0);
      html+='<p class="note">区间下方列出耗时比超过 1.20 的块数。两轮都至少 21 块才确认回退。8 个验证会话共 '+fmt(samples)+
        ' 次监控采样，均未发现外部计算进程。</p><button class="small" id="edgeCSV">导出下界计时块与监控索引</button>';
    }
    html+='</details>';
  }
  if (p.fixed) html+=`<p class="note">固定 A100 输入 · ${badge(p.fixed[0])} 　${ratio(p.fixed[1])} / ${ratio(p.fixed[2])}</p>`;
  html+=`<pre>${esc(p.params)}</pre>`;
  el("details").innerHTML=html;
}
function renderRows() {
  const titles=["项目与 PR","算子",">输入","Ada 卡","A100",">耗时比","Ada",">耗时比","复测中回退"];
  const r=+el("round").value;
  const main = state.view.slice(0,state.limit).map(p => {
    const c=change(p);
    return row([col(btn("item",key(p),c.repo+" #"+c.pr)),col(esc(c.op)),n(p.i),
      col(p.g==null?"—":"GPU "+p.g),col(badge(p.state[0])),n(ratio(p.x[r])),
      col(badge(p.state[1])),n(ratio(p.y[r])),
      col(fourBoards(p) ? count(p.replays,t=>t[0]==="loss")+" / 4" : "—")],p===state.pick);
  });
  const label = state.cell==="excluded" ? "不可比" : state.cell.split("/").map(x=>labels[x]).join(" → ");
  el("listTitle").textContent = `输入清单 · ${fmt(state.view.length)} 条 ${label}`;
  el("rows").innerHTML=table(titles,main);
  el("more").innerHTML=state.limit < state.view.length ? '<button class="small" id="next">继续显示</button>' : "";
  el("csv").disabled = !state.view.length;
}
function download() {
  const columns=["url","op","index","phase","parameters","common","frozen","both_admitted",
    "a100_label","a100_ratio0","a100_ratio1","a100_ratio2","ada_label","gpu","ada_ratio0","ada_ratio1","ada_ratio2"];
  const data=state.view.map(p => [change(p).url,change(p).op,p.i,p.phase,p.params,p.common,p.frozen,p.both,
    p.state[0],p.screen[0],p.x[0],p.x[1],p.state[1],p.g,p.screen[1],p.y[0],p.y[1]]);
  if (!el("repeatLabel").hidden) {
    const fields = ["label","ratio1","ratio2","lo1","hi1","lo2","hi2"];
    for (let i=0;i<4;i++) columns.push(...fields.map(k=>"gpu"+i+"_"+k));
    state.view.forEach((p,i)=>data[i].push(...(p.replays?.flat()||Array(4*fields.length).fill(""))));
  }
  saveCSV("ada-inputs.csv", columns, data);
}
function saveCSV(name, columns, data) {
  const quote=v=>'"'+String(v ?? "").replaceAll('"','""')+'"';
  const text=[columns,...data].map(line=>line.map(quote).join(",")).join("\r\n");
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob(["\ufeff",text,"\r\n"],{type:"text/csv;charset=utf-8"}));
  a.download=name; a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}

const scalarPairs=D.matched.map(q=>{
  const ends=[q.a,q.b].map(i=>byKey.get(q.id+":"+i)), c=change(q);
  const flip=[0,1].map(j=>ends.map(p=>p.state[j]).sort().join("/") === "gain/loss");
  return {...q,ends,flip,sensitive:q.bounds.map(v=>v>1.2),
    search:lower([c.repo,"#"+c.pr,c.op,q.field,q.dim,q.x,q.y].join(" "))};
});
let pairResults=[], pairLimit=60;
function renderMatched(more=false) {
  const scope=el("pairScope").value, metric=el("pairMetric").value, pick=el("pairShow").value;
  const terms=lower(el("pairFind").value.trim()).split(/\s+/).filter(Boolean);
  const all=scalarPairs.filter(q=>q.ends[0][scope] && terms.every(t=>q.search.includes(t)));
  const direction=(q,j)=>metric==="sensitive" ? q.higher[j] : q.ends[0].state[j];
  const status=q=>{
    const [a,b]=q[metric];
    return a && b ? (direction(q,0)===direction(q,1) ? "same" : "opposite") : a ? "left" : b ? "right" : "none";
  };
  const totals={same:0,opposite:0,left:0,right:0,none:0};
  for(const q of all) totals[status(q)]++;
  const {same,opposite,left,right}=totals;
  const both=same+opposite;
  el("pairCounts").innerHTML=card("单参数输入对",fmt(all.length),"覆盖 "+new Set(all.map(q=>q.id)).size+" 个 PR")+
    card("A100 满足判据",fmt(both+left),"仅 A100 有 "+left+" 对")+
    card("Ada 满足判据",fmt(both+right),"仅 Ada 有 "+right+" 对")+
    card("同一对，两台设备都满足",fmt(both),"同向 "+same+" 对，反向 "+opposite+" 对");
  if(!more) pairLimit=60;
  const priority={right:0,left:1,opposite:2,same:3,none:4};
  pairResults=all.filter(q=>pick==="all" || (pick==="either" ? status(q)!=="none" : status(q)===pick))
    .sort((a,b)=>priority[status(a)]-priority[status(b)]);
  const rule={
    flip:"两轮中，回退端的区间下界都超过 1.20，加速端的区间上界都低于 1 / 1.10（A–F 含等号）。",
    stable:"对两个端点均改用更宽的同时区间，要求仍能确认加速和回退。每轮使用第 4 和第 28 个顺序统计量。",
    sensitive:"每轮都取同一端的同时区间下界除以另一端的上界。两轮都超过 1.20 才算满足。方向指新版 / 旧版耗时比更高的一端。"
  };
  el("pairExplanation").textContent=rule[metric]+" 下表共 "+fmt(pairResults.length)+" 对，差距下界按 A100 / Ada 排列。";
  const lines=pairResults.slice(0,pairLimit).map(q=>{
    const [a,b]=q.ends,c=change(q);
    return row([col(btn("pr",q.id,c.repo+" #"+c.pr)),col(esc(q.field)),
      col(btn("alarm",key(a),a.i+" · "+q.x)),col(btn("alarm",key(b),b.i+" · "+q.y)),
      ...[0,1].map(j=>col((q[metric][j]?"● ":"")+badge(a.state[j])+" → "+badge(b.state[j]))),
      n(q.bounds.map(v=>fmt(v)).join(" / "))]);
  });
  el("pairRows").innerHTML=table(["项目与 PR","参数","输入 A · 值","输入 B · 值","A100","Ada",">差距下界"],lines);
  el("pairMore").innerHTML=pairResults.length>pairLimit ? '<button class="small" id="pairNext">继续显示</button>' : "";
  el("pairCSV").disabled=!pairResults.length;
}
for (const id of ["pairScope","pairMetric","pairShow"]) el(id).onchange=()=>renderMatched();
el("pairFind").oninput=()=>renderMatched();
el("pairReset").onclick=()=>{
  for(const id of ["pairScope","pairMetric","pairShow"]) el(id).selectedIndex=0;
  el("pairFind").value="";renderMatched();
};
el("pairCSV").onclick=()=>saveCSV("ada-held-pairs.csv",
  ["url","pr","coordinate","dimension","a","b","x","y",
   ...["a100","ada"].flatMap(p=>["label_a","label_b","reversal","stable_reversal","lower","certified_higher"].map(k=>p+"_"+k))],
  pairResults.map(q=>[change(q).url,change(q).pr,q.field,q.dim,q.a,q.b,q.x,q.y,
    ...[0,1].flatMap(j=>[...q.ends.map(p=>p.state[j]),+q.flip[j],q.stable[j],q.bounds[j],q.higher[j]])]));


const edits = D.edits.map(q=>{
  const url=D.origins[q.pr], repo=url.split("/")[4], dest=q.pr+":"+q.target;
  const src=D.settings[q.pr+":"+q.origin], dst=D.settings[dest];
  const parameters=v=>Object.entries(JSON.parse(v.params)).map(([k,val])=>k+"="+JSON.stringify(val));
  const search=lower([repo,"#"+q.pr,q.axis,q.axis+"="+q.before,q.axis+"="+q.after,
    ...parameters(src),...parameters(dst)].join(" "));
  return {...q,repo,url,src,dst,search,dest,loss:dst.timing.map(([status])=>status==="loss")};
});
let editRows=[],editLimit,editPick;
const editTitle=q=>q.axis+" "+fmt(q.before)+" → "+fmt(q.after);
const uniqueEdits=items=>new Set(items.map(q=>q.dest)).size;
const editStatuses={inside:"区间在阈内",open:"未定",unstable:"基线不稳"};
const editBadge=s=>badge(editStatuses[s]||s);
function inspectEdit(){
  if(editPick===null){el("editInspect").innerHTML="";return;}
  const q=editRows[editPick];
  const rows=[q.src,q.dst].map((p,i)=>row([
    col((i?"改后 · ":"公开 · ")+(i?q.target:q.origin)),
    ...p.timing.flatMap(([state,x,lo,hi])=>[col(editBadge(state)),n(ratio(x)),n("["+ratio(lo)+", "+ratio(hi)+"]")])
  ]));
  el("editInspect").innerHTML='<h3>'+link(q,q.repo+" #"+q.pr)+" · "+esc(editTitle(q))+'</h3>'+
    '<p class="note">'+(q.phase==="graph"?"计算图重放":"直接调用")+" · 公开加速比 "+ratio(q.printed)+" 倍 · Ada 整组复测"+
    (q.passed?"通过":"未通过")+'。耗时比取三轮中位数，普通区间覆盖后两轮与两份旧版对照的比较。</p>'+
    '<div class="scroller">'+table(["输入","A100",">新 / 旧",">普通区间","Ada",">新 / 旧",">普通区间"],rows)+'</div>'+
    '<p class="note">公开参数 <code>'+esc(q.src.params)+'</code><br>改后参数 <code>'+esc(q.dst.params)+'</code></p>';
}
function renderEdits(more=false){
  const scope=el("editScope").value, kind=el("editKind").value;
  const metric=el("editMetric").value, device=el("editDevice").value;
  const terms=lower(el("editFind").value.trim()).split(/\s+/).filter(Boolean);
  const all=edits.filter(q=>(scope==="all" || q.passed===(scope==="pass"?1:0)) &&
    (kind==="all" || (kind==="unit" ? q.unit : q.kind===kind)) && terms.every(t=>q.search.includes(t)));
  const losses=[0,1].map(j=>uniqueEdits(all.filter(q=>q.loss[j])));
  const both=uniqueEdits(all.filter(q=>q.loss.every(Boolean)));
  el("editCounts").innerHTML=card("修改后的不同输入",fmt(uniqueEdits(all)),new Set(all.map(q=>q.pr)).size+" 个 PR · "+fmt(all.length)+" 条路径")+
    card("A100 回退",fmt(losses[0]),"仅 A100 有 "+(losses[0]-both)+" 个")+
    card("Ada 回退",fmt(losses[1]),"仅 Ada 有 "+(losses[1]-both)+" 个")+
    card("两台设备都回退",fmt(both),"去重后的输入数");
  if(!more) {editLimit=60;editPick=null;}
  el("editDevice").disabled=metric==="all";
  editRows=all.filter(q=>{
    if(metric==="all") return true;
    const [a,b]=q[metric];
    return device==="both"? a&&b : device==="left"? a&&!b : device==="right"? b&&!a : a||b;
  });
  el("editCaption").textContent="下表含 "+fmt(editRows.length)+" 条路径，对应 "+fmt(uniqueEdits(editRows))+" 个不同终点。箭头由公开输入指向修改后输入。";
  const lines=editRows.slice(0,editLimit).map((q,i)=>row([
    col(link(q,q.repo+" #"+q.pr)),col(btn("edit",i,editTitle(q))),col(q.origin+" → "+q.target),
    ...[0,1].map(j=>col((metric!=="all" && q[metric][j]?"● ":"")+
      [q.src,q.dst].map(p=>editBadge(p.timing[j][0])+" "+ratio(p.timing[j][1])).join(" → ")))
  ],editPick===i));
  el("editRows").innerHTML=table(["项目与 PR","参数与取值","输入编号","A100 · 新 / 旧","Ada · 新 / 旧"],lines);
  el("editMore").innerHTML=editRows.length>editLimit ? '<button class="small" id="editNext">继续显示</button>' : "";
  el("editCSV").disabled=!editRows.length;
  inspectEdit();
}
const editSelects=["editScope","editKind","editDevice","editMetric"];
for (const id of editSelects) el(id).onchange=()=>renderEdits();
el("editFind").oninput=()=>renderEdits();
el("editReset").onclick=()=>{
  for (const id of editSelects) el(id).selectedIndex=0;
  el("editFind").value="";renderEdits();
};
el("editCSV").onclick=()=>saveCSV("ada-public-edits.csv",
  ["url","pr","origin","target","phase","axis","before","after","actions","published","ada_replay","public_parameters","edited_parameters",
   ...["a100","ada"].flatMap(p=>["base_status","base_ratio","base_lo","base_hi","edit_status","edit_ratio","edit_lo","edit_hi","reversal","joint_reversal"].map(k=>p+"_"+k))],
  editRows.map(q=>[q.url,q.pr,q.origin,q.target,q.phase,q.axis,q.before,q.after,q.actions,q.printed,q.passed,q.src.params,q.dst.params,
    ...[0,1].flatMap(j=>[...q.src.timing[j],...q.dst.timing[j],q.reversal[j],q.joint_reversal[j]])]));


const alertCaps=[1,1.05,1.1,1.15,1.2,1.25,1.5,2];
const alertPlan=()=>el("alertPlan").value.split("_");
let alertCSV=[];
function alertsAt(plan, cap) {
  const [cohort,probe,truth]=plan;
  const s=+(probe==="ada"), v=+(truth==="ada");
  const source=records.filter(p=>cohort==="frozen" ? p.frozen :
    ["confirmed","no_confirmation"].includes(change(p).gate[v]));
  const prs=new Map();
  const inputs=source.map(p=>{
    const y=v ? p.y : p.x;
    const status=p.state[v]==="loss" ? "loss" : Math.max(y[3],y[5])<=1.2 ? "excluded" : "unresolved";
    const warn=p.screen[s]>cap, loss=status==="loss";
    const group=prs.get(p.id)||{warn:false,loss:false,open:false};
    group.warn ||= warn;
    group.loss ||= loss;
    group.open ||= status==="unresolved";
    prs.set(p.id,group);
    return {p,warn,loss,status,group};
  });
  const counts=rows=>({n:rows.length,confirmed:count(rows,q=>q.loss),alerts:count(rows,q=>q.warn),
    missed:count(rows,q=>q.loss&&!q.warn),blocked_other:count(rows,q=>q.warn&&!q.loss),
    unresolved:count(rows,q=>!q.loss&&(q.status==="unresolved"||q.open)),
    blocked_unresolved:count(rows,q=>q.warn&&!q.loss&&(q.status==="unresolved"||q.open))});
  return {pairs:inputs, pr:counts([...prs.values()]), input:counts(inputs)};
}
function renderAlerts() {
  const plan=alertPlan(), cap=alertCaps[el("alertCap").selectedIndex];
  const [cohort,probe,truth]=plan;
  const options=alertCaps.map(c=>alertsAt(plan,c));
  const {pairs,pr,input}=options[el("alertCap").selectedIndex];
  const guide = c => Math.round((c-1)*100)+"%";
  el("alertStats").innerHTML=card("漏报的回退 PR", fraction(pr.missed,pr.confirmed),
    "共测 "+fmt(pr.n)+" 个 PR",pr.missed?"loss":"gain")+
    card("漏报的回退输入",fraction(input.missed,input.confirmed),"共测 "+fmt(input.n)+" 条输入",input.missed?"loss":"gain")+
    card("报警后未确认的 PR",fmt(pr.blocked_other),"其中 "+fmt(pr.blocked_unresolved)+" 个仍未定")+
    card("报警后未确认的输入",fmt(input.blocked_other),"其中 "+fmt(input.blocked_unresolved)+" 条仍未定");
  el("alertCurve").innerHTML=table(["增时超过",">报警 PR",">漏报 PR",">另拦 PR",">报警输入",">漏报输入",">另拦输入"],
    options.map(({pr:a,input:b},i)=>row([col(btn("cap",i,guide(alertCaps[i]))),
      ...[a.alerts,a.missed,a.blocked_other,b.alerts,b.missed,b.blocked_other].map(n)],alertCaps[i]===cap)));
  const mean=D.alarms.find(t=>t.screen===probe&&t.validation===truth&&t.cohort===cohort&&t.rule==="mean");
  el("alertNote").textContent="另拦表示报警后没有确认回退，其中包括未定项。"+(mean ?
    `同一范围内，若只要求留出组平均加速至少 1.10 倍，会漏报 ${mean.missed} 个 PR，另拦 ${mean.blocked_other} 个 PR。`:"");
  const filter=el("alertKind").value;
  const display=pairs.filter(q=>({miss:q.loss&&!q.warn, other:q.warn&&!q.loss, hit:q.loss&&q.warn, any:q.warn||q.loss})[filter]);
  const code=p=>p.loss ? "确认回退" : p.status==="unresolved" ? "未定" : "排除";
  const s=+(probe==="ada"), v=+(truth==="ada");
  el("alertTitle").textContent="逐条核对 · "+fmt(display.length)+" 条";
  el("alertRows").innerHTML=table(["项目与输入",">首轮耗时比","输入报警","PR 报警",">验证 1",">验证 2","回退判定"],
    display.map(q=>{
      const y=v ? q.p.y : q.p.x;
      return row([col(btn("alarm",key(q.p),what(q.p))),n(ratio(q.p.screen[s])),col(q.warn?"是":"否"),
        col(q.group.warn?"是":"否"),n(ratio(y[0])),n(ratio(y[1])),col(tag(code(q),q.status))]);
    }));
  alertCSV=display.map(q=>[cohort,probe,truth,cap,change(q.p).url,q.p.i,q.p.params,q.p.screen[s],
    +q.warn,+q.group.warn,...(v?q.p.y:q.p.x).slice(0,6),q.status]);
  el("alertCSV").disabled=!display.length;
}
for (const name of ["alertPlan","alertCap","alertKind"]) el(name).onchange=renderAlerts;
el("alertReset").onclick=()=>{
  el("alertPlan").selectedIndex=0;el("alertCap").selectedIndex=4;el("alertKind").selectedIndex=0;renderAlerts();
};
el("alertCSV").onclick=()=>saveCSV("ada-alerts.csv",["cohort","screen","validation","cap","url","index",
  "parameters","ratio0","alarm","pr_alarm","ratio1","ratio2","lo1","hi1","lo2","hi2","status"],alertCSV);


function renderChanges() {
  const projects = D.changes;
  const rowHeads=["设备",">有资格",">通过筛选",">确认回退的 PR",">回退输入",">留出输入"];
  const summaries=D.summary.filter(q=>q.population.endsWith("_own")).map((q,i)=>row([col(i?"Ada · 首次分配":"A100"),
    n(count(projects,c=>c.gate[i]!=="ineligible")), n(q.prs), n(q.confirmed_prs), n(q.confirmed_inputs), n(fmt(q.inputs))]));
  for (const q of D.replicas.filter(x=>x.population.endsWith("_own"))) {
    const g=+q.population[3];
    summaries.push(row([col("全部使用 GPU "+g),n(count(projects,c=>c.replays[g]!=="ineligible")),
      n(q.prs),n(q.confirmed_prs),n(q.confirmed_inputs),n(fmt(q.inputs))]));
  }
  el("gates").innerHTML=`<article><h2>各自应用相同筛选规则</h2><p class="sub">每张卡独立检查全部 ${projects.length} 个 PR。主对照保留首次分配的卡，不根据复测挑选结果。</p>
    <div class="scroller">${table(rowHeads,summaries)}</div></article>`;
  const filter=el("prFilter").value;
  const rows=[];
  projects.forEach((c,i)=>{
    if ((filter==="diff" && c.gate[0]===c.gate[1]) || (filter==="loss" && !c.gate.includes("confirmed")) ||
        (filter==="disagree" && new Set(c.replays).size<=1)) return;
    rows.push(row([col(btn("pr",i,c.repo+" #"+c.pr)),col(esc(c.op)),n(ratio(c.speed[0])),col(badge(c.gate[0])),
      n(ratio(c.speed[1])),col(badge(c.gate[1])),col(c.replays.map(x=>badge(x)).join(" "))]));
  });
  el("prs").innerHTML=table(["查看所有留出输入","算子",">A100 加速比","A100",">Ada 加速比","Ada","GPU 0 / 1 / 2 / 3"],rows);
}
let caseName=D.cases[0].id;
const roleName={additional:"主组",negative:"负对照",retest:"复测"};
function renderTransfer() {
  const main=D.cases.filter(q=>q.role==="additional");
  el("predictions").innerHTML = D.tests.map((k,i)=>{
    const supports=g=>count(main,q=>q.labels[i][g]==="support");
    return card(tests[k],fraction(supports(2),main.length),`A100 支持 ${supports(0)} / ${main.length} 项`);
  }).join("");
  const rows=[...D.cases].sort((a,b)=>(a.role!=="additional")-(b.role!=="additional")).map(o=>{
    const tests=o.labels.map(obs=>col(obs.every(x=>x==="") ? tag("不适用") : judgement(obs[0])+' → '+judgement(obs[2])));
    return row([col(btn("case",o.id,o.id+" #"+o.pr)),col(roleName[o.role]),...tests],caseName===o.id);
  });
  el("rq").innerHTML=table(["实现","范围",...D.tests.map(k=>tests[k])],rows);
  renderCase();
}
function renderCase() {
  const c=D.cases.find(t=>t.id===caseName);
  el("caseTitle").innerHTML=link(c,c.repo+" #"+c.pr)+" · "+esc(c.op);
  const q=D.intervals.filter(v=>v.id===caseName && v.scope===el("mode").value);
  const labels=c.labels.map((w,i)=>row([col(tests[D.tests[i]]),...w.map(k=>col(judgement(k)))]));
  const selected=q.map(v=>row([col(esc(v.panel)+" · "+v.i),n(fmt(v.m)),n(fmt(v.length)),
    ...v.timings.map(([l,x,lo,hi])=>n(`<span title="[${ratio(lo)}, ${ratio(hi)}]">${badge(l)}　${ratio(x)}</span>`))]));
  el("caseDetail").innerHTML=`<p class="sub">上表中的四项检验按原始预案计算。下方可切换单条历史输入的计时场景，查看新版 / 旧版耗时比，悬停可读区间。</p>
    <div class="scroller">${table(["检验",...gpu],labels)}</div>
    <div class="scroller">${table(["面板与输入",">m",">长度",...gpu.map(k=>">"+k)],selected)}</div>`;
}
const names={kernels:"算子 A–F",review:"算子 I–M",models:"原模型",later_models:"补充模型",sequences:"替换序列",
  framework:"框架",neighbors:"单参数改动",light:"LightLLM",greedy:"贪心解码",coat:"CoaT",bags:"FBGEMM Bags",segments:"FBGEMM Segments"};
let panelName="kernels";
const endpoints = ["a100_", "rtx6000_ada_"];
const modelNames = {faster:"加速", slower:"变慢", inside:"±1% 内", unresolved:"未定", other:"未达门槛",
  eligible:"可比较", invalid:"无效", bypass:"绕过", unstable:"不稳定", unavailable:"资源不足"};
const modelBadge = label => tag(modelNames[label] || label, ({faster:"gain", slower:"loss", invalid:"error",
  unstable:"error", unavailable:"error", inside:"neutral"})[label] || "");
const modelStages = [["local","局部算子"],["one","只换一处"],["full","全部替换"]];
const isOpposite = r => r.paired_endpoint==="1" && endpoints.every(s=>["faster","slower"].includes(r[s+"endpoint"]))
  && r.a100_endpoint!==r.rtx6000_ada_endpoint;
const modelRequest = r => ["op","size","batch","length","chunk","path","tokens","p","pattern","geometry","dtype","index"]
  .filter(k=>r[k]).map(k=>k+"="+r[k]).join("  ·  ");
const requestRank = r => isOpposite(r) ? 0 : r.paired_endpoint==="0" ? 4 :
  r.a100_endpoint!==r.rtx6000_ada_endpoint ? 1 : r.a100_endpoint==="slower" ? 2 : 3;
let modelList=[], modelPick="";
function modelDetail(r) {
  if (!r) {
    el("modelDetail").innerHTML="<p>当前没有匹配的请求。可更改上方条件或重置。</p>";
    return;
  }
  const item = (side,stage) => {
    if (r[side+"status"]!=="eligible") return col(modelBadge(r[side+"status"]));
    const k=side+stage;
    return col(`<span class="pairnum">${ratio(r[k+"_ratio"])}</span> ${modelBadge(r[k])}
      <div class="pairci">[${ratio(r[k+"_lo"])}, ${ratio(r[k+"_hi"])}]</div>`);
  };
  const values=modelStages.map(([k,v])=>row([col(v), ...endpoints.map(s=>item(s,k))]));
  const req=modelRequest(r);
  const memory=r.shared_limit ? '<p class="note">Ada 每块共享内存上限 '+fmt(r.shared_limit/1024)+
    ' KiB。依照每轮顺序，首个无法启动的版本分别为 '+
    [0,1,2].map(i=>esc(r["ada_arm"+i])+"（"+fmt(r["shared_required"+i]/1024)+" KiB）").join("、")+"。</p>" : "";
  const test=r.panel==="models" ? "首批模型" : r.timer==="host" ? "后续模型 · 主机计时" : "后续模型 · CUDA 事件";
  el("modelDetail").innerHTML=`<div class="heading"><h2>${esc(r.model)}　·　${link(r,"#"+r.pr)}</h2>
    <span class="note">${test}　/　${esc(r.study)}</span></div>
    <p class="sub">${esc(req)}　·　计划在 ${fmt(r.sites)} 处调用中替换 ${fmt(r.active)} 处</p>${memory}
    <div class="scroller">${table(["计时范围","A100","RTX 6000 Ada"],values)}</div>
    <div class="note">新版 / 旧版耗时比及区间。局部算子以加速 1.10 倍和增时 20% 为门槛，整模看 ±1%。单处与全部替换均和各自设备上的全旧模型比较。${r.paired_stages==="1"?"":"三种计时未全部通过检查，清单中仍保留原表的整模判定。"}</div>`;
}
function renderModels(reset=false) {
  const panel=D.models.filter(r=>r.panel===el("modelPanel").value);
  const scope=el("modelFilter").value;
  const q=lower(el("modelFind").value.trim());
  const paired=panel.filter(r=>r.paired_endpoint==="1");
  const slower=s=>count(paired,r=>r[s+"endpoint"]==="slower");
  const moved=count(paired,r=>r.a100_endpoint!==r.rtx6000_ada_endpoint);
  el("modelCounts").innerHTML=card("整模共同可比",fraction(paired.length,panel.length),"所选批次 · 筛选前")
    +card("A100 变慢",slower(endpoints[0]),"共同可比配置")
    +card("Ada 变慢",slower(endpoints[1]),"共同可比配置")
    +card("判定有变化",moved,`其中 ${count(paired,isOpposite)} 项加速与变慢互换`);
  modelList=panel.filter(r=>{
    if (q && !lower([r.study,"#"+r.pr,r.model,r.case,modelRequest(r)].join(" ")).includes(q)) return false;
    if (scope==="all") return true;
    if (scope==="unavailable") return r.rtx6000_ada_status==="unavailable";
    if (r.paired_endpoint!=="1") return false;
    if (scope==="opposite") return isOpposite(r);
    if (scope==="changed") return r.a100_endpoint!==r.rtx6000_ada_endpoint;
    if (scope==="slower") return endpoints.some(s=>r[s+"endpoint"]==="slower");
    return true;
  }).sort((a,b)=>requestRank(a)-requestRank(b));
  const selected=modelList.find(r=>r.fingerprint===modelPick) || modelList[0];
  modelPick=selected?.fingerprint;
  modelDetail(selected);
  el("modelTitle").textContent=`模型与请求 · ${modelList.length} 项`;
  el("modelRows").innerHTML=table(["模型","PR","研究","请求","A100","Ada",">计划替换 / 总数"],
    modelList.map(r=>row([col(btn("model",r.fingerprint,r.model)),col("#"+esc(r.pr)),col(esc(r.study)),
      col(`<span class="request">${esc(modelRequest(r))}</span>`),
      ...endpoints.map(s=>col(modelBadge(r[s+"endpoint"]))),n(esc(r.active)+" / "+esc(r.sites))],r===selected)));
  el("modelCSV").disabled=!modelList.length;
  if (reset) el("modelRows").scrollTop=0;
}
el("modelCSV").onclick=()=>{
  const cols=Object.keys(modelList[0]);
  saveCSV("ada-models.csv",cols,modelList.map(r=>cols.map(k=>r[k])));
};
el("modelFind").oninput=()=>renderModels(true);
el("modelFilter").onchange=()=>renderModels(true);
el("modelPanel").onchange=()=>renderModels(true);
el("modelReset").onclick=()=>{
  el("modelFind").value="";el("modelFilter").value="endpoint";
  modelPick="";renderModels(true);
};


const host = D.isolation;
const milli = ns => Number(ns.slice(0, -6));
const utc = (ms, withDate=false) => new Date(ms).toISOString().slice(withDate ? 5 : 11,19).replace("T"," ");
const period = t => utc(milli(t.start_ns))+" – "+utc(milli(t.end_ns));
const hostFilters = ["hostWindow","hostGPU","hostReason"];
let hostView = [], hostPick = 0;
for (const w of host.windows) el("hostWindow").add(new Option(period(w), w.window));
el("hostWindows").innerHTML=table(["UTC 日期","排除区间","检测到占用的卡",">启动前阻止",">运行中中止"],
  host.windows.map(t=>row([col(new Date(milli(t.start_ns)).toISOString().slice(0,10)),col(period(t)),
    col("GPU "+t.devices.split(" ").join("、")),n(fmt(t.busy_before_launch)),n(fmt(t.foreign_compute))])));
const observer=host.watch[0];
el("hostWatch").textContent=(observer ?
  `额外全机观察覆盖 UTC ${utc(milli(observer.start_ns),true)} 至 ${utc(milli(observer.end_ns),true)}，累计扫描 ${fmt(observer.scans)} 次，发现外部活动 ${fmt(observer.outside_events)} 次。` +
  `开始观察时已有 ${fmt(observer.sessions_before)} 个任务结束、${fmt(observer.sessions_partial)} 个任务运行中。此后完整覆盖 ${fmt(observer.sessions_full)} 个任务。` :
  "")+"独立的逐任务监控约每 200 毫秒采样一次，无法排除采样间隙内的短时活动。";
function hostEvidence(){
  const t=hostView[hostPick];
  if(!t){el("hostDetail").textContent="";return}
  const mem=t.replacement_busy_mem_mhz;
  el("hostDetail").innerHTML=`<b>GPU ${t.gpu}　${esc(t.path)}</b>
    <div class="sub">排除 ${period(t)}　→　正式复测 ${period({start_ns:t.replacement_start_ns,end_ns:t.replacement_end_ns})} UTC</div>
    <div class="sub">复测共 ${fmt(t.replacement_samples)} 个采样点，SM / 图形 ${t.replacement_sm_mhz} / ${t.replacement_gr_mhz} MHz。
    ${mem ? `达到高负载条件的 ${fmt(t.replacement_busy_samples)} 个点上显存频率为 ${fmt(mem)} MHz。` : "未出现满足显存频率核查条件的采样点。"}
    检测到其他计算进程 ${fmt(t.replacement_foreign_compute)} 次。</div>
    <pre>排除　history/${t.reason==="foreign_compute"?"interrupted":"host-overlap"}/${esc(t.excluded.split("/").pop().split(".")[0])}/trace.csv.gz
复测　monitors.zip / ${esc(t.replacement)}</pre>`;
}
function renderHost(){
  const [incident, gpuID, reason]=hostFilters.map(k=>el(k).value);
  hostView=host.links.filter(x=>(!incident||x.windows.split(" ").includes(incident)) &&
    (!gpuID||x.gpu===gpuID) && (!reason||x.reason===reason));
  hostPick=0;
  const groups=kind=>new Set(hostView.filter(x=>x.reason===kind).map(x=>x.excluded)).size;
  const fresh=new Map(hostView.map(x=>[x.replacement,x]));
  const samples=[...fresh.values()].reduce((n,x)=>n+Number(x.replacement_samples),0);
  el("hostCounts").innerHTML=card("本卡中止",fmt(groups("foreign_compute")),"整轮作废","loss")+
    card("同机重叠",fmt(groups("host_overlap")),"完整任务也排除","new")+
    card("正式复测",fmt(fresh.size),"按监控会话去重","gain")+
    card("复测采样点",fmt(samples),"同一物理卡和命令");
  const bounds=[...host.windows,...hostView];
  const lo=Math.min(...bounds.map(x=>milli(x.start_ns)));
  const hi=Math.max(...bounds.map(x=>milli(x.replacement_end_ns||x.end_ns)));
  const x=ns=>100*(milli(ns)-lo)/(hi-lo);
  const bar=(a,b,cls)=>`<i class="${cls}" style="left:${x(a)}%;width:${x(b)-x(a)}%"></i>`;
  const blocks=host.windows.map(w=>bar(w.start_ns,w.end_ns,"reverse")).join("");
  const lines=hostView.map((q,i)=>{
    const cut=q.reason==="foreign_compute";
    const track=blocks+bar(q.start_ns,q.end_ns,cut?"loss":"new")+bar(q.replacement_start_ns,q.replacement_end_ns,"gain");
    return row([col("GPU "+q.gpu),col(btn("replay",i,q.path.replace(/^merge\//,"").replace(/\.jsonl\.gz$/,""))),
      col(tag(cut?"本卡中止":"同机重叠",cut?"loss":"error")),col(`<div class="track">${track}</div>`)],i===hostPick);
  });
  el("hostRows").innerHTML=table(["显卡","任务","原因","UTC"],lines,"compact");
  if(bounds.length) {
    const ticks=[8,29,50,71,92].map(t=>`<span style="left:${t}%">${utc(lo+t*(hi-lo)/100)}</span>`).join("");
    el("hostRows").querySelector("th:last-child").innerHTML=`<div class="track">${ticks}</div>`;
  }
  el("hostCSV").disabled=!lines.length;
  hostEvidence();
}
for (const k of hostFilters) el(k).onchange=renderHost;
el("hostReset").onclick=()=>{for(const k of hostFilters) el(k).value="";renderHost()};
el("hostCSV").onclick=()=>{
  const columns=Object.keys(hostView[0]);
  saveCSV("ada-host-replays.csv",columns,hostView.map(q=>columns.map(k=>q[k])));
};


function coverage() {
  const rows = D.hardware.map(q=>row([
    col(`<code title="${esc(q.uuid)}">GPU ${q.gpu} · ${esc(q.uuid.slice(-8))}</code>`),n(fmt(q.files)),
    n(fraction(q.busy_samples,q.samples)),n(fraction(q.hw_busy,q.registered_hw)),
    n(fmt(q.monitor_hours,2)),n(q.sm_target),n(fmt(q.temp_max)),n(fmt(q.watts_max,1)),n(fmt(q.max_interval_s,2))]));
  el("hardware").innerHTML=table(["GPU 与 UUID 末段",">日志",">监控读数",">进程内读数",">监控时长 h",">SM MHz",">最高 °C",">峰值 W",">最长间隔 s"],rows);
  el("clockBlock").hidden=!D.clocks.length;
  const reason={memory_clock:"监控发现显存频率异常",memory_clock_in_process:"进程内发现显存频率异常",
                power_cap:"测量中触发功率限制",power_cap_before_launch:"启动前触发功率限制"};
  el("clockRows").innerHTML=table(["物理卡","任务","轮次","排除原因",">当时显存 MHz",">复测监控高负载 / 全部"],
    D.clocks.map(q=>row([col("GPU "+q.gpu),col(esc(q.panel)),col(esc(q.stage)),col(reason[q.reason]),
      n(fmt(q.mem)),n(fraction(q.busy,q.samples))])));
  const scope=el("panelScope").value;
  const active=D.panels.filter(q=>q.scope===scope);
  if (!active.some(q=>q.table===panelName)) panelName=active[0]?.table;
  const stats = active.map(q=>row([col(btn("panel",q.table,names[q.table])),col(q.template==="frozen"?"原始表":"另行重建"),
    n(fmt(q.rows)),n(fmt(q.a100_valid)),n(fmt(q.ada_valid)),n(fmt(q.both_valid)),col(esc(q.field))],q.table===panelName));
  el("panels").innerHTML=table(["表名","模板",">全部行",">A100 有效",">Ada 有效",">共同有效","判定列"],stats);
  const shifts=D.transitions.filter(q=>q.scope===scope && q.table===panelName).sort((a,b)=>b.count-a.count);
  el("panelDetail").innerHTML=shifts.length ? `<h3>${names[panelName]} · 判定转移</h3><div class="pillrow">${
    shifts.map(q=>`<span>${esc(q.a100)} → ${esc(q.rtx6000_ada)}　<b>${fmt(q.count)}</b></span>`).join("")}</div>`:"";
}
el("clockCSV").onclick=()=>{
  const columns=Object.keys(D.clocks[0]);
  saveCSV("ada-clock-replays.csv",columns,D.clocks.map(q=>columns.map(k=>q[k])));
};
el("find").oninput=()=>{state.prId=null;refresh(true)};
el("scope").onchange=()=>refresh(true);
el("repeatFilter").onchange=()=>refresh(true);
el("round").onchange=()=>refresh();
el("prFilter").onchange=renderChanges;
el("panelScope").onchange=coverage;
el("mode").onchange=renderCase;
el("csv").onclick=download;
el("zoom").onclick=()=>{state.full=!state.full;draw()};
el("clear").onclick=()=>{state.cell="";state.limit=50;refresh()};
el("reset").onclick=()=>{
  el("scope").value="frozen"; el("find").value="";el("round").value="0";
  el("repeatFilter").value="";state.full=false;state.prId=null;refresh(true);
};
document.addEventListener("click", e=>{
  const target=e.target.closest("button, [data-item]");
  if (!target) return;
  const d=target.dataset;
  if (d.tab) showTab(d.tab);
  if (target.id==="edgeCSV") {
    const blocks=state.pick.blocks, fields=Object.keys(blocks[0]);
    saveCSV("ada-boundary-"+blocks[0].pr+"-"+blocks[0].index+".csv",fields,blocks.map(q=>fields.map(f=>q[f])));
  }
  if (d.cap) {el("alertCap").selectedIndex=+d.cap;renderAlerts()}
  if (d.alarm) {
    const p=byKey.get(d.alarm), c=change(p);
    state.prId=p.id;el("find").value=c.repo+" #"+c.pr;
    el("scope").value="all";el("repeatFilter").value="";state.cell="";state.pick=p;state.limit=50;
    showTab("main");refresh();el("details").scrollIntoView({block:"center"});
  }
  if (d.cell) {
    state.cell=d.cell===state.cell ? "" : d.cell;
    state.limit=50; state.pick=null; refresh();
  }
  if (d.item) {
    state.pick=byKey.get(d.item);draw();showDetails();renderRows();
    if (target.tagName.toLowerCase()==="button" || innerWidth<=1020)
      el("details").scrollIntoView({block:"center"});
  }
  if (d.pr) {
    const c=D.changes[+d.pr];
    state.prId=+d.pr;el("find").value=c.repo+" #"+c.pr;
    el("scope").value="all";el("repeatFilter").value="";
    showTab("main");refresh(true);window.scrollTo(0,0);
  }
  if (d.case) {
    caseName=d.case;renderTransfer();el("caseTitle").scrollIntoView({block:"nearest"});
  }
  if (d.model) {
    modelPick=d.model;renderModels();
    el("modelDetail").scrollIntoView({block:"nearest"});
  }
  if (d.replay!==undefined) {
    hostPick=+d.replay;
    el("hostRows").querySelectorAll("tbody tr").forEach((r,i)=>r.classList.toggle("selected",i===hostPick));
    hostEvidence();el("hostDetail").scrollIntoView({block:"nearest"});
  }
  if (d.panel) {panelName=d.panel;coverage()}
  if (d.edit!==undefined) {
    editPick=+d.edit;
    el("editRows").querySelectorAll("tbody tr").forEach((r,i)=>r.classList.toggle("selected",i===editPick));
    inspectEdit();
    el("editInspect").scrollIntoView({block:"nearest"});
  }
  if (target.id==="editNext") {editLimit+=100;renderEdits(true)}
  if (target.id==="pairNext") {pairLimit+=100;renderMatched(true)}
  if (target.id==="next") {state.limit+=100;renderRows()}
});
showTab("main");
refresh(true);

