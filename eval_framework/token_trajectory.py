"""Self-contained token/context trajectory report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from eval_framework.runtime.observability import atomic_write_text


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def render_token_trajectory_html(
    *,
    output_path: Path,
    backend: str,
    simulated_days: int,
    token_records: Iterable[dict[str, Any]],
    context_records: Iterable[dict[str, Any]],
    daily_summary: Iterable[dict[str, Any]],
    complete: bool,
    warnings: Iterable[str] = (),
) -> Path:
    """Render an offline HTML report; no transcript text is embedded."""
    token_rows = list(token_records)
    context_rows = _derive_display_compaction_bounds(
        list(context_records), token_rows
    )
    payload = {
        "backend": backend,
        "simulatedDays": simulated_days,
        "complete": bool(complete),
        "warnings": list(warnings),
        "tokens": token_rows,
        "compactions": context_rows,
        "daily": list(daily_summary),
    }
    encoded = json.dumps(payload, separators=(",", ":"), default=str).replace(
        "</", "<\\/"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output_path, _HTML.replace("__DATA__", encoded))
    return output_path


def _derive_display_compaction_bounds(
    context_rows: list[dict[str, Any]],
    token_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fill display-only bounds from adjacent real samples, never by interpolation."""
    ordered_tokens = sorted(
        token_rows,
        key=lambda row: (
            int(row.get("sequence_no") or 0),
            int(row.get("native_order") or 0),
        ),
    )
    rendered: list[dict[str, Any]] = []
    for original in context_rows:
        row = dict(original)
        key = (
            int(row.get("sequence_no") or 0),
            int(row.get("native_order") or 0),
        )
        previous = [
            item
            for item in ordered_tokens
            if (
                int(item.get("sequence_no") or 0),
                int(item.get("native_order") or 0),
            )
            < key
            and isinstance(item.get("context_tokens"), int)
        ]
        following = [
            item
            for item in ordered_tokens
            if (
                int(item.get("sequence_no") or 0),
                int(item.get("native_order") or 0),
            )
            > key
            and isinstance(item.get("context_tokens"), int)
        ]
        derived: list[str] = []
        if row.get("tokens_before") is None and previous:
            row["tokens_before"] = previous[-1]["context_tokens"]
            derived.append("before")
        if row.get("tokens_after") is None and following:
            row["tokens_after"] = following[0]["context_tokens"]
            derived.append("after")
        if derived:
            row["token_measurement"] = (
                f"{row.get('token_measurement') or 'unavailable'};"
                f"derived_{'_'.join(derived)}_from_adjacent_samples"
            )
        rendered.append(row)
    return rendered


_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent token trajectory</title>
<style>
:root{color-scheme:dark;--bg:#0b0e14;--panel:#121722;--grid:#293140;--text:#e9eef7;
--muted:#8792a5;--cyan:#58d9f9;--violet:#a78bfa;--amber:#f7b955;--red:#ff667a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.45 Inter,ui-sans-serif,system-ui,sans-serif}.shell{max-width:1560px;margin:auto;padding:28px}
h1{font-size:24px;margin:0 0 5px}.sub{color:var(--muted)}.cards{display:flex;gap:10px;
flex-wrap:wrap;margin:20px 0}.card{min-width:150px;background:var(--panel);border:1px solid #232b39;
border-radius:10px;padding:11px 14px}.card b{display:block;font-size:20px}.card span{color:var(--muted)}
.panel{background:var(--panel);border:1px solid #232b39;border-radius:12px;padding:14px;
box-shadow:0 18px 50px #0005}.controls{display:flex;gap:18px;align-items:center;flex-wrap:wrap;
margin:2px 0 12px;color:var(--muted)}label{display:flex;gap:7px;align-items:center}
input[type=range]{width:180px}svg{display:block;width:100%;height:auto;overflow:visible}
.axis{fill:var(--muted);font-size:11px}.day{stroke:#546074;stroke-width:1;stroke-dasharray:4 5}
.day-label{fill:#aeb7c5;font-size:10px}.context{fill:none;stroke:var(--cyan);stroke-width:2}
.input{fill:none;stroke:var(--violet);stroke-width:2}.output{fill:none;stroke:var(--amber);stroke-width:2}
.compact{stroke:var(--red);stroke-width:1.5;stroke-dasharray:3 3}.compact-dot{fill:var(--red)}
.session{stroke:#fff5;stroke-dasharray:1 5}.grid{stroke:var(--grid);stroke-width:1}
.legend{display:flex;gap:18px;margin:10px 2px;color:var(--muted)}.sw{width:16px;height:3px;
display:inline-block;margin-right:6px;vertical-align:middle}.tip{position:fixed;pointer-events:none;
display:none;background:#090c12f2;border:1px solid #394355;border-radius:8px;padding:9px 11px;
max-width:380px;z-index:4;box-shadow:0 10px 30px #0008;font-size:12px;white-space:pre-line}
.warn{color:#ffc36b;margin:10px 0}.empty{fill:var(--muted);font-size:16px}
</style>
</head>
<body><main class="shell">
<h1>Agent token trajectory</h1><div class="sub" id="subtitle"></div>
<div class="cards" id="cards"></div><div class="warn" id="warnings"></div>
<section class="panel">
<div class="controls">
<label>Start <input id="start" type="range" min="0" max="100" value="0"></label>
<label>End <input id="end" type="range" min="0" max="100" value="100"></label>
<label><input id="sessions" type="checkbox" checked> session boundaries</label>
</div>
<svg id="chart" viewBox="0 0 1480 760" role="img" aria-label="Agent context and cumulative token curves"></svg>
<div class="legend">
<span><i class="sw" style="background:var(--cyan)"></i>active context</span>
<span><i class="sw" style="background:var(--violet)"></i>cumulative input</span>
<span><i class="sw" style="background:var(--amber)"></i>cumulative output</span>
<span><i class="sw" style="background:var(--red)"></i>compaction</span>
</div></section></main><div class="tip" id="tip"></div>
<script>
const DATA=__DATA__, NS="http://www.w3.org/2000/svg";
const svg=document.getElementById("chart"),tip=document.getElementById("tip");
const fmt=n=>n==null?"n/a":Number(n).toLocaleString();
document.getElementById("subtitle").textContent=
  `${DATA.backend} · ${DATA.simulatedDays} simulated days · ${DATA.complete?"complete":"partial telemetry"}`;
document.getElementById("warnings").textContent=DATA.warnings.length?DATA.warnings.join(" · "):"";
const compactCount=DATA.compactions.length,calls=DATA.tokens.length;
const inputTotal=DATA.tokens.reduce((a,x)=>a+(Number(x.input_tokens)||0),0);
const outputTotal=DATA.tokens.reduce((a,x)=>a+(Number(x.output_tokens)||0),0);
document.getElementById("cards").innerHTML=[
 ["LLM calls",fmt(calls)],["Compactions",fmt(compactCount)],
 ["Input tokens",fmt(inputTotal)],["Output tokens",fmt(outputTotal)]
].map(([k,v])=>`<div class=card><b>${v}</b><span>${k}</span></div>`).join("");
function el(name,attrs={},text=""){const n=document.createElementNS(NS,name);
 for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;return n}
function ordered(){
 const rows=[
  ...DATA.tokens.map(x=>({...x,_kind:"token"})),
  ...DATA.compactions.map(x=>({...x,_kind:"compaction"}))
 ];
 rows.sort((a,b)=>(a.sequence_no-b.sequence_no)||(a.native_order-b.native_order)||
  (a._kind==="compaction"?1:-1));rows.forEach((x,i)=>x._x=i);return rows
}
const all=ordered();
function render(){
 svg.replaceChildren();const start=+document.getElementById("start").value;
 const end=Math.max(start+1,+document.getElementById("end").value);
 const lo=Math.floor(all.length*start/100),hi=Math.max(lo+1,Math.ceil(all.length*end/100));
 const visible=all.slice(lo,hi),tokens=visible.filter(x=>x._kind==="token");
 const comps=visible.filter(x=>x._kind==="compaction");
 const W=1480,L=78,R=24,T=34,H1=330,G=72,H2=240,B=T+H1+G+H2;
 if(!visible.length){svg.append(el("text",{x:W/2,y:300,class:"empty","text-anchor":"middle"},"No token telemetry"));return}
 const xmin=visible[0]._x,xmax=Math.max(xmin+1,visible.at(-1)._x);
 const x=v=>L+(v-xmin)/(xmax-xmin)*(W-L-R);
 const contexts=tokens.map(x=>x.context_tokens).filter(Number.isFinite);
 const maxContext=Math.max(1,...contexts);
 let ci=0,co=0;for(const row of all){if(row._kind!=="token")continue;
  ci+=Number(row.input_tokens)||0;co+=Number(row.output_tokens)||0;row._cumInput=ci;row._cumOutput=co}
 const maxSpend=Math.max(1,...tokens.flatMap(x=>[x._cumInput||0,x._cumOutput||0]));
 const y1=v=>T+H1-(v/maxContext)*H1,y2=v=>T+H1+G+H2-(v/maxSpend)*H2;
 for(let i=0;i<=4;i++){const a=i/4;const gy=T+a*H1;svg.append(el("line",{x1:L,x2:W-R,y1:gy,y2:gy,class:"grid"}));
  svg.append(el("text",{x:L-10,y:gy+4,class:"axis","text-anchor":"end"},fmt(Math.round(maxContext*(1-a)))));
  const gy2=T+H1+G+a*H2;svg.append(el("line",{x1:L,x2:W-R,y1:gy2,y2:gy2,class:"grid"}));
  svg.append(el("text",{x:L-10,y:gy2+4,class:"axis","text-anchor":"end"},fmt(Math.round(maxSpend*(1-a)))))}
 const firstByDay=new Map();for(const row of visible)if(!firstByDay.has(row.simulated_day))firstByDay.set(row.simulated_day,row);
 for(const [day,row] of firstByDay){const xx=x(row._x);svg.append(el("line",{x1:xx,x2:xx,y1:T-12,y2:B,class:"day"}));
  svg.append(el("text",{x:xx+4,y:T-17,class:"day-label"},`Day ${day}`))}
 const path=(rows,key,y)=>rows.filter(r=>Number.isFinite(r[key])).map((r,i)=>`${i?"L":"M"}${x(r._x)},${y(r[key])}`).join(" ");
 svg.append(el("path",{d:path(tokens,"context_tokens",y1),class:"context"}));
 svg.append(el("path",{d:path(tokens,"_cumInput",y2),class:"input"}));
 svg.append(el("path",{d:path(tokens,"_cumOutput",y2),class:"output"}));
 let priorSession=null;if(document.getElementById("sessions").checked)for(const row of tokens){
  if(priorSession!==null&&row.session_id!==priorSession)svg.append(el("line",{x1:x(row._x),x2:x(row._x),y1:T,y2:B,class:"session"}));
  priorSession=row.session_id}
 for(const row of comps){const xx=x(row._x);svg.append(el("line",{x1:xx,x2:xx,y1:T,y2:B,class:"compact"}));
  const dot=el("circle",{cx:xx,cy:T+8,r:5,class:"compact-dot"});dot.addEventListener("mousemove",e=>show(e,
   `Compaction · Day ${row.simulated_day}\\nBefore: ${fmt(row.tokens_before)}\\nAfter: ${fmt(row.tokens_after)}\\nTrigger: ${row.trigger||"n/a"}\\nMeasurement: ${row.token_measurement}\\nSession: ${row.session_id||"n/a"}`));
  dot.addEventListener("mouseleave",hide);svg.append(dot)}
 for(const row of tokens){if(!Number.isFinite(row.context_tokens))continue;const hit=el("circle",
  {cx:x(row._x),cy:y1(row.context_tokens),r:7,fill:"transparent"});
  hit.addEventListener("mousemove",e=>show(e,`Day ${row.simulated_day} · slot ${row.slot}\\nSequence: ${row.sequence_no}\\nContext: ${fmt(row.context_tokens)}\\nInput: ${fmt(row.input_tokens)}\\nCached input: ${fmt(row.cached_input_tokens)}\\nOutput: ${fmt(row.output_tokens)}\\nSession: ${row.session_id||"n/a"}\\nSource: ${row.source}`));
  hit.addEventListener("mouseleave",hide);svg.append(hit)}
 svg.append(el("text",{x:L,y:T-4,class:"axis"},"Active context tokens"));
 svg.append(el("text",{x:L,y:T+H1+G-10,class:"axis"},"Cumulative spend tokens"));
}
function show(e,text){tip.textContent=text;tip.style.display="block";tip.style.left=(e.clientX+13)+"px";tip.style.top=(e.clientY+13)+"px"}
function hide(){tip.style.display="none"}
for(const id of ["start","end","sessions"])document.getElementById(id).addEventListener("input",render);
render();
</script></body></html>
"""
