import json

import networkx as nx

# ---------- 1. read the graph saved by build_graph_nx.py ----------
G = nx.read_gexf("results/figures/ecg_graph.gexf")
# ---------- who is this recording? ----------
person = next(iter(G.nodes(data=True)))[1]        # the same on every node
CARD = ("Patient {patient_id} | recording {exam_id} | age {age} | {sex}").format(**person)

# ---------- 2. collect the nodes and links ----------
nodes = [{"id": n, "name": d["label"], "wave": d["wave"], "lead": d["lead"], "beat": d["beat"],
          "gap": d["gap"], "shape": [float(v) for v in d["shape"].split(",")]}
         for n, d in G.nodes(data=True)]
links = [{"source": a, "target": b, "type": d["relation"]} for a, b, d in G.edges(data=True)]

# ---------- 3. the 3D web page (uses the 3d-force-graph library) ----------
PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>ECG graph in 3D</title>
<script src="https://cdn.jsdelivr.net/npm/3d-force-graph@1/dist/3d-force-graph.min.js"></script>
<style>
  body { margin:0; overflow:hidden; font-family:Helvetica,Arial,sans-serif; font-size:13px; }
  #bar, #side { position:fixed; z-index:10; background:#fff; border:1px solid #ddd; padding:8px 12px; }
  #bar { top:8px; left:8px; }
  #side { top:8px; right:8px; width:250px; max-height:88vh; overflow:auto; }
  .name { position:fixed; transform:translate(-50%,-50%); pointer-events:none; white-space:nowrap;
          font-size:10px; font-weight:bold; color:#111; z-index:5;
          text-shadow:0 0 3px #fff, 0 0 3px #fff, 0 0 3px #fff; }
  #side a { color:#1565c0; cursor:pointer; }
  .tip { background:#222; color:#fff; padding:3px 8px; border-radius:4px; }
</style></head><body>
<div id="graph"></div>
<div id="names"></div>
<div id="bar">
  <div><strong>CARD_TEXT</strong></div>
  <label><input type="checkbox" class="type" value="next wave" checked> next wave (black)</label>
  <label><input type="checkbox" class="type" value="other lead" checked> other lead (orange)</label>
  <label><input type="checkbox" class="type" value="next beat" checked> next beat (blue)</label>
  &nbsp; Beats <select id="beats"></select>
  <label><input type="checkbox" id="spin"> turn by itself</label>
  <label><input type="checkbox" id="labels" checked> names</label>
  <button id="back" style="display:none">&larr; Back to whole graph</button>
  <span id="count"></span>
</div>
<div id="side"></div>
<script>
var data = DATA;
var COLOR = { "P":"#3a9d46", "QRS":"#f36924", "T":"#9c4f96" };
var RGB = { "next wave":"40,40,40", "other lead":"240,165,30", "next beat":"40,110,220" };
var info = {};
data.nodes.forEach(function (n) { info[n.id] = n; });
var picked = null, near = {};
var whole = null;                 // the whole graph, kept while one node is shown alone
function el(id) { return document.getElementById(id); }
function end(x) { return typeof x === "object" ? x.id : x; }     // id of a link's end
function mine(l) { return picked !== null && (end(l.source) === picked || end(l.target) === picked); }

var graph = ForceGraph3D()(el("graph"))
  .backgroundColor("#ffffff")
  .nodeLabel(function (n) { return "<span class='tip'>" + n.name + "</span>"; })
  .linkLabel(function (l) { return "<span class='tip'>" + l.type + "</span>"; })
  .nodeColor(function (n) { return COLOR[n.wave]; })
  .nodeOpacity(0.95)
  .nodeResolution(16)
  .linkOpacity(1)
  .linkWidth(function () { return picked === null ? 0 : 1; })
  .linkColor(function (l) {
    var alpha = picked !== null ? 1 : (l.type === "other lead" ? 0.18 : 0.45);
    return "rgba(" + RGB[l.type] + "," + alpha + ")";
  })
  .onNodeClick(function (n) { isolate(n.id); })
  .onNodeDragEnd(function (n) { n.fx = n.x; n.fy = n.y; n.fz = n.z; })
  ;
graph.d3Force("charge").strength(-60);

function help() {
  el("side").innerHTML = "<b>3D explorer</b><p>Drag the background: turn<br>Wheel: zoom<br>" +
    "Right-drag: move<br>Drag a node: pull it<br>Click a node: show only its subgraph</p>";
}

// show only one node, its neighbours and the links between it and them
function isolate(id) {
  if (whole === null) whole = graph.graphData();
  picked = id;
  var d = info[id], groups = {}, around = [], links = [];
  var types = Array.from(document.querySelectorAll(".type:checked")).map(function (b) { return b.value; });
  data.links.forEach(function (l) {
    var a = end(l.source), b = end(l.target);
    if (types.indexOf(l.type) < 0 || (a !== id && b !== id)) return;
    var other = a === id ? b : a;
    around.push(other);
    links.push({ source:a, target:b, type:l.type });
    (groups[l.type] = groups[l.type] || []).push(other);
  });
  var copy = function (n, x, y) {           // a copy, placed at a fixed point
    return { id:n.id, name:n.name, wave:n.wave, fx:x, fy:y, fz:0 };
  };
  var nodes = [copy(d, 0, 0)];
  around.forEach(function (other, i) {
    var angle = 2 * Math.PI * i / around.length;
    nodes.push(copy(info[other], 100 * Math.cos(angle), 100 * Math.sin(angle)));
  });
  graph.graphData({ nodes:nodes, links:links });
  graph.cameraPosition({ x:0, y:0, z:300 }, { x:0, y:0, z:0 }, 600);
  el("back").style.display = "";
  el("count").textContent = " | " + nodes.length + " nodes, " + links.length + " links";

  var top = Math.max.apply(null, d.shape.map(Math.abs)) || 1;
  var points = d.shape.map(function (v, i) { return (i * 3.7) + "," + (40 - 35 * v / top); });
  var html = "<b>" + d.name + "</b><p>lead " + d.lead + ", beat " + d.beat + "<br>" + d.gap +
    " s since previous beat</p><svg width='236' height='80'><polyline fill='none' stroke='" +
    COLOR[d.wave] + "' stroke-width='1.5' points='" + points.join(" ") + "'/></svg>";
  for (var type in groups)
    html += "<p><b>" + type + "</b> (" + groups[type].length + ")<br>" + groups[type].map(function (o) {
      return "<a data-id='" + o + "'>" + info[o].name + "</a>"; }).join("<br>") + "</p>";
  el("side").innerHTML = html;
  el("side").querySelectorAll("a").forEach(function (a) {
    a.onclick = function () { isolate(a.dataset.id); };
  });
}

// names are written over the canvas and follow their nodes
var tags = {};
function drawNames() {
  var show = el("labels").checked, seen = {};
  graph.graphData().nodes.forEach(function (n) {
    if (!show || n.x === undefined) return;
    if (!tags[n.id]) {
      tags[n.id] = document.createElement("div");
      tags[n.id].className = "name";
      tags[n.id].textContent = n.name;
      el("names").appendChild(tags[n.id]);
    }
    var p = graph.graph2ScreenCoords(n.x, n.y, n.z);
    tags[n.id].style.left = p.x + "px";
    tags[n.id].style.top = p.y + "px";
    tags[n.id].style.display = "";
    seen[n.id] = true;
  });
  for (var id in tags) if (!seen[id]) tags[id].style.display = "none";
  requestAnimationFrame(drawNames);
}

// show the chosen beats and link types
var totalBeats = Math.max.apply(null, data.nodes.map(function (n) { return n.beat; }));
for (var k = 1; k <= totalBeats; k++)
  el("beats").add(new Option(k === totalBeats ? "all " + k : "1 to " + k, k));
el("beats").value = totalBeats;          // start with the whole recording

function rebuild() {
  var last = Number(el("beats").value);
  var types = Array.from(document.querySelectorAll(".type:checked")).map(function (b) { return b.value; });
  var shown = data.nodes.filter(function (n) { return n.beat <= last; });
  var links = data.links.filter(function (l) {
    return types.indexOf(l.type) >= 0 && info[end(l.source)].beat <= last && info[end(l.target)].beat <= last;
  }).map(function (l) { return { source:end(l.source), target:end(l.target), type:l.type }; });
  picked = null; whole = null; el("back").style.display = "none";
  graph.graphData({ nodes:shown, links:links });
  el("count").textContent = " | " + shown.length + " nodes, " + links.length + " links";
  help();
}
el("back").onclick = function () {
  picked = null;
  graph.graphData(whole);
  el("count").textContent = " | " + whole.nodes.length + " nodes, " + whole.links.length + " links";
  whole = null; el("back").style.display = "none"; help();
  setTimeout(function () { graph.zoomToFit(600, 40); }, 800);
};
document.querySelectorAll(".type").forEach(function (b) { b.onchange = function () { if (picked === null) rebuild(); else { var id = picked; rebuild(); isolate(id); } }; });
el("beats").onchange = rebuild;

var angle = 0;
setInterval(function () {                // slow rotation when the box is ticked
  if (!el("spin").checked) return;
  var p = graph.cameraPosition(), r = Math.hypot(p.x, p.z);
  angle = Math.atan2(p.x, p.z) + 0.004;
  graph.cameraPosition({ x: r * Math.sin(angle), z: r * Math.cos(angle) });
}, 30);
rebuild();
drawNames();
setTimeout(function () { if (picked === null) graph.zoomToFit(800, 40); }, 4000);
</script></body></html>
"""

# ---------- 4. write the page ----------
with open("results/figures/explore_3d.html", "w", encoding="utf-8") as file:
    file.write(PAGE.replace("CARD_TEXT", CARD).replace("DATA", json.dumps({"nodes": nodes, "links": links})))
print("Saved results/figures/explore_3d.html:", len(nodes), "nodes,", len(links), "links")