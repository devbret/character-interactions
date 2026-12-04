import { egoOverlayEl } from "./dom.js";
import { state } from "./state.js";
import { buildAdjacency, kHopBFS } from "./topology.js";
import { cssVar, idOf } from "./utils.js";

export function hideEgoOverlay() {
  if (!egoOverlayEl) return;
  egoOverlayEl.style.display = "none";
  state.lastEgo = null;
  d3.select("#egoCanvas").selectAll("*").remove();
}

export function showEgoOverlay(seedId, k) {
  if (!seedId || !egoOverlayEl) return;
  egoOverlayEl.style.display = "block";
  state.lastEgo = { seedId, k };
  const count = renderEgoRadial(seedId, k);
  const noun = count === 1 ? "node" : "nodes";
  document.getElementById("egoTitle").textContent =
    `Ego network for "${seedId}" (k=${k}, ${count} ${noun})`;
}

export function downloadEgoSVG() {
  const srcSvg = d3.select("#egoCanvas").select("svg").node();
  if (!srcSvg) return;

  const svg = srcSvg.cloneNode(true);

  const style = document.createElement("style");
  style.textContent =
    'text { font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif; }';
  svg.insertBefore(style, svg.firstChild);

  const serializer = new XMLSerializer();
  const src = serializer.serializeToString(svg);
  const blob = new Blob([src], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);

  const a = document.createElement("a");
  a.href = url;
  a.download = "ego-network.svg";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function renderEgoRadial(seedId, k) {
  d3.select("#egoCanvas").selectAll("*").remove();

  const adj = buildAdjacency();
  const dist = kHopBFS(seedId, k, adj);

  if (!dist.has(seedId)) {
    dist.set(seedId, 0);
  }

  const nodesSub = state.allNodes.filter((n) => dist.has(n.id));
  const nodeSet = new Set(nodesSub.map((n) => n.id));

  const linksSub = state.allLinks.filter(
    (l) => nodeSet.has(idOf(l.source)) && nodeSet.has(idOf(l.target)),
  );

  const wrap = document.getElementById("egoCard");
  const W = wrap.clientWidth || window.innerWidth * 0.92;
  const H = (wrap.clientHeight || window.innerHeight * 0.9) - 44;

  const svg = d3
    .select("#egoCanvas")
    .append("svg")
    .attr("width", W)
    .attr("height", H);

  const g = svg.append("g");

  const zoomEgo = d3
    .zoom()
    .on("zoom", (ev) => g.attr("transform", ev.transform));
  svg.call(zoomEgo);

  const cx = W / 2;
  const cy = H / 2;
  const rings = Math.max(1, k);
  const ringGap = (0.42 * Math.min(W, H)) / rings;

  const byRing = Array.from({ length: k + 1 }, () => []);
  nodesSub.forEach((n) => byRing[dist.get(n.id) || 0].push(n));

  const subDeg = new Map(nodesSub.map((n) => [n.id, 0]));
  linksSub.forEach((l) => {
    subDeg.set(idOf(l.source), (subDeg.get(idOf(l.source)) || 0) + 1);
    subDeg.set(idOf(l.target), (subDeg.get(idOf(l.target)) || 0) + 1);
  });

  byRing.forEach((arr) =>
    arr.sort((a, b) => (subDeg.get(b.id) || 0) - (subDeg.get(a.id) || 0)),
  );

  const pos = new Map();
  byRing.forEach((arr, r) => {
    const R = r === 0 ? 0 : r * ringGap;
    const n = Math.max(1, arr.length);
    const angleStep = (2 * Math.PI) / n;

    arr.forEach((node, i) => {
      let x, y;
      if (r === 0) {
        x = cx;
        y = cy;
      } else {
        const a = i * angleStep - Math.PI / 2;
        x = cx + R * Math.cos(a);
        y = cy + R * Math.sin(a);
      }
      pos.set(node.id, { x, y });
    });
  });

  const ringStroke = cssVar("--ring-stroke");
  const linkStroke = cssVar("--link-stroke");
  const labelFill = cssVar("--label-fill");
  const seedFill = cssVar("--ego-seed-fill");
  const nodeFill = cssVar("--ego-node-fill");
  const nodeStroke = cssVar("--node-stroke");

  const ringsLayer = g.append("g");
  for (let r = 1; r <= k; r++) {
    ringsLayer
      .append("circle")
      .attr("cx", cx)
      .attr("cy", cy)
      .attr("r", r * ringGap)
      .attr("fill", "none")
      .attr("stroke", ringStroke)
      .attr("stroke-dasharray", "3 4");
  }

  const egoLinksLayer = g.append("g");
  egoLinksLayer
    .selectAll("line")
    .data(linksSub)
    .enter()
    .append("line")
    .attr("x1", (d) => pos.get(idOf(d.source)).x)
    .attr("y1", (d) => pos.get(idOf(d.source)).y)
    .attr("x2", (d) => pos.get(idOf(d.target)).x)
    .attr("y2", (d) => pos.get(idOf(d.target)).y)
    .attr("stroke", linkStroke)
    .attr("stroke-opacity", 0.35)
    .attr(
      "stroke-width",
      (d) => 1 + 2 * ((d.value || 1) / (state.maxWeight || 1)),
    );

  const egoNodesLayer = g.append("g");
  const circles = egoNodesLayer
    .selectAll("circle")
    .data(nodesSub)
    .enter()
    .append("circle")
    .attr("cx", (d) => pos.get(d.id).x)
    .attr("cy", (d) => pos.get(d.id).y)
    .attr("r", (d) =>
      dist.get(d.id) === 0 ? 12 : 6 + Math.min(10, subDeg.get(d.id) || 0),
    )
    .attr("fill", (d) => (dist.get(d.id) === 0 ? seedFill : nodeFill))
    .attr("stroke", nodeStroke)
    .attr("stroke-width", 2);

  const egoLabelsLayer = g.append("g");
  egoLabelsLayer
    .selectAll("text")
    .data(nodesSub)
    .enter()
    .append("text")
    .attr("x", (d) => pos.get(d.id).x + (dist.get(d.id) === 0 ? 0 : 10))
    .attr("y", (d) => pos.get(d.id).y + 4)
    .attr("text-anchor", (d) => (dist.get(d.id) === 0 ? "middle" : "start"))
    .attr("font-size", (d) => (dist.get(d.id) === 0 ? 13 : 10))
    .attr("fill", labelFill)
    .text((d) => d.id);

  circles.filter((d) => dist.get(d.id) === 0).raise();

  return nodesSub.length;
}
