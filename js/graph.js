import { height, width } from "./constants.js";
import {
  onLinkMouseLeave,
  onLinkMouseOver,
  onNodeClick,
  onNodeMouseLeave,
  onNodeMouseOver,
} from "./interactions.js";
import { state } from "./state.js";
import { moveTip } from "./tooltip.js";
import { cssVar, idOf, linkKey } from "./utils.js";
import { fitToScreen } from "./viewport.js";

let linksLayer, nodesLayer, labelsLayer;
let simulation = null;

export function setupGraph() {
  state.svgRoot = d3
    .select("body")
    .append("svg")
    .attr("width", "100%")
    .attr("height", "100%")
    .attr("viewBox", [0, 0, width, height])
    .attr("preserveAspectRatio", "xMidYMid meet");

  state.container = state.svgRoot.append("g");

  state.zoom = d3
    .zoom()
    .on("zoom", (event) => state.container.attr("transform", event.transform));
  state.svgRoot.call(state.zoom);

  state.svgRoot
    .append("defs")
    .append("marker")
    .attr("id", "arrow")
    .attr("viewBox", "0 -5 10 10")
    .attr("refX", 18)
    .attr("refY", 0)
    .attr("markerWidth", 6)
    .attr("markerHeight", 6)
    .attr("orient", "auto")
    .append("path")
    .attr("d", "M0,-5L10,0L0,5")
    .attr("fill", "#9aa0a6")
    .attr("opacity", 0.6);

  linksLayer = state.container.append("g").attr("class", "links");
  nodesLayer = state.container.append("g").attr("class", "nodes");
  labelsLayer = state.container.append("g").attr("class", "labels");

  state.tip = d3
    .select("body")
    .append("div")
    .attr("id", "tip")
    .style("position", "fixed")
    .style("pointer-events", "none")
    .style("opacity", 0)
    .style("padding", "6px 8px")
    .style("border-radius", "6px")
    .style("box-shadow", "0 2px 8px rgba(0,0,0,.08)")
    .style("font", "12px system-ui");

  window.addEventListener("resize", () => fitToScreen(60));
}

export function renderGraph(nodes, links) {
  if (simulation) simulation.stop();

  state.visibleNeighbors = new Map(nodes.map((n) => [n.id, new Set()]));
  links.forEach((l) => {
    state.visibleNeighbors.get(idOf(l.source))?.add(idOf(l.target));
    state.visibleNeighbors.get(idOf(l.target))?.add(idOf(l.source));
  });

  state.linksSel = linksLayer.selectAll("path").data(links, linkKey);
  state.linksSel.exit().remove();
  state.linksSel = state.linksSel
    .enter()
    .append("path")
    .attr("class", "link")
    .attr("fill", "none")
    .attr("stroke-opacity", 0.35)
    .attr("marker-end", "url(#arrow)")
    .on("mouseover", onLinkMouseOver)
    .on("mousemove", moveTip)
    .on("mouseleave", onLinkMouseLeave)
    .merge(state.linksSel)
    .attr("stroke", cssVar("--link-stroke"))
    .attr("stroke-width", (d) => 1 + 2 * (d.value / state.maxWeight));

  state.nodesSel = nodesLayer.selectAll("circle").data(nodes, (d) => d.id);
  state.nodesSel.exit().remove();
  state.nodesSel = state.nodesSel
    .enter()
    .append("circle")
    .attr("class", "node")
    .call(drag())
    .on("mouseover", onNodeMouseOver)
    .on("mousemove", moveTip)
    .on("mouseleave", onNodeMouseLeave)
    .on("click", onNodeClick)
    .merge(state.nodesSel)
    .attr("r", (d) => state.rScale(state.degreeMap.get(d.id)))
    .attr("fill", (d) => state.colorScale(state.degreeMap.get(d.id)))
    .attr("stroke", cssVar("--node-stroke"))
    .attr("stroke-width", 1.2);

  state.labelsSel = labelsLayer.selectAll("text").data(nodes, (d) => d.id);
  state.labelsSel.exit().remove();
  state.labelsSel = state.labelsSel
    .enter()
    .append("text")
    .attr("class", "label")
    .attr("font-size", 10)
    .attr("stroke-width", 3)
    .attr("paint-order", "stroke")
    .text((d) => d.id)
    .merge(state.labelsSel)
    .attr("fill", cssVar("--label-fill"))
    .attr("stroke", cssVar("--label-stroke"));

  simulation = d3
    .forceSimulation(nodes)
    .force(
      "link",
      d3
        .forceLink(links)
        .id((d) => d.id)
        .distance((d) => 120 + 240 * (1 - d.value / state.maxWeight) * 1.33)
        .strength((d) => 0.2 + 0.6 * (d.value / state.maxWeight)),
    )
    .force(
      "charge",
      d3.forceManyBody().strength(-200).theta(0.9).distanceMax(930),
    )
    .force(
      "collide",
      d3
        .forceCollide()
        .radius((d) => state.rScale(state.degreeMap.get(d.id)) + 9)
        .strength(0.9),
    )
    .force("center", d3.forceCenter(width / 2, height / 2))
    .on("tick", ticked);

  simulation.on("end.fit", () => {
    fitToScreen(60);
    simulation.on("end.fit", null);
  });
}

function arcPath(d) {
  const x1 = d.source.x,
    y1 = d.source.y,
    x2 = d.target.x,
    y2 = d.target.y;
  const dx = x2 - x1,
    dy = y2 - y1;
  const dr = Math.hypot(dx, dy) * state.curver(d.source.id.length);
  return `M${x1},${y1}A${dr},${dr} 0 0,1 ${x2},${y2}`;
}

function ticked() {
  state.linksSel.attr("d", arcPath);
  state.nodesSel.attr("cx", (d) => d.x).attr("cy", (d) => d.y);
  state.labelsSel.attr("x", (d) => d.x + 6).attr("y", (d) => d.y + 3);
}

function drag() {
  return d3
    .drag()
    .on("start", (event, d) => {
      if (!event.active) simulation.alphaTarget(0.3).restart();
      d.fx = d.x;
      d.fy = d.y;
    })
    .on("drag", (event, d) => {
      d.fx = event.x;
      d.fy = event.y;
    })
    .on("end", (event, d) => {
      if (!event.active) simulation.alphaTarget(0);
      d.fx = null;
      d.fy = null;
    });
}
