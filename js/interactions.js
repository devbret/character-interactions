import { showKHopMenu } from "./khopMenu.js";
import { reapplySearchFromUI } from "./search.js";
import { state } from "./state.js";
import { linkTooltipHTML, nodeTooltipHTML } from "./tooltip.js";
import { idOf } from "./utils.js";

export function onNodeMouseOver(event, d) {
  const isNeighbor = (n) =>
    n.id === d.id || state.visibleNeighbors.get(d.id)?.has(n.id);
  state.nodesSel.classed("dim", (n) => !isNeighbor(n));
  state.labelsSel.classed("dim", (n) => !isNeighbor(n));
  state.linksSel.classed(
    "dim",
    (l) => idOf(l.source) !== d.id && idOf(l.target) !== d.id,
  );
  state.labelsSel.filter((n) => n.id === d.id).raise();
  state.tip.style("opacity", 1).html(nodeTooltipHTML(d));
}

export function onNodeMouseLeave() {
  state.tip.style("opacity", 0);
  state.nodesSel.classed("dim", false);
  state.labelsSel.classed("dim", false);
  state.linksSel.classed("dim", false);
  reapplySearchFromUI();
}

export function onNodeClick(event, d) {
  if (event.defaultPrevented) return;
  state.khopSeedId = d.id;
  showKHopMenu(event.clientX, event.clientY, d.id);
}

export function onLinkMouseOver(event, d) {
  d3.select(event.currentTarget).classed("hover", true);
  state.tip.style("opacity", 1).html(linkTooltipHTML(d));
}

export function onLinkMouseLeave(event) {
  d3.select(event.currentTarget).classed("hover", false);
  state.tip.style("opacity", 0);
}
