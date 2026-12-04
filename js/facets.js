import { renderGraph } from "./graph.js";
import { reapplySearchFromUI } from "./search.js";
import { Facet, state } from "./state.js";
import { buildAdjacency, getTopNodeIdsByDegree, kHopSet } from "./topology.js";
import { debounce, idOf } from "./utils.js";

let facetNodeKeep = new Set();

function computeVisibleIds() {
  if (Facet.seed && Facet.k > 0) {
    const kSet = kHopSet(Facet.seed, Facet.k, buildAdjacency());
    if (kSet) return kSet;
  }
  return getTopNodeIdsByDegree(state.currentNodeLimit);
}

export const applyFacets = debounce(() => {
  facetNodeKeep = computeVisibleIds();

  const nodes = state.allNodes.filter((n) => facetNodeKeep.has(n.id));
  const links = state.allLinks.filter(
    (l) =>
      facetNodeKeep.has(idOf(l.source)) && facetNodeKeep.has(idOf(l.target)),
  );

  renderGraph(nodes, links);
  reapplySearchFromUI();
}, 50);
