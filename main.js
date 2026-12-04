import { buildLinks, showLoadError } from "./js/data.js";
import { applyFacets } from "./js/facets.js";
import { setupGraph } from "./js/graph.js";
import { state } from "./js/state.js";
import { initDarkMode } from "./js/theme.js";
import { setupUI } from "./js/ui.js";
import { idOf } from "./js/utils.js";

function init(data) {
  const baseNodes = data.nodes || (data.characters || []).map((id) => ({ id }));
  state.allNodes = baseNodes.map((n) => ({ ...n }));
  state.allLinks = buildLinks(data);
  state.aliasMap = new Map(Object.entries(data.aliases || {}));

  state.maxWeight = d3.max(state.allLinks, (d) => d.value) || 1;

  state.degreeMap = new Map(state.allNodes.map((n) => [n.id, 0]));
  state.allLinks.forEach((l) => {
    state.degreeMap.set(
      idOf(l.source),
      (state.degreeMap.get(idOf(l.source)) || 0) + 1,
    );
    state.degreeMap.set(
      idOf(l.target),
      (state.degreeMap.get(idOf(l.target)) || 0) + 1,
    );
  });

  const degExtent = d3.extent(state.allNodes, (d) => state.degreeMap.get(d.id));
  state.rScale = d3
    .scaleSqrt()
    .domain([degExtent[0] || 1, degExtent[1] || 1])
    .range([6, 22]);
  state.colorScale = d3
    .scaleSequential(d3.interpolateTurbo)
    .domain([degExtent[0] || 0, degExtent[1] || 1]);
  state.curver = d3
    .scaleLinear()
    .domain(d3.extent(state.allNodes, (d) => d.id.length))
    .range([0.45, 0.85]);

  setupGraph();
  setupUI();
  initDarkMode();
  applyFacets();
}

fetch("character_interactions.json")
  .then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then(init)
  .catch((error) => {
    console.error("Error loading JSON data:", error);
    showLoadError();
  });
