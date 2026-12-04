export const state = {
  svgRoot: null,
  container: null,
  zoom: null,
  nodesSel: null,
  linksSel: null,
  labelsSel: null,
  tip: null,
  allNodes: [],
  allLinks: [],
  aliasMap: new Map(),
  degreeMap: null,
  rScale: null,
  colorScale: null,
  curver: null,
  maxWeight: 1,
  visibleNeighbors: new Map(),
  currentNodeLimit: 15,
  khopSeedId: null,
  lastEgo: null,
};

export const Facet = { seed: "", k: 0 };
