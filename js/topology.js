import { state } from "./state.js";
import { idOf } from "./utils.js";

export function buildAdjacency() {
  const adj = new Map(state.allNodes.map((n) => [n.id, new Set()]));
  for (const l of state.allLinks) {
    adj.get(idOf(l.source))?.add(idOf(l.target));
    adj.get(idOf(l.target))?.add(idOf(l.source));
  }
  return adj;
}

export function getTopNodeIdsByDegree(limit) {
  return new Set(
    [...state.allNodes]
      .sort((a, b) => {
        const degDiff =
          (state.degreeMap.get(b.id) || 0) - (state.degreeMap.get(a.id) || 0);
        if (degDiff !== 0) return degDiff;
        return a.id.localeCompare(b.id);
      })
      .slice(0, Math.max(1, limit))
      .map((n) => n.id),
  );
}

export function kHopSet(seedId, k, adj) {
  if (!seedId || k <= 0) return null;
  const seen = new Set([seedId]);
  let frontier = [seedId];

  for (let step = 0; step < k; step++) {
    const next = [];
    for (const v of frontier) {
      for (const u of adj.get(v) || []) {
        if (!seen.has(u)) {
          seen.add(u);
          next.push(u);
        }
      }
    }
    if (!next.length) break;
    frontier = next;
  }

  return seen;
}

export function kHopBFS(seedId, k, adj) {
  const dist = new Map();
  dist.set(seedId, 0);
  let frontier = [seedId];

  for (let step = 1; step <= k; step++) {
    const next = [];
    for (const v of frontier) {
      for (const u of adj.get(v) || []) {
        if (!dist.has(u)) {
          dist.set(u, step);
          next.push(u);
        }
      }
    }
    if (!next.length) break;
    frontier = next;
  }

  return dist;
}
