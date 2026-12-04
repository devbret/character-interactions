import { filterToggleEl, inputEl } from "./dom.js";
import { state } from "./state.js";
import { idOf } from "./utils.js";
import { fitToScreen } from "./viewport.js";

function nodeMatches(n, q) {
  if (n.id.toLowerCase().includes(q)) return true;
  const aliases = state.aliasMap.get(n.id) || [];
  return aliases.some((a) => a.toLowerCase().includes(q));
}

export function reapplySearchFromUI() {
  const q = (inputEl?.value || "").trim().toLowerCase();
  if (!q) {
    clearSearch();
    return;
  }
  const filterMode = !!filterToggleEl?.checked;
  filterMode ? applyFilter(q) : applyHighlight(q);
}

function applyHighlight(q) {
  if (!state.nodesSel) return;
  const matches = new Set(
    state.allNodes.filter((n) => nodeMatches(n, q)).map((n) => n.id),
  );

  state.nodesSel
    .classed("hidden", false)
    .classed("match", (d) => matches.has(d.id))
    .classed("dim", (d) => !matches.has(d.id));

  state.labelsSel
    .classed("hidden", false)
    .classed("match", (d) => matches.has(d.id))
    .classed("dim", (d) => !matches.has(d.id));

  state.linksSel
    .classed("hidden", false)
    .classed(
      "match",
      (l) => matches.has(idOf(l.source)) || matches.has(idOf(l.target)),
    )
    .classed(
      "dim",
      (l) => !(matches.has(idOf(l.source)) || matches.has(idOf(l.target))),
    );
}

function applyFilter(q) {
  if (!state.nodesSel) return;
  const matches = new Set(
    state.allNodes.filter((n) => nodeMatches(n, q)).map((n) => n.id),
  );

  state.nodesSel
    .classed("hidden", (d) => !matches.has(d.id))
    .classed("match", (d) => matches.has(d.id))
    .classed("dim", false);

  state.labelsSel
    .classed("hidden", (d) => !matches.has(d.id))
    .classed("match", (d) => matches.has(d.id))
    .classed("dim", false);

  state.linksSel
    .classed(
      "hidden",
      (l) => !(matches.has(idOf(l.source)) || matches.has(idOf(l.target))),
    )
    .classed(
      "match",
      (l) => matches.has(idOf(l.source)) || matches.has(idOf(l.target)),
    )
    .classed("dim", false);

  fitToScreen(60);
}

export function clearSearch() {
  if (!state.nodesSel) return;
  state.nodesSel.classed("match dim hidden", false);
  state.labelsSel.classed("match dim hidden", false);
  state.linksSel.classed("match dim hidden", false);
}
