import { darkModeToggleEl, egoOverlayEl } from "./dom.js";
import { renderEgoRadial } from "./ego.js";
import { state } from "./state.js";
import { cssVar } from "./utils.js";

export function initDarkMode() {
  const saved = localStorage.getItem("characterGraphDarkMode");
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const enabled = saved === null ? prefersDark : saved === "true";
  darkModeToggleEl.checked = enabled;
  setDarkMode(enabled, false);
}

export function setDarkMode(enabled, persist = true) {
  document.body.classList.toggle("dark-mode", enabled);
  if (persist) {
    localStorage.setItem("characterGraphDarkMode", String(enabled));
  }
  updateGraphTheme();
}

function updateGraphTheme() {
  if (state.svgRoot) state.svgRoot.style("background", cssVar("--bg"));
  if (state.linksSel) state.linksSel.attr("stroke", cssVar("--link-stroke"));
  if (state.nodesSel) state.nodesSel.attr("stroke", cssVar("--node-stroke"));
  if (state.labelsSel) {
    state.labelsSel
      .attr("fill", cssVar("--label-fill"))
      .attr("stroke", cssVar("--label-stroke"));
  }
  if (state.tip) {
    state.tip
      .style("background", cssVar("--tooltip-bg"))
      .style("border", `1px solid ${cssVar("--tooltip-border")}`)
      .style("color", cssVar("--tooltip-text"));
  }
  if (state.lastEgo && egoOverlayEl && egoOverlayEl.style.display === "block") {
    renderEgoRadial(state.lastEgo.seedId, state.lastEgo.k);
  }
}
