import { K_MAX } from "./constants.js";
import {
  applyKHopBtn,
  applyNodeLimitBtn,
  clearBtn,
  clearKHopBtn,
  closeKHopBtn,
  darkModeToggleEl,
  egoCloseBtn,
  egoDownloadBtn,
  egoOverlayEl,
  egoViewBtn,
  filterToggleEl,
  fitBtn,
  inputEl,
  kInputEl,
  khopMenuEl,
  nodeLimitInputEl,
} from "./dom.js";
import { downloadEgoSVG, hideEgoOverlay, showEgoOverlay } from "./ego.js";
import { applyFacets } from "./facets.js";
import { hideKHopMenu } from "./khopMenu.js";
import { clearSearch, reapplySearchFromUI } from "./search.js";
import { Facet, state } from "./state.js";
import { setDarkMode } from "./theme.js";
import { debounce } from "./utils.js";
import { fitToScreen } from "./viewport.js";

export function setupUI() {
  readNodeLimit();

  applyNodeLimitBtn.addEventListener("click", () => {
    readNodeLimit();
    applyFacets();
  });

  nodeLimitInputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      readNodeLimit();
      applyFacets();
    }
  });

  darkModeToggleEl.addEventListener("change", () => {
    setDarkMode(darkModeToggleEl.checked);
  });

  egoViewBtn.addEventListener("click", () => {
    if (!state.khopSeedId) return;
    const kVal = Math.max(1, Math.min(K_MAX, +kInputEl.value || 1));
    kInputEl.value = String(kVal);
    showEgoOverlay(state.khopSeedId, kVal);
  });

  egoCloseBtn.addEventListener("click", hideEgoOverlay);
  egoDownloadBtn.addEventListener("click", () => downloadEgoSVG());

  const handleSearch = debounce(() => reapplySearchFromUI(), 120);

  inputEl.addEventListener("input", handleSearch);
  filterToggleEl.addEventListener("change", () => handleSearch());

  clearBtn.addEventListener("click", () => {
    inputEl.value = "";
    filterToggleEl.checked = false;
    clearSearch();
  });

  fitBtn.addEventListener("click", () => fitToScreen(60));

  applyKHopBtn.addEventListener("click", () => {
    Facet.k = Math.max(0, Math.min(K_MAX, +kInputEl.value || 0));
    if (state.khopSeedId) Facet.seed = state.khopSeedId;
    applyFacets();
  });

  clearKHopBtn.addEventListener("click", () => {
    Facet.k = 0;
    Facet.seed = "";
    kInputEl.value = "0";
    applyFacets();
  });

  closeKHopBtn.addEventListener("click", hideKHopMenu);

  document.addEventListener("click", (e) => {
    if (!khopMenuEl.style.display || khopMenuEl.style.display === "none") {
      return;
    }
    const inside = khopMenuEl.contains(e.target);
    const clickedNode = e.target && e.target.tagName === "circle";
    if (!inside && !clickedNode) hideKHopMenu();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (egoOverlayEl.style.display === "block") {
      hideEgoOverlay();
    } else {
      hideKHopMenu();
    }
  });
}

function readNodeLimit() {
  state.currentNodeLimit = Math.max(
    1,
    Math.round(+nodeLimitInputEl.value) || 15,
  );
  nodeLimitInputEl.value = String(state.currentNodeLimit);
}
