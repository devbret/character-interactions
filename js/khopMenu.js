import { kInputEl, khopMenuEl } from "./dom.js";
import { Facet } from "./state.js";

export function showKHopMenu(clientX, clientY, nodeId) {
  if (!khopMenuEl) return;

  document.getElementById("khopTitle").textContent = `k-hop from "${nodeId}"`;
  if (Facet.seed === nodeId) kInputEl.value = String(Facet.k || 0);

  const pad = 8;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const rect = { w: 260, h: 140 };

  let left = clientX + 12;
  let top = clientY + 12;

  if (left + rect.w + pad > vw) left = vw - rect.w - pad;
  if (top + rect.h + pad > vh) top = vh - rect.h - pad;

  khopMenuEl.style.left = `${left}px`;
  khopMenuEl.style.top = `${top}px`;
  khopMenuEl.style.display = "block";
}

export function hideKHopMenu() {
  if (khopMenuEl) khopMenuEl.style.display = "none";
}
