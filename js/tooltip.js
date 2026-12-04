import { state } from "./state.js";
import { idOf } from "./utils.js";

export function nodeTooltipHTML(d) {
  const deg = state.degreeMap.get(d.id) || 0;
  const aliases = state.aliasMap.get(d.id) || [];
  let html = `<b>${d.id}</b>`;
  if (aliases.length) html += `<br><i>aka ${aliases.join(", ")}</i>`;
  if (d.mentions != null) {
    html += `<br>Mentions: ${d.mentions}`;
    if (d.coref_mentions) html += ` (${d.named_mentions} named)`;
    if (d.scenes != null) html += `<br>Scenes: ${d.scenes}`;
    if (d.weighted_degree != null)
      html += `<br>Weighted degree: ${d.weighted_degree}`;
  }
  html += `<br>Connections: ${deg}`;
  return html;
}

export function linkTooltipHTML(d) {
  let html = `<b>${idOf(d.source)} - ${idOf(d.target)}</b><br>Weight: ${d.value}`;
  if (d.confidence != null) html += `<br>Confidence: ${d.confidence}`;
  const parts = Object.entries(d.evidence || {})
    .sort((a, b) => b[1] - a[1])
    .map(([key, count]) => `${key.replace(/_/g, " ")}: ${count}`);
  if (parts.length) html += `<br><i>${parts.join("<br>")}</i>`;
  return html;
}

export function moveTip(event) {
  state.tip
    .style("left", event.clientX + 12 + "px")
    .style("top", event.clientY + 12 + "px");
}
