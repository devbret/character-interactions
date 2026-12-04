import { height, width } from "./constants.js";
import { state } from "./state.js";

export function fitToScreen(pad = 40) {
  if (!state.container) return;
  const bbox = state.container.node().getBBox();
  if (!bbox.width || !bbox.height) return;

  const cx = bbox.x + bbox.width / 2;
  const cy = bbox.y + bbox.height / 2;
  const k = Math.min(
    width / (bbox.width + pad * 2),
    height / (bbox.height + pad * 2),
    1,
  );

  const transform = d3.zoomIdentity
    .translate(width / 2, height / 2)
    .scale(k)
    .translate(-cx, -cy);

  state.svgRoot
    .transition()
    .duration(300)
    .call(state.zoom.transform, transform);
}
