export function showLoadError() {
  const el = document.createElement("div");
  el.id = "loadError";
  el.innerHTML =
    "<b>Could not load <code>character_interactions.json</code>.</b>" +
    "<p>Generate it first by placing <code>.txt</code> files in the <code>input</code> directory and running <code>python3 app.py</code>, then reload this page.</p>" +
    "<p>Make sure you are viewing this page through a local server (<code>python3 -m http.server</code>), not as a <code>file://</code> URL.</p>";
  document.body.appendChild(el);
}

export function buildLinks(data) {
  if (data.edges) {
    return data.edges.map((e) => ({
      source: e.source,
      target: e.target,
      value: e.weight,
      confidence: e.confidence,
      evidence: e.evidence || {},
    }));
  }
  const links = [];
  (data.matrix || []).forEach((row, i) => {
    row.forEach((value, j) => {
      if (j > i && value > 0) {
        links.push({
          source: data.characters[i],
          target: data.characters[j],
          value,
          evidence: {},
        });
      }
    });
  });
  return links;
}
