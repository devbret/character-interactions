export const debounce = (fn, ms = 200) => {
  let t;
  return (...a) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...a), ms);
  };
};

export const idOf = (endpoint) =>
  typeof endpoint === "object" ? endpoint.id : endpoint;
export const linkKey = (l) => `${idOf(l.source)}->${idOf(l.target)}`;
export const cssVar = (name) =>
  getComputedStyle(document.body).getPropertyValue(name).trim();
