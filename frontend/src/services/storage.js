// Thin localStorage wrapper. localStorage is per-browser and NOT secure account storage.
export const KEYS = {
  conversations: "pavangpt.conversations.v1",
  active: "pavangpt.active.v1",
  settings: "pavangpt.settings.v1",
};

export function loadJSON(key, fallback) {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(key) : null;
    return raw === null ? fallback : JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function saveJSON(key, value) {
  try {
    if (typeof localStorage !== "undefined") localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage full or blocked: the app keeps working in memory */
  }
}
