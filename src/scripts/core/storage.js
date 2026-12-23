/**
 * localStorage wrapper that never throws (storage can be disabled in private
 * browsing or by site settings). Keys are mirrored in the inline boot script
 * in index.html, so change both together.
 */
export const STORAGE_KEYS = {
  theme: "porto:theme",
  language: "porto:lang",
};

export function readStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function writeStorage(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Preference just won't persist; nothing else depends on it.
  }
}
