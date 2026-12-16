// src/hooks/useStoredState.js
import { useEffect, useState } from "react";

/**
 * useState kept in the browser: an app is unmounted when another one opens, and its
 * parameters would be lost. ``key`` must be unique; a stored object overrides the fields of
 * ``initial`` one by one, so fields added later get their default. ``storage``:
 * localStorage (kept) or sessionStorage (gone with the tab).
 */
const useStoredState = (key, initial, storage = window.localStorage) => {
  const [value, setValue] = useState(() => {
    try {
      const saved = JSON.parse(storage.getItem(key));
      if (saved == null) return initial;
      const fields = initial && typeof initial === "object" && !Array.isArray(initial);
      return fields ? { ...initial, ...saved } : saved;
    } catch (e) {
      return initial;
    }
  });
  useEffect(() => {
    try {
      storage.setItem(key, JSON.stringify(value));
    } catch (e) { /* storage full or blocked: kept until the app closes */ }
  }, [key, value, storage]);
  return [value, setValue];
};

export default useStoredState;
