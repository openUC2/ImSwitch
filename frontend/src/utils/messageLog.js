import { useSyncExternalStore } from "react";

/**
 * A bounded log of messages, kept outside the Redux store.
 *
 * A running scan sends dozens of messages a second. In the store each of them
 * woke every component subscribed to it, for a log nobody had open. Here one
 * costs an array push; only an open log view hears of them, a few times a second.
 */
export function createMessageLog(max, intervalMs = 250) {
  let entries = []; // replaced on every change: the views compare references
  let pending = [];
  let timer = null;
  let total = 0;
  const listeners = new Set();

  const flush = () => {
    clearTimeout(timer);
    timer = null;
    if (!pending.length) return;
    entries = [...entries, ...pending].slice(-max);
    pending = [];
    listeners.forEach((l) => l());
  };

  return {
    /** Newest last; ``t`` is when it arrived. */
    add(message) {
      total += 1;
      pending.push({ t: Date.now(), message });
      if (pending.length >= 2 * max) pending = pending.slice(-max);
      if (listeners.size && !timer) timer = setTimeout(flush, intervalMs);
    },
    clear() {
      pending = [];
      entries = [];
      listeners.forEach((l) => l());
    },
    get: () => entries,
    /** Messages since the page opened, also those dropped or cleared. */
    total: () => total,
    subscribe(listener) {
      listeners.add(listener);
      flush(); // what arrived while nobody looked
      return () => listeners.delete(listener);
    },
  };
}

const shorten = (value) =>
  typeof value === "string" && value.length > 2000 ? `(${value.length} characters)` : value;

/** A signal with its pictures (base64 texts of megabytes) left out. */
export const withoutPictures = (signal) => {
  const slim = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, shorten(v)]));
  const args = signal?.args;
  if (!args || typeof args !== "object" || Array.isArray(args)) return slim(signal || {});
  return {
    ...slim(signal),
    args: Object.fromEntries(
      Object.entries(args).map(([k, v]) => [
        k, v && typeof v === "object" && !Array.isArray(v) ? slim(v) : shorten(v),
      ]),
    ),
  };
};

/** Every signal of the backend, for the Socket view. */
export const socketLog = createMessageLog(100);
/** What goes to and comes from the UC2 board, for the serial view. */
export const serialLog = createMessageLog(500);

export const useMessageLog = (log) => useSyncExternalStore(log.subscribe, log.get);
