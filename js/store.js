const KEY = "torch-steps-v1";
let s = { done: {}, code: {}, notes: {} };
try { s = { ...s, ...JSON.parse(localStorage.getItem(KEY) || "{}") }; } catch { /* private window: progress lives until the tab closes */ }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* same */ } };
export const store = {
  done: id => s.done[id],
  finish(id, again) { s.done[id] = { at: Date.now(), again: !!again }; save(); },
  code: id => s.code[id],
  setCode(id, v) { if (v == null) delete s.code[id]; else s.code[id] = v; save(); },
  notes: id => s.notes[id] || {},
  setNote(id, k, v) { (s.notes[id] ||= {})[k] = v; save(); },
  dump: () => JSON.stringify(s),
  load(t) { const n = JSON.parse(t); if (!n || typeof n.done !== "object") throw new Error("not a progress file"); s = { done: {}, code: {}, notes: {}, ...n }; save(); },
  clear() { s = { done: {}, code: {}, notes: {} }; save(); },
};
