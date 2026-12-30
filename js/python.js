const LIMIT = 25000;
let worker, ready, count = 0;
export function warmUp() {
  if (worker) return ready;
  worker = new Worker(new URL("python-worker.js", import.meta.url), { type: "module" });
  const w = worker;
  ready = new Promise((ok, no) => {
    const stop = why => { w.terminate(); if (worker === w) worker = null; no(new Error(why)); };
    w.addEventListener("message", ({ data }) => { if (data.ready) ok(); if (data.failed) stop(data.failed); });
    w.addEventListener("error", e => stop(e.message || "The Python worker could not start."));
  });
  ready.catch(() => {});
  return ready;
}
export async function runPython(given, code, tests) {
  await warmUp();
  const id = ++count, w = worker;
  return new Promise(ok => {
    const timer = setTimeout(() => {
      w.terminate(); worker = null; warmUp();
      ok({ ok: false, out: "", results: [], plots: [], error: `Stopped after ${LIMIT / 1000} seconds. Is there a loop that never ends?` });
    }, LIMIT);
    const hear = ({ data }) => { if (data.id === id) { clearTimeout(timer); w.removeEventListener("message", hear); ok(data.result); } };
    w.addEventListener("message", hear);
    w.postMessage({ id, given, code, tests });
  });
}
