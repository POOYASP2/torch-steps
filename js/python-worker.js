// Runs Python (Pyodide) away from the page, so that an endless loop can be stopped.
const base = new URL("../", import.meta.url).href;
let run;
const ready = (async () => {
  const { loadPyodide } = await import(base + "vendor/pyodide/pyodide.mjs");
  const [py, mini, harness] = await Promise.all([
    loadPyodide({ indexURL: base + "vendor/pyodide/" }),
    fetch(base + "py/minitorch.py").then(r => r.text()),
    fetch(base + "py/harness.py").then(r => r.text()),
  ]);
  await py.loadPackage(base + "vendor/pyodide/numpy-2.6.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl", { messageCallback() {} });
  py.FS.writeFile("minitorch.py", mini);
  py.FS.writeFile("harness.py", harness);
  py.runPython("import sys; sys.path.insert(0, '.'); import minitorch, harness");
  run = py.globals.get("harness") || py.pyimport("harness");
  postMessage({ ready: true });
})();
ready.catch(e => postMessage({ failed: String(e) }));
onmessage = async ({ data }) => {
  await ready;
  postMessage({ id: data.id, result: JSON.parse(run.run(data.given || "", data.code, data.tests)) });
};
