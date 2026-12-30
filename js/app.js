import { parseUnit } from "./parser.js";
import { h, inline, md } from "./dom.js";
import { views } from "./exercises.js";
import { store } from "./store.js";

const FILES = ["00-core", "01-basics", "02-ffnn", "03-rnn", "04-cnn", "05-gnn", "06-embeddings", "07-shallow-ad", "08-deep-ad", "09-word2vec", "10-darkvec", "11-transformers", "12-pretrained", "13-final"];
const TYPES = { lesson: "Lesson", order: "Build the diagram", sort: "Sort", quiz: "Questions", blanks: "Fill the gaps", code: "Complete the code", debug: "Debug", memory: "Learn it by heart", lab: "Experiment" };
const BLOCKS = { data: "Data", model: "Model", loss: "Loss and optimizer", train: "Training", eval: "Evaluation", all: "Whole program" };
const main = document.getElementById("main"), top = document.getElementById("top");
let units, all;

const hours = m => m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60 ? m % 60 + " min" : ""}`.trim();
const sum = list => list.reduce((t, e) => t + e.min, 0);
const core = () => all.filter(e => !e.optional);
const link = e => "#/" + e.id;

function bar(crumb) {
  const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme:dark)").matches ? "dark" : "light")) === "dark";
  const theme = h("button", { class: "plain", onclick() { const t = dark() ? "light" : "dark"; document.documentElement.dataset.theme = t; try { localStorage.setItem("torch-steps-theme", t); } catch { /* not saved */ } theme.textContent = dark() ? "Light" : "Dark"; } }, dark() ? "Light" : "Dark");
  top.replaceChildren(h("a", { class: "brand", href: "#/" }, "torch-steps"), h("span", { class: "crumb" }, crumb || ""),
    h("div", { class: "right" }, crumb && h("a", { class: "plain", href: "#/" }, "All exercises"), theme));
}

function home() {
  document.title = "torch-steps: learn to write PyTorch"; bar();
  const c = core(), done = c.filter(e => store.done(e.id)), again = all.filter(e => store.done(e.id)?.again), next = c.find(e => !store.done(e.id));
  const file = h("input", { type: "file", accept: ".json", class: "sr", tabindex: -1, async onchange() { try { store.load(await file.files[0].text()); home(); } catch { status.textContent = "This file is not a torch-steps progress file."; } } });
  const status = h("span", { role: "status" });
  const chip = e => { const d = store.done(e.id); return h("a", { class: `step${d ? d.again ? " again" : " done" : ""}${e.optional ? " opt" : ""}${e.type === "lesson" ? " les" : ""}`, "data-b": e.block, href: link(e), title: `${TYPES[e.type]}, ${e.min} min${e.optional ? ", extra" : ""}` }, e.title, d && h("span", { class: "sr" }, d.again ? "practise again" : "done")); };
  let sure = false;
  main.replaceChildren(h("div", { class: "home" },
    h("h1", {}, "Write PyTorch without looking it up"),
    h("p", { class: "lead" }, `Learn one small idea at a time, answer a quick question about it, then use it in an exercise. ${all.filter(e => e.type === "lesson").length} short lessons and ${all.filter(e => e.type !== "lesson").length} exercises, about ${Math.round(sum(c) / 60)} hours.`),
    h("div", { class: "start" }, next ? h("a", { class: "btn main", href: link(next) }, done.length ? "Continue" : "Start") : h("strong", {}, "You finished the whole path."), next && h("span", {}, `${next.title} (${next.min} min)`)),
    h("div", { class: "bar", role: "progressbar", "aria-label": "Progress", "aria-valuenow": done.length, "aria-valuemax": c.length }, h("i", { style: `width:${done.length / c.length * 100}%` })),
    h("div", { class: "barnote" }, h("span", {}, `${done.length} of ${c.length} done`), h("span", {}, `about ${hours(sum(c) - sum(done))} left`)),
    again.length > 0 && h("div", { class: "note" }, h("h2", {}, "Practise these again"), h("div", { class: "steps" }, again.map(chip))),
    h("div", { class: "key" }, Object.entries(BLOCKS).map(([k, v]) => h("span", { "data-b": k }, v)), h("span", { class: "nokey" }, "Filled: lesson"), h("span", { class: "nokey" }, "Dashed: extra, not counted in the hours")),
    units.map(u => h("section", { class: "unit" }, h("div", { class: "no" }, u.chapter || (u.unit === "core" ? "0" : "★")),
      h("div", {}, h("h2", {}, u.title), h("p", {}, u.sub), h("p", {}, hours(sum(u.exercises.filter(e => !e.optional))))), h("div", { class: "steps" }, u.exercises.map(chip)))),
    h("div", { class: "foot" },
      h("p", {}, "Your code runs in this browser, with a small library that copies the parts of PyTorch, PyTorch Geometric and scikit-learn used here. Nothing is sent to a server. Your progress is saved only in this browser."),
      h("button", { class: "btn", onclick() { const a = h("a", { href: URL.createObjectURL(new Blob([store.dump()], { type: "application/json" })), download: "torch-steps-progress.json" }); a.click(); } }, "Save progress to a file"),
      h("button", { class: "btn", onclick: () => file.click() }, "Load progress"),
      h("button", { class: "plain", onclick(e) { if (sure) { store.clear(); home(); } else { sure = true; e.target.textContent = "Press again to delete all progress"; } } }, "Delete progress"), file, status)));
  main.scrollTop = 0; scrollTo(0, 0);
}

function exercise(ex) {
  const u = units.find(x => x.unit === ex.unit), i = all.indexOf(ex), prev = all[i - 1], next = all[i + 1];
  document.title = ex.title + " | torch-steps"; bar(`${u.title}, ${u.exercises.indexOf(ex) + 1} of ${u.exercises.length}`);
  const end = h("div", { "aria-live": "polite" });
  const go = h("a", { class: "btn", href: next ? link(next) : "#/" }, next ? "Next: " + next.title : "Back to the overview");
  const finish = (again, text) => {
    store.finish(ex.id, again); go.classList.add("main");
    end.replaceChildren(h("div", { class: "res good" }, h("h2", {}, again ? "Seen, not yet learned" : text || "Solved"), again && h("p", {}, "This one is now in your list to practise again."), ex.why && md(ex.why)));
    end.scrollIntoView({ block: "nearest" });
  };
  const nav = () => h("div", { class: "next" }, prev ? h("a", { class: "btn", href: link(prev) }, "Back") : h("span"), go);
  if (ex.type === "lesson") {
    main.replaceChildren(h("section", { class: "do lesson", "data-b": ex.block }, h("div", { class: "tag" }, h("b", {}, BLOCKS[ex.block]), h("span", {}, "Lesson"), h("span", {}, `${ex.min} min`)), h("h1", {}, inline(ex.title)), ...views.lesson(ex, finish), end, nav()));
    return scrollTo(0, 0);
  }
  const read = h("section", { class: "read", "data-b": ex.block },
    h("div", { class: "tag" }, h("b", {}, BLOCKS[ex.block]), h("span", {}, TYPES[ex.type]), h("span", {}, `${ex.min} min`), ex.optional && h("span", {}, "Extra")),
    h("h1", {}, inline(ex.title)), md(ex.learn), h("div", { class: "job" }, h("h2", {}, "Your task"), md(ex.task)));
  const work = h("section", { class: "do", "data-b": ex.block, "aria-label": "Workspace" });
  work.append(...views[ex.type](ex, finish).filter(Boolean), end, nav());
  main.replaceChildren(h("div", { class: "work" }, read, work)); scrollTo(0, 0);
}

function route() {
  const id = decodeURIComponent(location.hash.slice(2)), ex = all.find(e => e.id === id);
  ex ? exercise(ex) : home();
}
try {
  units = await Promise.all(FILES.map(async f => { const r = await fetch(new URL(`../content/${f}.txt`, import.meta.url)); if (!r.ok) throw new Error(`content/${f}.txt: ${r.status}`); return parseUnit(await r.text()); }));
  all = units.flatMap(u => u.exercises);
  addEventListener("hashchange", route); route();
} catch (e) {
  main.replaceChildren(h("p", { class: "loading" }, `The exercises could not be loaded (${e.message}). Reload the page. If you opened the file directly, start a local server first: python3 -m http.server`));
}
