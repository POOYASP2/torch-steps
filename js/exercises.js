import { h, code, inline, md } from "./dom.js";
import { dragging } from "./drag.js";
import { runPython, warmUp } from "./python.js";
import { store } from "./store.js";
import * as CM from "../vendor/codemirror.js";

const shuffle = a => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const isCode = t => /[()=@[\]]|^[a-z_]+\.[a-z_]+$|^\w+$/i.test(t);
const piece = (text, b) => h("button", { class: "piece", type: "button", "data-t": text, "data-b": b }, isCode(text) ? code(text) : text);
const lock = p => { p.setAttribute("aria-disabled", "true"); p.classList.add("ok"); };
const live = () => h("div", { "aria-live": "polite" });
const say = (box, ...kids) => { box.replaceChildren(...kids); box.firstChild?.scrollIntoView?.({ block: "nearest" }); };
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;

// Each view gets (exercise, finish) and returns the elements of the right side. finish(again) marks it as solved.
export const views = {
  order(ex, finish) {
    const slots = [], bank = h("div", { class: "bank", "data-place": "bank" }), msg = live();
    const draw = (nodes, wrap) => nodes.forEach((n, i) => {
      if (i) wrap.append(h("div", { class: "arrow" }));
      if (n.kind === "group") {
        const f = h("div", { class: "frame" }, h("div", { class: "name" }, n.text)); draw(n.children, f); wrap.append(f);
      } else {
        const el = h("div", { class: "slot", tabindex: 0, role: "button", "aria-label": "Empty place: " + (n.note || "step") });
        slots.push({ el, n }); wrap.append(h("div", { class: "slotrow" }, el, h("div", { class: "say" }, n.note ? inline(n.note) : "")));
      }
    });
    const dia = h("div", { class: "diagram", "data-b": ex.block }); draw(ex.tree.children, dia);
    const fill = () => bank.replaceChildren(...shuffle([...slots.map(s => s.n.text), ...(ex.extra || [])]).map(t => piece(t, ex.block)));
    const root = h("div", { style: "display:contents" }, bank, dia);
    dragging(root, { places: ".slot:not(.ok),.bank", drop(p, place) {
      msg.replaceChildren(); place.classList.remove("no");
      if (place === bank) return bank.append(p);
      const old = place.firstElementChild, from = p.parentElement;
      if (old && old !== p) (from.matches(".slot") ? from : bank).append(old);
      place.append(p);
    } });
    fill();
    let tries = 0;
    const check = () => {
      let good = 0; tries++;
      const left = {};
      slots.forEach(s => { if (s.n.swap) (left[s.n.swap] ||= []).push(s.n.text); });
      for (const { el, n } of slots) {
        const p = el.firstElementChild, t = p?.dataset.t;
        const pool = n.swap && left[n.swap];
        const ok = p && (pool ? pool.includes(t) : t === n.text);
        if (ok) { good++; if (pool) pool.splice(pool.indexOf(t), 1); el.classList.add("ok"); el.classList.remove("no"); lock(p); }
        else if (p) { el.classList.add("no"); bank.append(p); }
      }
      if (good === slots.length) finish();
      else say(msg, h("p", { class: "hint" }, `${good} of ${slots.length} are right. The green ones stay. Try the others again.`));
    };
    const show = () => {
      for (const { el, n } of slots) { if (el.matches(".ok")) continue; el.firstElementChild?.remove(); const p = piece(n.text, ex.block); el.append(p); el.classList.add("ok"); lock(p); }
      bank.replaceChildren(); finish(true);
    };
    return [root, h("div", { class: "row" }, h("button", { class: "btn main", onclick: check }, "Check"), h("button", { class: "plain push", onclick: show }, "Show the answer")), msg];
  },

  sort(ex, finish) {
    const items = ex.binList.flatMap(b => b.items.map(t => ({ t, bin: b.name })));
    const bank = h("div", { class: "bank" }), msg = live();
    bank.append(...shuffle(items).map(i => piece(i.t, ex.block)));
    const bins = ex.binList.map(b => ({ b, el: h("div", { class: "bin", tabindex: 0, role: "button", "aria-label": b.name }, h("h3", {}, inline(b.name))) }));
    const root = h("div", { style: "display:contents" }, bank, h("div", { class: "bins" }, bins.map(b => b.el)));
    dragging(root, { places: ".bin,.bank", drop(p, place) { msg.replaceChildren(); place.append(p); } });
    const check = () => {
      let good = 0;
      for (const { b, el } of bins) for (const p of [...el.querySelectorAll(".piece")])
        if (b.items.includes(p.dataset.t)) { good++; lock(p); } else bank.append(p);
      if (good === items.length) finish();
      else say(msg, h("p", { class: "hint" }, `${good} of ${items.length} are right. The others are back at the top.`));
    };
    const show = () => { bins.forEach(({ b, el }) => { el.querySelectorAll(".piece").forEach(p => p.remove()); b.items.forEach(t => { const p = piece(t, ex.block); lock(p); el.append(p); }); }); bank.replaceChildren(); finish(true); };
    return [root, h("div", { class: "row" }, h("button", { class: "btn main", onclick: check }, "Check"), h("button", { class: "plain push", onclick: show }, "Show the answer")), msg];
  },

  quiz(ex, finish) {
    let left = ex.questions.length, wrong = 0;
    return ex.questions.map((q, n) => {
      const why = h("div", { "aria-live": "polite" });
      const opts = q.options.map((o, i) => h("button", { class: "opt", type: "button", onclick() {
        opts.forEach(b => b.disabled = true);
        opts[q.answer].classList.add("right");
        if (i !== q.answer) { wrong++; opts[i].classList.add("wrong"); }
        why.append(h("p", { class: "why" }, i === q.answer ? "Right. " : "Not this one. ", inline(q.why)));
        if (!--left) finish(wrong * 2 > ex.questions.length, wrong ? `${ex.questions.length - wrong} of ${ex.questions.length} right.` : "All right.");
      } }, inline(o)));
      return h("div", { class: "q" }, h("p", {}, h("strong", {}, `${n + 1}. `), inline(q.q)), h("div", { class: "opts" }, opts), why);
    });
  },

  blanks(ex, finish) {
    const drag = ex.mode === "drag", msg = live(), holes = [];
    let src = ""; const marks = [];
    for (const p of ex.pieces) {
      if (p.text !== undefined) { src += p.text; continue; }
      const el = drag ? h("span", { class: "hole", tabindex: 0, role: "button", "aria-label": `Gap ${holes.length + 1}` })
        : h("input", { class: "hole", "aria-label": `Gap ${holes.length + 1}`, autocomplete: "off", autocapitalize: "off", spellcheck: "false",
          oninput: () => el.classList.remove("no"), onkeydown: e => { if (e.key === "Enter") check(); } });
      holes.push({ el, a: p.answers });
      marks.push({ from: src.length, to: src.length + p.answers[0].length, el }); src += p.answers[0];
    }
    const text = h("pre", { class: "gap" }, code(src, marks));
    const bank = drag && h("div", { class: "bank" }, shuffle([...holes.map(x => x.a[0]), ...(ex.extra || [])]).map(t => piece(t, ex.block)));
    const root = h("div", { style: "display:contents" }, bank, text);
    if (drag) dragging(root, { places: ".hole:not(.ok),.bank", drop(p, place) {
      msg.replaceChildren(); place.classList.remove("no");
      if (place !== bank && place.firstElementChild) bank.append(place.firstElementChild);
      place.append(p);
    } });
    const norm = s => s.replace(/\s+/g, "").replace(/'/g, '"').replace(/^\((.*)\)$/, "$1");
    function check() {
      let good = 0;
      for (const { el, a } of holes) {
        const v = drag ? el.firstElementChild?.dataset.t || "" : el.value;
        const ok = v && a.some(x => norm(x) === norm(v));
        el.classList.toggle("ok", !!ok); el.classList.toggle("no", !ok);
        if (ok) { good++; if (drag) lock(el.firstElementChild); else el.readOnly = true; }
        else if (drag && el.firstElementChild) bank.append(el.firstElementChild);
      }
      if (good === holes.length) finish();
      else say(msg, h("p", { class: "hint" }, `${good} of ${holes.length} are right. Look at the red gaps again.`));
    }
    const show = () => { for (const { el, a } of holes) { el.classList.remove("no"); el.classList.add("ok"); if (drag) { const p = piece(a[0], ex.block); lock(p); el.replaceChildren(p); } else { el.value = a[0]; el.readOnly = true; } } bank && bank.replaceChildren(); finish(true); };
    return [root, h("div", { class: "row" }, h("button", { class: "btn main", onclick: check }, "Check"), h("button", { class: "plain push", onclick: show }, "Show the answer")), msg];
  },

  lab(ex, finish) {
    warmUp();
    const msg = live(), seen = new Set(), curves = {};
    let now;
    const buttons = ex.optionList.map(o => h("button", { class: "btn", "aria-pressed": "false", onclick(e) { now = o; buttons.forEach(b => b.setAttribute("aria-pressed", b === e.currentTarget)); msg.replaceChildren(); go.disabled = false; } }, o.name));
    const go = h("button", { class: "btn main", disabled: true, async onclick() {
      go.disabled = true; say(msg, h("p", {}, "Training…"));
      try {
        for (const k of ["ok", now.key]) if (!curves[k]) {
          const r = await runPython(ex.given, `plot(loss=experiment(${JSON.stringify(k)}))`, "check('ran', True)");
          if (!r.ok) throw new Error(r.error || "The experiment did not run.");
          curves[k] = r.plots[0].loss;
        }
        seen.add(now.key); buttons[ex.optionList.indexOf(now)].classList.add("seen");
        say(msg, h("div", { class: "res" }, h("h2", {}, now.name), chart(curves.ok, now.key === "ok" ? null : curves[now.key], now.name), h("h3", {}, "Effect"), h("p", {}, inline(now.effect))));
        if (seen.size === ex.optionList.length) finish();
      } catch (e) { say(msg, h("p", { class: "err" }, String(e.message || e))); }
      go.disabled = false;
    } }, "Run");
    return [h("div", { class: "labs" }, buttons), h("div", { class: "row" }, go), msg];
  },

  lesson(ex, finish) {
    const n = ex.cards.length, segs = ex.cards.map(() => h("i")), stage = h("div", { class: "card", tabindex: -1 }), known = new Set();
    let at = 0;
    const next = h("button", { class: "btn main", type: "button", onclick() { if (at < n - 1) { at++; show(true); } else { segs[at].className = "on"; finish(false, "Lesson finished"); } } });
    const back = h("button", { class: "plain", type: "button", onclick() { at--; show(true); } }, "Previous card");
    function show(move) {
      const c = ex.cards[at], msg = live(), i = at;
      segs.forEach((s, k) => { s.className = k < at ? "on" : k === at ? "now" : ""; });
      const free = () => { known.add(i); next.disabled = false; };
      next.textContent = at < n - 1 ? "Continue" : "Finish the lesson"; next.disabled = !!c.kind && !known.has(at); back.hidden = !at;
      const good = () => { free(); msg.replaceChildren(h("p", { class: "yes" }, h("strong", {}, "Right. "), inline(c.why))); next.focus({ preventScroll: true }); next.scrollIntoView({ block: "nearest" }); };
      const no = t => msg.replaceChildren(h("p", { class: "hint" }, t));
      const q = c.kind && { choice: askChoice, gaps: askGaps, lines: askLines }[c.kind](c, good, no);
      stage.replaceChildren(h("p", { class: "count" }, `Card ${at + 1} of ${n}`), h("h2", {}, inline(c.title)), md(c.text), ...(q ? [h("div", { class: "ask" }, h("p", {}, h("strong", {}, inline(c.ask))), q, msg)] : []));
      if (move) { stage.focus({ preventScroll: true }); scrollTo(0, 0); stage.closest(".do")?.scrollTo(0, 0); }
    }
    show();
    return [h("div", { class: "segs", "aria-hidden": "true" }, segs), stage, h("div", { class: "row" }, next, back)];
  },

  code: editorView, debug: editorView,

  // From memory, in five small steps: read, order, gaps, with notes, alone.
  memory(ex, finish) {
    const key = ex.id + "~step", box = h("div", { class: "stage" });
    const table = () => h("div", { class: "lines" }, ex.rows.filter(r => r.code.trim()).map(r => h("div", { class: "ln" }, h("pre", {}, code(r.code)), h("span", {}, r.note === "=" ? "" : inline(r.note)))));
    const text = ex.rows.map(r => r.code).filter(l => l.trim());
    const peek = () => {
      const out = h("div"); let t;
      return h("div", {}, h("button", { class: "btn", type: "button", onclick() { clearTimeout(t); out.replaceChildren(table()); t = setTimeout(() => out.replaceChildren(), 10000); } }, "Peek for 10 seconds"), out);
    };
    const quick = make => { const msg = live(); return h("div", { class: "stage" }, make(() => done(), t => msg.replaceChildren(h("p", { class: "hint" }, t))), msg); };
    const steps = [
      ["Read", "Read every line and its reason. You do not have to remember anything yet.", () => h("div", { class: "stage" }, table(), h("div", { class: "row" }, h("button", { class: "btn main", type: "button", onclick: () => done() }, "I have read it")))],
      ["Order", "Build the same program. Which line comes next?", () => quick((g, n) => askLines({ lines: text }, g, n))],
      ["Gaps", "Put the missing words back.", () => quick((g, n) => askGaps({ pieces: hide(text.join("\n"), ex.hide.split(/\s+/)), extra: [] }, g, n))],
      ["With notes", "The reasons are still there as comments. Write the code line under each comment, then run the checks.", () => h("div", { class: "stage" }, peek(), ...editorView({ ...ex, id: ex.id + "~notes", hints: null,
        starter: ex.rows.map(r => r.note === "=" ? r.code : r.code.match(/^ */)[0] + "# " + r.note.replace(/`/g, "")).join("\n") }, () => done()).filter(Boolean))],
      ["Alone", "Now without notes. You may still peek. Take as many tries as you like.", () => h("div", { class: "stage" }, peek(), ...editorView(ex, finish).filter(Boolean))],
    ];
    let reached = Math.min(steps.length - 1, Number(store.code(key)) || 0), at = reached;
    const tabs = steps.map(([name], i) => h("button", { class: "tab", type: "button", onclick() { at = i; show(); } }, `${i + 1}. ${name}`));
    const bar = h("div", { class: "tabs", role: "group", "aria-label": "Steps" }, tabs);
    function done() {
      reached = Math.max(reached, at + 1); store.setCode(key, String(reached));
      box.querySelector(".go")?.remove(); mark();
      if (at === 0) { at = 1; return show(); }
      const go = h("div", { class: "go res good" }, h("h2", {}, "Right"), h("button", { class: "btn main", type: "button", onclick() { at++; show(); } }, "Next step: " + steps[at + 1][0]));
      box.append(go); go.scrollIntoView({ block: "nearest" });
    }
    function mark() { tabs.forEach((t, i) => { t.setAttribute("aria-current", i === at ? "step" : "false"); t.classList.toggle("did", i < reached); }); }
    function show() { mark(); box.replaceChildren(h("p", { class: "todo" }, steps[at][1]), steps[at][2]()); bar.scrollIntoView({ block: "nearest" }); }
    show();
    return [bar, box];
  },
};

// Three small questions. good() is called when the answer is right, no(text) after a wrong try.
function askChoice(c, good, no) {
  const opts = shuffle(c.options).map(o => h("button", { class: "opt", type: "button", "data-t": o, onclick(e) {
    if (o === c.right) { opts.forEach(b => { b.disabled = true; }); e.currentTarget.classList.add("right"); good(); }
    else { e.currentTarget.classList.add("wrong"); e.currentTarget.disabled = true; no("Not this one. Look at the example again and try another answer."); }
  } }, inline(o)));
  return h("div", { class: "opts" }, opts);
}
function askGaps(c, good, no) {
  const holes = [], marks = []; let src = "";
  for (const p of c.pieces) {
    if (p.text !== undefined) { src += p.text; continue; }
    const el = h("span", { class: "hole" }); holes.push({ el, a: p.answers });
    marks.push({ from: src.length, to: src.length + p.answers[0].length, el }); src += p.answers[0];
  }
  const text = h("pre", { class: "gap" }, code(src, marks));
  const now = () => { holes.forEach(x => x.el.classList.remove("now")); const x = holes.find(x => !x.el.matches(".ok")); x?.el.classList.add("now"); return x; };
  const bank = h("div", { class: "bank" }, shuffle([...holes.map(x => x.a[0]), ...c.extra]).map(t => h("button", { class: "piece", type: "button", "data-t": t, onclick(e) {
    const x = now(); if (!x) return;
    if (!x.a.includes(t)) return no("That piece does not fit in the marked gap. Try another one.");
    e.currentTarget.remove(); x.el.append(h("span", { class: "piece" }, code(t))); x.el.classList.add("ok"); no("");
    if (!now()) { bank.remove(); good(); }
  } }, code(t))));
  now();
  return h("div", { class: "stage" }, text, bank);
}
function askLines(c, good, no) {
  const out = h("pre", { class: "built" }), pick = h("div", { class: "pick" });
  let i = 0;
  const draw = () => {
    if (i === c.lines.length) { pick.remove(); return good(); }
    const left = [...new Set(c.lines.slice(i + 1).filter(l => l !== c.lines[i]))].slice(0, 3);
    pick.replaceChildren(...shuffle([c.lines[i], ...left]).map(l => h("button", { class: "piece", type: "button", "data-t": l, onclick() {
      if (l !== c.lines[i]) return no("In this program that line comes later. What has to happen first?");
      no(""); out.append(h("div", {}, code(l))); i++; draw();
      out.scrollTop = out.scrollHeight;
    } }, code(l.trim()))));
  };
  draw();
  return h("div", { class: "stage" }, out, pick);
}
// Turns the first place of every word in the list into a gap.
function hide(src, words) {
  const body = src.replace(/^ *(def |class |#).*$/gm, l => " ".repeat(l.length));   // prefer the lines that do the work
  const spots = words.map(w => { const re = new RegExp(`(?<![\\w])${w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\w])`), m = body.match(re) || src.match(re); if (!m) throw new Error("not in the code: " + w); return { at: m.index, w }; }).sort((a, b) => a.at - b.at);
  const out = []; let pos = 0;
  for (const s of spots) { out.push({ text: src.slice(pos, s.at) }, { answers: [s.w] }); pos = s.at + s.w.length; }
  return [...out, { text: src.slice(pos) }];
}

function chart(ref, now, name) {
  const W = 620, H = 260, L = 44, R = 14, T = 14, B = 34, n = ref.length;
  const all = now ? [...ref, ...now] : ref, peak = Math.max(1, ...all), step = peak > 4 ? 5 : .5, top = Math.min(20, Math.ceil(peak / step) * step);
  const x = i => L + i / (n - 1) * (W - L - R), y = v => T + (1 - Math.min(v, top * 1.02) / top) * (H - T - B);
  const path = c => c.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join("");
  const s = (tag, a, t) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in a) e.setAttribute(k, a[k]); if (t) e.textContent = t; return e; };
  const g = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": `Training loss per epoch. Correct program ends at ${ref.at(-1).toFixed(2)}${now ? `, ${name} ends at ${now.at(-1).toFixed(2)}` : ""}.` });
  for (let v = 0; v <= top + 1e-9; v += step) g.append(s("line", { class: "g", x1: L, x2: W - R, y1: y(v), y2: y(v) }), s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(step < 1 ? 1 : 0)));
  g.append(s("text", { x: L, y: H - 10 }, "epoch 1"), s("text", { x: W - R, y: H - 10, "text-anchor": "end" }, "epoch " + n));
  g.append(s("path", { class: "ref", d: path(ref) })); if (now) g.append(s("path", { class: "now", d: path(now) }));
  const over = now && Math.max(...now) > top;
  return h("div", {}, h("p", {}, "Training loss. ", now ? h("span", { style: "color:var(--train);font-weight:600" }, "Solid: with the bug") : "", now ? ` (ends at ${now.at(-1).toFixed(2)}). ` : "", `Dashed: correct program (ends at ${ref.at(-1).toFixed(2)}).`, over ? " Values above the chart are cut off." : ""), g);
}

function editorView(ex, finish) {
  warmUp();
  const msg = live(), after = h("div"), hints = h("div", { style: "display:grid;gap:8px" });
  const saved = store.done(ex.id)?.again ? null : store.code(ex.id), { EditorView: V } = CM;
  const mark = CM.StateEffect.define();
  const bad = CM.StateField.define({ create: () => CM.Decoration.none, provide: f => V.decorations.from(f), update(d, tr) {
    if (tr.docChanged) d = CM.Decoration.none;
    for (const e of tr.effects) if (e.is(mark)) d = e.value && e.value <= tr.state.doc.lines ? CM.Decoration.set([CM.Decoration.line({ class: "badline" }).range(tr.state.doc.line(e.value).from)]) : CM.Decoration.none;
    return d;
  } });
  let timer;
  const doc = t => ({ changes: { from: 0, to: view.state.doc.length, insert: t } });
  const box = h("div", { class: "editor" });
  const view = new V({ parent: box, doc: saved ?? ((ex.starter || "") + "\n"), extensions: [
    CM.lineNumbers(), CM.highlightActiveLine(), CM.highlightActiveLineGutter(), CM.drawSelection(), CM.history(), CM.indentOnInput(), CM.bracketMatching(),
    CM.python(), CM.indentUnit.of("    "), CM.EditorState.tabSize.of(4), CM.syntaxHighlighting(CM.classHighlighter), bad,
    CM.keymap.of([{ key: "Mod-Enter", run: () => (go(), true) }, CM.indentWithTab, ...CM.defaultKeymap, ...CM.historyKeymap]),
    V.contentAttributes.of({ "aria-label": "Python editor", spellcheck: "false", autocapitalize: "off" }),
    V.updateListener.of(u => { if (u.docChanged) { clearTimeout(timer); timer = setTimeout(() => store.setCode(ex.id, view.state.doc.toString()), 300); } }),
  ] });
  let helped = false, hintAt = 0, tries = 0, solved = false;
  const run = h("button", { class: "btn main", onclick: () => go() }, "Run the checks");
  async function go() {
    if (run.disabled) return;
    run.disabled = true; tries++;
    const slow = setTimeout(() => say(msg, h("p", {}, "Starting Python in your browser. The first time takes a few seconds…")), 500);
    let r;
    try { r = await runPython(ex.given, view.state.doc.toString(), ex.tests); }
    catch (e) { r = { error: "Python could not start: " + (e.message || e) + ". Check your connection and press Run again.", results: [], out: "" }; }
    clearTimeout(slow); run.disabled = false;
    view.dispatch({ effects: mark.of(r.line || 0) });
    const good = r.results.filter(x => x.ok).length;
    if (!r.ok || !solved) say(msg, h("div", { class: "res" + (r.ok ? " good" : "") },
      h("h2", {}, r.error ? "Your code stopped with an error" : `${good} of ${plural(r.results.length, "check")} passed`),
      r.error && h("pre", { class: "out err" }, (r.line ? `Line ${r.line}\n` : "") + r.error),
      h("ul", { class: "checks" }, r.results.map(x => h("li", { class: x.ok ? "y" : "n" }, x.name, x.hint && h("small", {}, x.hint)))),
      r.out && h("div", {}, h("h3", {}, "Printed output"), h("pre", { class: "out" }, r.out))));
    if (r.ok && !solved) { solved = true; ex.type === "debug" ? after.append(explain(ex, () => finish(helped))) : finish(helped); }
    if (!r.ok && tries >= 2) sol.hidden = false;
  }
  const reset = h("button", { class: "plain", onclick() { view.dispatch(doc((ex.starter || "") + "\n")); store.setCode(ex.id, null); clearTimeout(timer); setTimeout(() => store.setCode(ex.id, null), 350); msg.replaceChildren(); } }, "Start again");
  const tips = ex.hints || (ex.bugList && ex.bugList.map(b => b.what));
  const hint = tips && h("button", { class: "btn", onclick() { hints.append(h("div", { class: "hint" }, inline(tips[hintAt++]))); hint.textContent = "Next hint"; if (hintAt >= tips.length) hint.remove(); } }, "Hint");
  const sol = h("button", { class: "plain", hidden: true, onclick() {
    helped = true; sol.remove();
    hints.append(h("div", { class: "given" }, h("p", {}, "One correct version. Read it, close it, then write it yourself. The exercise will come back in your review list."), h("details", { open: true }, h("summary", {}, "Solution"), h("pre", {}, code(ex.solution)))));
  } }, "Show the solution");
  const easy = ex.type === "code" && h("details", { class: "easy" }, h("summary", {}, "Too fast? Build it line by line first"));
  easy && easy.addEventListener("toggle", () => {
    const note = live();
    easy.append(askLines({ lines: ex.solution.split("\n").filter(l => l.trim()) }, () => note.replaceChildren(h("p", {}, h("strong", {}, "That is the whole program. "), "Now write it yourself in the editor.")), t => note.replaceChildren(h("p", { class: "hint" }, t))), note);
  }, { once: true });
  const given = ex.given && h("details", { class: "given", open: ex.given.split("\n").length < 9 }, h("summary", {}, "Already in memory (you do not need to write this)"), h("pre", {}, code(ex.given)));
  return [given, easy, box, h("div", { class: "row" }, run, hint, h("span", { class: "push" }), sol, reset), hints, msg, after];
}

function explain(ex, done) {
  const n = ex.bugList.length, note = store.notes(ex.id);
  const parts = [["what", "What is wrong?", "which line"], ["effect", "What is the effect?", "gradients, then weights, then the result"], ["fix", "How do you fix it?", ""]];
  const model = h("div");
  const b = h("button", { class: "btn main", style: "margin-top:14px", onclick() {
    b.remove();
    model.append(h("div", { class: "model" }, h("h3", {}, "Compare with this answer"), ex.bugList.map((x, i) => h("div", {}, n > 1 && h("p", {}, h("strong", {}, `Mistake ${i + 1}`)),
      parts.map(([k]) => h("p", {}, h("strong", {}, k[0].toUpperCase() + k.slice(1) + ": "), inline(x[k]))))), h("p", {}, "Did your effect go all the way to the result, for example the loss, the score or the wrong model being chosen?")));
    done();
  } }, "Compare my answer");
  return h("div", { class: "res explain" }, h("h2", {}, "Now explain it, as in the exam"), h("p", {}, n > 1 ? `There were ${n} mistakes. Write about each of them.` : "One or two sentences for each part."),
    parts.map(([k, t, s]) => { const ta = h("textarea", { oninput: e => store.setNote(ex.id, k, e.target.value) }); ta.value = note[k] || ""; return h("label", {}, t, " ", s && h("span", {}, s), ta); }), b, model);
}
