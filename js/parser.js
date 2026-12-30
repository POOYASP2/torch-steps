// Reads the exercise files in /content. The format is plain text, see README.md.
export function parseUnit(text) {
  const [head, ...parts] = text.replace(/\r/g, "").split(/^=== +/m);
  const unit = { ...fields(head), exercises: [] };
  for (const part of parts) {
    const nl = part.indexOf("\n");
    const id = part.slice(0, nl).trim();
    const [meta, ...secs] = part.slice(nl + 1).split(/^--- +/m);
    const ex = { id: unit.unit + "/" + id, unit: unit.unit, ...fields(meta) };
    ex.min = Number(ex.min);
    for (const s of secs) {
      const i = s.indexOf("\n");
      ex[s.slice(0, i).trim()] = s.slice(i + 1).replace(/^\n+|\s+$/g, "");
    }
    if (ex.diagram) ex.tree = tree(ex.diagram);
    if (ex.extra !== undefined) ex.extra = lines(ex.extra);
    if (ex.hints) ex.hints = lines(ex.hints);
    if (ex.quiz) ex.questions = quiz(ex.quiz);
    if (ex.bins) ex.binList = bins(ex.bins);
    if (ex.bugs) ex.bugList = lines(ex.bugs).map(l => { const [what, effect, fix] = l.split(" | "); return { what, effect, fix }; });
    if (ex.options) ex.optionList = lines(ex.options).map(l => { const [key, name, effect] = l.split(" | "); return { key, name, effect }; });
    if (ex.type === "blanks") ex.pieces = blanks(ex.code);
    if (ex.steps) ex.cards = cards(ex.steps);
    if (ex.notes) ex.rows = rows(ex.solution, lines(ex.notes));
    unit.exercises.push(ex);
  }
  return unit;
}
const lines = s => s.split("\n").filter(l => l.trim());
function fields(s) {
  const o = {};
  for (const l of lines(s)) { const i = l.indexOf(":"); o[l.slice(0, i).trim()] = l.slice(i + 1).trim(); }
  return o;
}
function quiz(s) {
  const out = [];
  for (const l of lines(s)) {
    if (l.startsWith("Q: ")) out.push({ q: l.slice(3), options: [], answer: 0, why: "" });
    else {
      const q = out[out.length - 1];
      if (l.startsWith("* ")) { q.answer = q.options.length; q.options.push(l.slice(2)); }
      else if (l.startsWith("- ")) q.options.push(l.slice(2));
      else if (l.startsWith("> ")) q.why = l.slice(2);
    }
  }
  return out;
}
function bins(s) {
  const out = [];
  for (const l of lines(s)) l.startsWith("- ") ? out[out.length - 1].items.push(l.slice(2)) : out.push({ name: l.trim(), items: [] });
  return out;
}
// "group X" opens a frame, "slot X || note" is a place to fill, "fixed X" is given. slot{k} = same k may swap.
function tree(s) {
  const root = { children: [] }, stack = [{ depth: -1, node: root }];
  for (const l of lines(s)) {
    const depth = l.search(/\S/), m = l.trim().match(/^(group|slot|fixed)(?:\{(\w+)\})? (.*)$/);
    const [text, note] = m[3].split(" || ");
    const node = { kind: m[1], swap: m[2], text, note, children: [] };
    while (stack[stack.length - 1].depth >= depth) stack.pop();
    stack[stack.length - 1].node.children.push(node);
    stack.push({ depth, node });
  }
  return root;
}
function blanks(code) {
  return code.split(/⟦|⟧/).map((t, i) => i % 2 ? { answers: t.split("|") } : { text: t });
}
// A lesson is a list of small cards. "@@ title" starts a card, then text. A card can end with one question:
// "?? question" with "* right" and "- wrong", "?_ task" with code and gaps ("+ wrong piece"), "?# task" with lines to put in order.
function cards(s) {
  return s.split(/^@@ +/m).slice(1).map(part => {
    const L = part.split("\n"), title = L.shift().trim(), at = L.findIndex(l => /^\?[?_#] /.test(l));
    if (at < 0) return { title, text: L.join("\n").trim() };
    const kind = { "?": "choice", _: "gaps", "#": "lines" }[L[at][1]], rest = L.slice(at + 1).filter(l => l.trim());
    const pick = (mark, list = rest) => list.filter(l => l.startsWith(mark)).map(l => l.slice(2));
    const c = { title, text: L.slice(0, at).join("\n").trim(), kind, ask: L[at].slice(3), why: pick("> ").join(" ") };
    if (kind === "choice") Object.assign(c, { right: pick("* ")[0], options: rest.filter(l => /^[*-] /.test(l)).map(l => l.slice(2)) });
    else {
      const src = rest.filter(l => !/^[>+] /.test(l));
      if (kind === "gaps") Object.assign(c, { pieces: blanks(src.join("\n")), extra: pick("+ ") }); else c.lines = src;
    }
    return c;
  });
}
// One note for every code line of a solution. "=" means: this line is always shown.
function rows(solution, notes) {
  let i = 0;
  const out = solution.split("\n").map(code => ({ code, note: code.trim() && !code.trim().startsWith("#") ? notes[i++] : "=" }));
  if (i !== notes.length) throw new Error(`${i} code lines but ${notes.length} notes: ${solution.slice(0, 60)}`);
  return out;
}
