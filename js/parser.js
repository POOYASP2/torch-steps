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
