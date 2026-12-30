import { pythonLanguage, highlightCode, classHighlighter } from "../vendor/codemirror.js";
export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat().filter(k => k != null && k !== false));
  return el;
}
// Python source to coloured spans. marks: [{from, to, el}] are places where an element replaces the text.
export function code(src, marks = []) {
  const cls = new Array(src.length).fill("");
  let at = 0;
  highlightCode(src, pythonLanguage.parser.parse(src), classHighlighter,
    (t, c) => { for (let i = 0; i < t.length; i++) cls[at + i] = c; at += t.length; }, () => { at++; });
  for (const m of src.matchAll(/([A-Za-z_]\w*)(?=\()/g))
    for (let i = m.index; i < m.index + m[1].length; i++) if (!/keyword|comment|string|className/.test(cls[i])) cls[i] = "fn";
  const out = document.createDocumentFragment();
  const put = (a, b) => {
    for (let i = a; i < b;) {
      let j = i; while (j < b && cls[j] === cls[i]) j++;
      const t = src.slice(i, j); out.append(cls[i] ? h("span", { class: cls[i] }, t) : t); i = j;
    }
  };
  let pos = 0;
  for (const m of marks) { put(pos, m.from); out.append(m.el); pos = m.to; }
  put(pos, src.length);
  return out;
}
export function inline(s) {
  const out = document.createDocumentFragment();
  for (const p of s.split(/(`[^`]+`|\*\*.+?\*\*)/)) {
    if (/^`.+`$/.test(p)) out.append(h("code", {}, code(p.slice(1, -1))));
    else if (/^\*\*.+\*\*$/.test(p)) out.append(h("strong", {}, inline(p.slice(2, -2))));
    else out.append(p);
  }
  return out;
}
// The small part of Markdown that the exercise files use.
export function md(text) {
  const box = h("div", { class: "md" }), L = text.split("\n");
  for (let i = 0; i < L.length;) {
    const l = L[i];
    if (!l.trim()) { i++; continue; }
    if (l.startsWith("```")) {
      const a = ++i; while (i < L.length && !L[i].startsWith("```")) i++;
      box.append(h("pre", {}, code(L.slice(a, i++).join("\n"))));
    } else if (l.startsWith("|")) {
      const rows = []; while (i < L.length && L[i].startsWith("|")) rows.push(L[i++].slice(1, -1).split("|").map(c => c.trim()));
      box.append(h("table", {}, h("thead", {}, h("tr", {}, rows[0].map(c => h("th", {}, inline(c))))),
        h("tbody", {}, rows.slice(2).map(r => h("tr", {}, r.map(c => h("td", {}, inline(c))))))));
    } else if (/^(- |\d+\. )/.test(l)) {
      const list = h(l[0] === "-" ? "ul" : "ol");
      while (i < L.length && /^(- |\d+\. )/.test(L[i])) list.append(h("li", {}, inline(L[i++].replace(/^(- |\d+\. )/, ""))));
      box.append(list);
    } else {
      const a = i; while (i < L.length && L[i].trim() && !/^(```|\||- |\d+\. )/.test(L[i])) i++;
      box.append(h("p", {}, inline(L.slice(a, i).join(" "))));
    }
  }
  return box;
}
