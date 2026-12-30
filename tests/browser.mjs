// End-to-end check: solves every exercise in a real browser. usage: node tests/browser.mjs URL [shots-folder]
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
const require = createRequire(process.env.PW || import.meta.url);
const { chromium } = require("playwright-core");
const url = process.argv[2], shots = process.argv[3], only = process.argv[4];
const units = JSON.parse(execFileSync("node", [fileURLToPath(new URL("dump.mjs", import.meta.url))], { maxBuffer: 1e8 }));
const b = await chromium.launch({ executablePath: process.env.CHROME || "/usr/bin/google-chrome", args: ["--no-sandbox"] });
const page = await b.newPage({ viewport: { width: 1360, height: 850 } });
const errors = []; page.on("pageerror", e => errors.push(e.message)); page.on("console", m => m.type() === "error" && errors.push(m.text()));
page.on("requestfailed", r => r.failure()?.errorText.includes("ABORTED") || errors.push("failed " + r.url()));
await page.goto(url); await page.waitForSelector(".unit");
if (shots) await page.screenshot({ path: shots + "/home.png" });
let n = 0, bad = 0; const shotTypes = new Set();
const put = async (t, target, drag) => {
  const i = await page.evaluate(t => { const p = [...document.querySelectorAll(".bank .piece")].findIndex(x => x.dataset.t === t); return p; }, t);
  const p = page.locator(".bank .piece").nth(i);
  if (drag) { await p.dragTo(target); } else { await p.click(); await target.click({ position: { x: 5, y: 5 } }); }
};
const tap = (box, t) => page.locator(`${box} [data-t]`).evaluateAll((els, t) => { const e = els.find(x => x.dataset.t === t && !x.disabled); if (!e) throw new Error("no piece " + t); e.click(); }, t);
for (const e of units.flatMap(u => u.exercises)) {
  if (only && !e.id.match(only)) continue;
  try {
    if (["code", "debug", "memory"].includes(e.type))
      await page.evaluate(([id, c]) => { const k = "torch-steps-v1", s = JSON.parse(localStorage.getItem(k) || '{"done":{},"code":{},"notes":{}}'); s.code[id] = c; s.code[id + "~notes"] = c; localStorage.setItem(k, JSON.stringify(s)); }, [e.id, e.solution]);
    await page.goto(url + "#/" + e.id); await page.reload(); await page.waitForSelector(".read h1, .lesson h1");
    const shoot = shots && !shotTypes.has(e.type); shotTypes.add(e.type);
    if (shoot) await page.screenshot({ path: `${shots}/${e.type}-1.png` });
    const drag = n % 2 === 0;
    if (e.type === "order") { const want = []; (function w(x) { if (x.kind === "slot") want.push(x.text); x.children.forEach(w); })(e.tree); for (let i = 0; i < want.length; i++) await put(want[i], page.locator(".slot").nth(i), drag); await page.click("text=Check"); }
    if (e.type === "sort") { for (let i = 0; i < e.binList.length; i++) for (const t of e.binList[i].items) await put(t, page.locator(".bin").nth(i), drag); await page.click("text=Check"); }
    if (e.type === "quiz") for (let i = 0; i < e.questions.length; i++) await page.locator(".q").nth(i).locator(".opt").nth(e.questions[i].answer).click();
    if (e.type === "blanks") { const a = e.pieces.filter(p => p.answers).map(p => p.answers[0]); for (let i = 0; i < a.length; i++) e.mode === "drag" ? await put(a[i], page.locator(".hole").nth(i), drag) : await page.locator(".hole").nth(i).fill(a[i]); await page.locator(".btn.main", { hasText: "Check" }).click(); }
    if (e.type === "lab") for (const o of e.optionList) { await page.locator(".labs .btn", { hasText: o.name }).click(); await page.click("text=Run >> nth=-1"); await page.waitForSelector(".chart", { timeout: 20000 }); if (shoot && o.key === "nozero") await page.screenshot({ path: `${shots}/lab-2.png` }); }
    const lineByLine = async ls => { for (const l of ls) await tap(".pick", l); };
    const gaps = async ps => { for (const p of ps.filter(p => p.answers)) await tap(".bank", p.answers[0]); };
    if (e.type === "lesson") for (const [i, c] of e.cards.entries()) {
      if (c.kind === "choice") { const wrong = c.options.find(o => o !== c.right); await tap(".opts", wrong); if (!await page.locator(".card + .row .btn.main").isDisabled()) throw new Error("wrong answer accepted, card " + i); await tap(".opts", c.right); }
      if (c.kind === "gaps") await gaps(c.pieces);
      if (c.kind === "lines") await lineByLine(c.lines);
      if (shoot || i === 3 && n % 9 === 0) if (shots) await page.screenshot({ path: `${shots}/${e.id.replace("/", "-")}-${i}.png` });
      await page.locator(".card + .row .btn.main").click();
    }
    if (e.type === "memory") {
      const next = () => page.locator(".go .btn.main").click();
      await page.click("text=I have read it");
      await lineByLine(e.rows.map(r => r.code).filter(l => l.trim())); if (shoot) await page.screenshot({ path: `${shots}/memory-order.png` }); await next();
      if (shoot) await page.screenshot({ path: `${shots}/memory-gaps.png` });
      while (await page.locator(".hole:not(.ok)").count()) { const k = await page.locator(".hole:not(.ok)").count(); for (const w of e.hide.split(/\s+/)) { const p = page.locator(`.bank .piece[data-t="${w}"]`).first(); if (await p.count()) await p.click(); if (await page.locator(".hole:not(.ok)").count() < k) break; } }
      await next(); await page.click("button:text-is('Run the checks')"); await page.waitForSelector(".go", { timeout: 20000 }); await next();
    }
    if (["code", "debug", "memory"].includes(e.type)) { await page.click("button:text-is('Run the checks')"); if (e.type === "debug") await page.click("text=Compare my answer", { timeout: 20000 }); }
    await page.waitForSelector(".res.good h2:text-matches('Solved|All right|Lesson finished')", { timeout: 20000 });
    if (shoot) await page.screenshot({ path: `${shots}/${e.type}-2.png` });
    n++;
  } catch (x) { bad++; console.log("PROBLEM", e.id, x.message.split("\n")[0], (await page.locator(".res,.err").allInnerTexts()).join(" | ").slice(0, 400)); }
}
await page.goto(url + "#/"); await page.reload(); await page.waitForSelector(".unit");
if (shots) await page.screenshot({ path: shots + "/home-done.png", fullPage: true });
console.log(`${n} solved, ${bad} problems, ${await page.locator(".step.done").count()} marked done`, [...new Set(errors)]);
await b.close(); process.exit(bad || errors.length ? 1 : 0);
