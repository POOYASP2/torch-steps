"""Beginner check: every name that a solution uses must appear earlier, in a lesson or in the text of an exercise.
usage: python tests/check_taught.py"""
import ast, json, pathlib, re, subprocess, builtins
root = pathlib.Path(__file__).parent.parent
units = json.loads(subprocess.run(["node", str(root / "tests/dump.mjs")], capture_output=True, text=True, check=True).stdout)
known, extra, bad = set("range print len int float".split()), set(), 0
words = lambda t: set(re.findall(r"[A-Za-z_]\w*", t or ""))
def used(src):
    """library names, methods and keyword arguments, without the names that the code defines itself"""
    try: tree = ast.parse(src)
    except SyntaxError: return set()
    own = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args}
    own |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    own |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and n.attr != "requires_grad"}
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute): out.add(n.attr)
        if isinstance(n, ast.Name): out.add(n.id)
        if isinstance(n, ast.keyword) and n.arg: out.add(n.arg)
    return out - own
def text(e): return " ".join(str(e.get(k, "")) for k in ("learn", "task", "steps", "given", "quiz", "diagram", "options"))
for e in (e for u in units for e in u["exercises"]):
    here = words(text(e))
    src = e.get("solution") or ("".join(p.get("text", "") or p["answers"][0] for p in e["pieces"]) if e["type"] == "blanks" else "")
    new = used(src) - known - here - (extra if e.get("optional") else set())
    # what the starter already shows does not have to be written
    new -= words(e.get("starter", "")) if e["type"] == "code" else set()
    if new: bad += 1; print(f"{e['id']}{' (extra)' if e.get('optional') else ''}: never shown before: {', '.join(sorted(new))}")
    (extra if e.get("optional") else known).update(here | words(src))
print(f"{bad} exercises use something that was not shown before")
raise SystemExit(bad > 0)
