"""Runs every exercise: the solution must pass and the starter must fail, with the mini library or with real PyTorch.
usage: python check_content.py [mini|real] [unit ...]"""
import re, sys, json, subprocess, pathlib, time
root = pathlib.Path(__file__).parent.parent
which, only = (sys.argv[1] if len(sys.argv) > 1 else "mini"), sys.argv[2:]
sys.path.insert(0, str(root / "py"))
if which == "mini":
    import minitorch
else:
    import torch.jit
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda x, *a, **k: x
    import torch_geometric.nn, torch_geometric.data
import harness
units = json.loads(subprocess.run(["node", str(root / "tests/dump.mjs")], capture_output=True, text=True, check=True).stdout)
bad = n = 0
ids, total = set(), 0
for u in units:
    mins = sum(e["min"] for e in u["exercises"]); total += mins
    print(f"{u['unit']:12} {len(u['exercises']):3} exercises {mins:4} min  " + " ".join(e["type"] for e in u["exercises"]))
    for e in u["exercises"]:
        if only and u["unit"] not in only: continue
        problems = []
        if e["id"] in ids: problems.append("duplicate id")
        ids.add(e["id"])
        for k in ("title", "steps", "block") if e["type"] == "lesson" else ("title", "learn", "task", "block", "type"):
            if not e.get(k): problems.append("missing " + k)
        if e["type"] in ("code", "debug", "memory"):
            n += 1; t = time.time()
            r = json.loads(harness.run(e.get("given", ""), e["solution"], e["tests"]))
            if time.time() - t > 4: problems.append(f"slow {time.time()-t:.1f}s")
            if not r["ok"]: problems.append("solution fails: " + str(r["error"]) + str([x for x in r["results"] if not x["ok"]]))
            s = json.loads(harness.run(e.get("given", ""), e.get("starter", ""), e["tests"]))
            if s["ok"]: problems.append("starter already passes")
            if e["type"] == "debug" and s["error"]: problems.append("buggy starter does not load: " + s["error"])
            if e["type"] == "debug" and not e.get("bugList"): problems.append("no bugs section")
            if "-v" in sys.argv: print("   ", e["id"], [(x["name"], x["ok"]) for x in s["results"]])
            if e["type"] == "memory":
                words = e.get("hide", "").split()
                if not e.get("rows") or not words: problems.append("memory needs notes and hide")
                for w in words:
                    if not re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", e["solution"]): problems.append("hide: not in the solution: " + w)
        elif e["type"] == "lesson":
            for c in e["cards"]:
                k = c.get("kind")
                if k and not c["why"]: problems.append(c["title"] + ": no reason")
                if k == "choice" and (not c.get("right") or len(set(c["options"])) < 2 or len(set(c["options"])) != len(c["options"])): problems.append(c["title"] + ": options")
                if k == "gaps" and not any("answers" in p for p in c["pieces"]): problems.append(c["title"] + ": no gap")
                if not k and not c["text"]: problems.append(c["title"] + ": empty")
            if not any(c.get("kind") for c in e["cards"]): problems.append("lesson without a question")
        elif e["type"] == "lab":
            for o in e["optionList"]:
                r = json.loads(harness.run(e["given"], f"plot(x=experiment({o['key']!r}))", "check('ran', True)"))
                if not r["ok"]: problems.append(o["key"] + str(r["error"]))
                else:
                    c = r["plots"][0]["x"]; print("    lab", o["key"], [round(v, 3) for v in c[::max(1, len(c)//6)] + c[-1:]])
        elif e["type"] == "blanks" and "run" in e:
            code = "".join(p.get("text", "") or p["answers"][0] for p in e["pieces"])
            r = json.loads(harness.run(e["run"], code, "check('ran', True)")); n += 1
            if not r["ok"]: problems.append("blanks code fails: " + str(r["error"]))
        if problems: bad += 1; print("  PROBLEM", e["id"], *problems, sep="\n     ")
print(f"total {total} min, {len(ids)} exercises, {n} programs run with {which}, {bad} with problems"); sys.exit(bad > 0)
