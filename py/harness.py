"""Runs one exercise: the learner's code, then its checks. Works with the mini library and with real PyTorch."""
import sys, io, json, copy, traceback, contextlib
import numpy as np
import torch
import torch.nn as nn


def _text(e):
    return f"{type(e).__name__}: {e}"


class ProbeNet(nn.Module):
    """A small classifier that remembers how it was called. Column 2 of the input says 0 = training data, 1 = validation data."""
    def __init__(self, log):
        super().__init__()
        self.fc = nn.Linear(3, 2)
        self.drop = nn.Dropout(0.5)
        self.log = log

    def __deepcopy__(self, memo):
        new = ProbeNet(self.log)
        new.load_state_dict({k: v.clone() for k, v in self.state_dict().items()})
        new.train(self.training)
        return new

    def forward(self, x):
        self.log.append(("forward", "val" if float(x[0, 2]) else "train", bool(self.training), torch.is_grad_enabled()))
        return self.fc(x)


class SpySGD(torch.optim.SGD):
    def __init__(self, params, log, lr):
        super().__init__(params, lr=lr)
        self.log = log

    def zero_grad(self, *a, **k):
        self.log.append(("zero_grad",))
        super().zero_grad()

    def step(self, *a, **k):
        has = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for g in self.param_groups for p in g["params"])
        self.log.append(("step", has))
        super().step()


class Spy:
    """A tiny problem with a model, optimizer, loss and two loaders whose use is recorded."""
    def __init__(self, n=10, batch=4, lr=0.1):
        from torch.utils.data import TensorDataset, DataLoader
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        self.log = []

        def data(n, tag):
            X = np.concatenate([rng.normal(size=(n, 2)), np.full((n, 1), tag)], 1).astype(np.float32)
            y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
            return torch.tensor(X), torch.tensor(y)
        self.X, self.y = data(n, 0.0)
        self.Xv, self.yv = data(n - 3, 1.0)
        self.train_loader = DataLoader(TensorDataset(self.X, self.y), batch_size=batch)
        self.val_loader = DataLoader(TensorDataset(self.Xv, self.yv), batch_size=batch)
        self.model = ProbeNet(self.log)
        self.start = self.weights()
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
        self.optimizer = SpySGD(self.model.parameters(), self.log, lr)

    def weights(self):
        return self.model.fc.weight.detach().numpy().copy()

    def reference(self, epochs=1):
        """Weights and mean losses that a correct loop produces from the same start."""
        m = nn.Linear(3, 2)
        m.load_state_dict({"weight": torch.tensor(self.start), "bias": self.bias0})
        opt = torch.optim.SGD(m.parameters(), lr=self.lr)
        hist = []
        for _ in range(epochs):
            tot = 0
            for X, y in self.train_loader:
                opt.zero_grad()
                l = self.criterion(m(X), y)
                l.backward()
                opt.step()
                tot += l.item() * len(X)
            with torch.no_grad():
                hist.append((tot / len(self.X), self.criterion(m(self.Xv), self.yv).item()))
        return m.weight.detach().numpy(), hist

    @property
    def bias0(self):
        if not hasattr(self, "_b"):
            self._b = self.model.fc.bias.detach().clone()
        return self._b

    def ready(self):
        self.bias0
        return self

    def forwards(self, data=None):
        return [e for e in self.log if e[0] == "forward" and data in (None, e[1])]

    def steps(self):
        return [e for e in self.log if e[0] == "step"]


def near(a, b, tol=1e-3):
    f = lambda v: np.asarray(v.detach() if hasattr(v, "detach") else v, dtype=float)
    a, b = f(a), f(b)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=tol, rtol=tol))


def run(given, code, tests):
    results, plots = [], []
    ns = {"__name__": "exercise"}
    out = io.StringIO()
    error = line = None

    def check(name, cond, hint=""):
        if results and results[-1].get("stop"):
            return
        try:
            ok, msg = bool(cond() if callable(cond) else cond), hint
        except Exception as e:
            ok, msg = False, _text(e) + (("\n" + hint) if hint else "")
        results.append({"name": name, "ok": ok, "hint": "" if ok else msg})

    def plot(**curves):
        plots.append({k: [float(v) for v in c] for k, c in curves.items()})
    tools = {"check": check, "Spy": lambda **k: Spy(**k).ready(), "near": near, "np": np, "torch": torch, "nn": nn, "copy": copy}
    with contextlib.redirect_stdout(out), np.errstate(all="ignore"):
        try:
            torch.manual_seed(0)
            ns["plot"] = plot
            exec(compile(given, "<given>", "exec"), ns)
            exec(compile(code, "<your code>", "exec"), ns)
        except SyntaxError as e:
            error, line = _text(e), e.lineno if e.filename == "<your code>" else None
        except Exception as e:
            error = _text(e)
            for f in traceback.extract_tb(e.__traceback__):
                if f.filename == "<your code>":
                    line = f.lineno
        if error is None:
            scope = {**ns, **tools}
            try:
                torch.manual_seed(0)
                exec(compile(tests, "<checks>", "exec"), scope)
            except Exception as e:
                hint = _text(e)
                for f in traceback.extract_tb(e.__traceback__):
                    if f.filename == "<your code>":
                        line = f.lineno
                if isinstance(e, NameError):
                    hint += "\nKeep the names from the task: the checks look for them."
                results.append({"name": "Your code runs on the test data", "ok": False, "hint": hint})
    text = out.getvalue()
    return json.dumps({"out": text[:6000], "error": error, "line": line, "results": results, "plots": plots,
                       "ok": error is None and bool(results) and all(r["ok"] for r in results)})
