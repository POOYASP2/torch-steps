"""Checks the mini library against real PyTorch / PyG / scikit-learn: same weights in, same outputs and gradients out."""
import sys, pathlib
import numpy as np
import torch as T, torch.nn as Tn
import torch.jit
T.jit.script = getattr(T.jit, "script", lambda x, *a, **k: x)
import torch_geometric.nn as Tg
import sklearn.svm, sklearn.metrics as Tm, sklearn.cluster
real_svm, real_f1, real_auc, real_db = sklearn.svm.OneClassSVM, Tm.f1_score, Tm.roc_auc_score, sklearn.cluster.DBSCAN
real_opt = T.optim
src = (pathlib.Path(__file__).parent.parent / "py/minitorch.py").read_text().replace("\n_install()\n", "\n")
import types
M = types.ModuleType("mini"); exec(src, M.__dict__)
rng = np.random.default_rng(1)
ok = True

def same(name, a, b, tol=2e-4):
    global ok
    a, b = np.asarray(a, float), np.asarray(b, float)
    good = a.shape == b.shape and np.allclose(a, b, atol=tol, rtol=tol)
    ok &= good
    print("ok  " if good else "FAIL", name, "" if good else (a.shape, b.shape, np.abs(a - b).max() if a.shape == b.shape else ""))

def layer(name, real, mini, *xs, pick=lambda o: o):
    sd = real.state_dict()
    def key(k): return k
    mini.load_state_dict({k: M.Tensor(sd[key(k)].numpy()) for k in mini.state_dict()})
    rx = [T.tensor(x) for x in xs]; mx = [M.tensor(x) for x in xs]
    if rx[0].is_floating_point(): rx[0].requires_grad_(); mx[0].requires_grad_()
    ro, mo = pick(real(*rx)), pick(mini(*mx))
    same(name + " forward", ro.detach(), mo.detach())
    (ro ** 3).sum().backward(); (mo ** 3).sum().backward()
    for (k, p), (_, q) in zip(sorted(real.named_parameters()), sorted(mini.named_parameters())):
        same(f"{name} grad {k}", p.grad, q.grad, 1e-2)
    if rx[0].requires_grad: same(name + " grad input", rx[0].grad, mx[0].grad, 1e-2)

f = lambda *s: rng.normal(size=s).astype(np.float32)
layer("Linear", Tn.Linear(4, 3), M.Linear(4, 3), f(5, 4))
layer("LayerNorm", Tn.LayerNorm(4), M.LayerNorm(4), f(5, 3, 4))
layer("Embedding", Tn.Embedding(7, 3), M.Embedding(7, 3), np.array([[1, 2], [6, 1]]))
layer("Conv2d", Tn.Conv2d(2, 3, 3, stride=2, padding=1), M.Conv2d(2, 3, 3, stride=2, padding=1), f(2, 2, 7, 8))
layer("Conv2d b", Tn.Conv2d(1, 2, 3, padding=1), M.Conv2d(1, 2, 3, padding=1), f(2, 1, 6, 6))
for bi in (False, True):
    for i in (0, 1):
        layer(f"RNN bi={bi} out{i}", Tn.RNN(3, 4, 2, batch_first=True, bidirectional=bi), M.RNN(3, 4, 2, batch_first=True, bidirectional=bi), f(2, 5, 3), pick=lambda o: o[0] if i == 0 else o[1] * 1)
layer("LSTM", Tn.LSTM(3, 4, batch_first=True), M.LSTM(3, 4, batch_first=True), f(2, 5, 3), pick=lambda o: o[1][0])
bn, mbn = Tn.BatchNorm1d(4), M.BatchNorm1d(4)
layer("BatchNorm1d", bn, mbn, f(6, 4)); same("BatchNorm running var", bn.running_var, mbn.running_var)
bn.eval(); mbn.eval(); x = f(3, 4); same("BatchNorm eval", bn(T.tensor(x)).detach(), mbn(M.tensor(x)).detach())
same("MaxPool", Tn.MaxPool2d(2)(T.tensor(x6 := f(2, 3, 5, 6))), M.MaxPool2d(2)(M.tensor(x6)))
g, mg = Tg.GCNConv(3, 2), M.GCNConv(3, 2)
E = np.array([[0, 1, 1, 2, 3], [1, 0, 2, 1, 2]]); layer("GCNConv", g, mg, f(4, 3), E)
s, ms = Tg.SAGEConv(3, 2), M.SAGEConv(3, 2); layer("SAGEConv", s, ms, f(4, 3), E)
b = np.array([0, 0, 1, 1]); x = f(4, 3); same("mean pool", Tg.global_mean_pool(T.tensor(x), T.tensor(b)), M.global_mean_pool(M.tensor(x), M.tensor(b)))
lo, y, w = f(6, 3), np.array([0, 1, 2, 2, -100, 1]), np.array([1, 2, 5], np.float32)
same("CE weight+ignore", Tn.CrossEntropyLoss(T.tensor(w))(T.tensor(lo), T.tensor(y)), M.CrossEntropyLoss(M.tensor(w))(M.tensor(lo), M.tensor(y)).item())
z, t = f(6, 1), (f(6, 1) > 0).astype(np.float32)
same("BCEWithLogits", Tn.BCEWithLogitsLoss(pos_weight=T.tensor([3.]))(T.tensor(z), T.tensor(t)), M.BCEWithLogitsLoss(pos_weight=M.tensor([3.]))(M.tensor(z), M.tensor(t)).item())
for name, kw in (("SGD", dict(lr=.1, momentum=.9, weight_decay=.01)), ("Adam", dict(lr=.1, weight_decay=.01)), ("AdamW", dict(lr=.1, weight_decay=.1))):
    a, c = Tn.Linear(3, 2), M.Linear(3, 2); c.load_state_dict({k: M.Tensor(v.numpy().copy()) for k, v in a.state_dict().items()})
    oa, oc = getattr(real_opt, name)(a.parameters(), **kw), getattr(M, name)(c.parameters(), **kw); xx = f(5, 3)
    for _ in range(5):
        for m, o, tt in ((a, oa, T), (c, oc, M)):
            o.zero_grad(); (m(tt.tensor(xx)) ** 2).mean().backward(); o.step()
    same(name, a.weight.detach(), c.weight.detach())
yt, yp = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
for av in ("macro", "micro", "weighted", None): same(f"f1 {av}", real_f1(yt, yp, average=av), M.f1_score(yt, yp, average=av))
same("auc", real_auc(yt == 1, yp), M.roc_auc_score((yt == 1).astype(int), yp))
X = rng.normal(size=(150, 2)); Q = rng.normal(size=(40, 2)) * 2
for nu in (.05, .3): same(f"OneClassSVM nu={nu}", real_svm(nu=nu, tol=1e-7).fit(X).decision_function(Q), M.OneClassSVM(nu=nu).fit(X).decision_function(Q), 3e-2)
same("DBSCAN", real_db(eps=.3, min_samples=5).fit_predict(X), M.DBSCAN(eps=.3, min_samples=5).fit_predict(X))
print("ALL OK" if ok else "PROBLEMS"); sys.exit(not ok)
