"""A very small, educational re-implementation of the parts of PyTorch, PyTorch Geometric
and scikit-learn that the exercises use. It runs on NumPy, so it works inside the browser.
Names, shapes, defaults and the common error messages follow the real libraries."""
import sys, types, math, builtins
import numpy as np

_grad_on = True
_SMALL_INT = np.dtype(np.intp).itemsize == 4    # in the browser, NumPy integers have 32 bits; PyTorch uses 64
_rng = np.random.default_rng(0)


def manual_seed(s):
    global _rng
    _rng = np.random.default_rng(int(s))


class _DType:
    def __init__(self, name, np_type, is_fp):
        self.name, self.np, self.is_floating_point = name, np_type, is_fp

    def __repr__(self):
        return "torch." + self.name


float32 = _DType("float32", np.float32, True)
float64 = _DType("float64", np.float64, True)
int64 = _DType("int64", np.int64, False)
int32 = _DType("int32", np.int32, False)
bool_ = _DType("bool", np.bool_, False)
_BY_NP = {np.dtype(d.np): d for d in (float32, float64, int64, int32, bool_)}


class no_grad:
    def __enter__(self):
        global _grad_on
        self.prev, _grad_on = _grad_on, False

    def __exit__(self, *a):
        global _grad_on
        _grad_on = self.prev

    def __call__(self, fn):
        def wrapped(*a, **k):
            with no_grad():
                return fn(*a, **k)
        return wrapped


class set_grad_enabled(no_grad):
    def __init__(self, mode):
        global _grad_on
        self.prev, _grad_on = _grad_on, bool(mode)

    def __enter__(self):
        pass


def is_grad_enabled():
    return _grad_on


class Size(tuple):
    def __repr__(self):
        return "torch.Size(" + repr(list(self)) + ")"

    __str__ = __repr__

    def numel(self):
        return int(np.prod(self)) if self else 1


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def _arr(x):
    return x.data_ if isinstance(x, Tensor) else x


def _dims(args):
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(int(a) for a in args[0])
    return tuple(int(a) for a in args)


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False, _parents=(), _back=None):
        self.data_ = np.asarray(data)
        if _SMALL_INT and self.data_.dtype == np.int32:
            self.data_ = self.data_.astype(np.int64)
        self._req = requires_grad
        self.grad = None
        self._parents, self._back = _parents, _back

    # --- information
    @property
    def shape(self):
        return Size(self.data_.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    @property
    def ndim(self):
        return self.data_.ndim

    def dim(self):
        return self.data_.ndim

    @property
    def dtype(self):
        return _BY_NP[self.data_.dtype]

    @property
    def requires_grad(self):
        return self._req

    @requires_grad.setter
    def requires_grad(self, v):
        self._req = builtins.bool(v)

    def requires_grad_(self, v=True):
        self._req = v
        return self

    @property
    def data(self):
        return Tensor(self.data_)

    @data.setter
    def data(self, v):
        self.data_ = np.asarray(_arr(v))

    @property
    def device(self):
        return device("cpu")

    @property
    def grad_fn(self):
        return self._back

    @property
    def is_leaf(self):
        return self._back is None

    def numel(self):
        return int(self.data_.size)

    nelement = numel

    def __len__(self):
        if self.data_.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.data_.shape[0]

    def __repr__(self):
        a = self.data_
        if a.ndim == 0:
            v = a.item()
            body = f"{v:.4f}" if isinstance(v, float) else repr(v)
        elif a.dtype.kind == "f":
            whole = a.size and np.all(a == np.round(a)) and np.all(np.abs(a) < 1e6)
            f = (lambda v: f"{v:.0f}.") if whole else (lambda v: f"{v:.4f}")
            body = np.array2string(a, separator=", ", formatter={"float_kind": f}, threshold=60, prefix="tensor(")
        else:
            body = np.array2string(a, separator=", ", threshold=60, prefix="tensor(")
        extra = ", dtype=torch.float64" if a.dtype == np.float64 else ""
        if self._back is not None:
            extra += ", grad_fn=<Backward>"
        elif self._req:
            extra += ", requires_grad=True"
        return f"tensor({body}{extra})"

    def __format__(self, spec):
        return format(self.item(), spec) if spec and self.data_.size == 1 else repr(self)

    def item(self):
        if self.data_.size != 1:
            raise RuntimeError(f"a Tensor with {self.data_.size} elements cannot be converted to Scalar")
        return self.data_.reshape(-1)[0].item()

    def tolist(self):
        return self.data_.tolist()

    def numpy(self):
        if self._req:
            raise RuntimeError("Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.")
        return self.data_

    def __array__(self, dtype=None, copy=None):
        a = self.numpy()
        return a.astype(dtype) if dtype is not None else a

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __hash__(self):
        return id(self)

    def __bool__(self):
        if self.data_.size != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        return builtins.bool(self.data_.reshape(-1)[0])

    def __float__(self):
        return float(self.item())

    def __int__(self):
        return int(self.item())

    def __index__(self):
        return int(self.item())

    def detach(self):
        return Tensor(self.data_)

    def cpu(self):
        return self

    def cuda(self):
        return self

    def to(self, *a, **k):
        for v in list(a) + list(k.values()):
            if isinstance(v, _DType):
                return self._cast(v)
        return self

    def clone(self):
        return _make(self.data_.copy(), (self,), lambda g: (g,))

    def _cast(self, d):
        src = self.data_.dtype
        if src == np.dtype(d.np):
            return self
        out = self.data_.astype(d.np)
        if d.is_floating_point and src.kind == "f":
            return _make(out, (self,), lambda g: (g.astype(src),))
        return Tensor(out)

    def float(self):
        return self._cast(float32)

    def double(self):
        return self._cast(float64)

    def long(self):
        return self._cast(int64)

    def int(self):
        return self._cast(int32)

    def bool(self):
        return self._cast(bool_)

    # --- autograd
    def backward(self, gradient=None):
        if not self._req:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        if gradient is None and self.data_.size != 1:
            raise RuntimeError("grad can be implicitly created only for scalar outputs")
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            t, done = stack.pop()
            if done:
                order.append(t)
                continue
            if id(t) in seen:
                continue
            seen.add(id(t))
            stack.append((t, True))
            for p in t._parents:
                if p._req:
                    stack.append((p, False))
        grads = {id(self): np.ones_like(self.data_) if gradient is None else _arr(gradient)}
        for t in reversed(order):
            g = grads.pop(id(t), None)
            if g is None:
                continue
            if t._back is None:
                g = np.asarray(g, dtype=t.data_.dtype)
                if t.grad is None:
                    t.grad = Tensor(g.copy())
                else:
                    t.grad = Tensor(t.grad.data_ + g)
                continue
            if t._back == "freed":
                raise RuntimeError("Trying to backward through the graph a second time (or directly access saved "
                                   "tensors after they have already been freed).")
            for p, pg in zip(t._parents, t._back(g)):
                if p._req and pg is not None:
                    grads[id(p)] = grads[id(p)] + pg if id(p) in grads else pg
            t._back = "freed"

    # --- arithmetic
    def __add__(self, o):
        return _binary(self, o, np.add, lambda g, a, b: (g, g))

    __radd__ = __add__

    def __sub__(self, o):
        return _binary(self, o, np.subtract, lambda g, a, b: (g, -g))

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        return _binary(self, o, np.multiply, lambda g, a, b: (g * b, g * a))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return _binary(self, o, np.true_divide, lambda g, a, b: (g / b, -g * a / (b * b)))

    def __rtruediv__(self, o):
        return _binary(tensor(o, dtype=self.dtype if self.dtype.is_floating_point else float32), self,
                       np.true_divide, lambda g, a, b: (g / b, -g * a / (b * b)))

    def __neg__(self):
        return self * -1

    def __pow__(self, p):
        a = self.data_
        return _make(a ** p, (self,), lambda g: (g * p * a ** (p - 1),))

    def __matmul__(self, o):
        return matmul(self, o)

    def __mod__(self, o):
        return Tensor(self.data_ % _arr(o))

    def __floordiv__(self, o):
        return Tensor(self.data_ // _arr(o))

    def __eq__(self, o):
        return Tensor(np.asarray(self.data_ == _arr(o)))

    def __ne__(self, o):
        return Tensor(np.asarray(self.data_ != _arr(o)))

    def __gt__(self, o):
        return Tensor(np.asarray(self.data_ > _arr(o)))

    def __lt__(self, o):
        return Tensor(np.asarray(self.data_ < _arr(o)))

    def __ge__(self, o):
        return Tensor(np.asarray(self.data_ >= _arr(o)))

    def __le__(self, o):
        return Tensor(np.asarray(self.data_ <= _arr(o)))

    def __invert__(self):
        return Tensor(~self.data_)

    def __and__(self, o):
        return Tensor(self.data_ & _arr(o))

    def __or__(self, o):
        return Tensor(self.data_ | _arr(o))

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx = tuple(_arr(i) for i in idx)
        else:
            idx = _arr(idx)
        a = self.data_

        def back(g):
            out = np.zeros_like(a)
            np.add.at(out, idx, g)
            return (out,)
        return _make(a[idx], (self,), back)

    def __setitem__(self, idx, v):
        if self._req and _grad_on:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        idx = tuple(_arr(i) for i in idx) if isinstance(idx, tuple) else _arr(idx)
        self.data_[idx] = _arr(v)

    # --- shape
    def reshape(self, *s):
        a = self.data_
        s = _dims(s)
        try:
            out = a.reshape(s)
        except ValueError:
            raise RuntimeError(f"shape '{list(s)}' is invalid for input of size {a.size}") from None
        return _make(out, (self,), lambda g: (g.reshape(a.shape),))

    view = reshape

    def flatten(self, start_dim=0, end_dim=-1):
        s = self.data_.shape
        end = end_dim % builtins.max(len(s), 1)
        return self.reshape(s[:start_dim] + (-1,) + s[end + 1:])

    def unsqueeze(self, dim):
        a = self.data_
        return _make(np.expand_dims(a, dim), (self,), lambda g: (g.reshape(a.shape),))

    def squeeze(self, dim=None):
        a = self.data_
        if dim is not None and a.shape[dim] != 1:
            return self
        return _make(np.squeeze(a, axis=dim), (self,), lambda g: (g.reshape(a.shape),))

    def permute(self, *d):
        d = _dims(d)
        inv = np.argsort(d)
        return _make(self.data_.transpose(d), (self,), lambda g: (g.transpose(inv),))

    def transpose(self, i, j):
        return _make(np.swapaxes(self.data_, i, j), (self,), lambda g: (np.swapaxes(g, i, j),))

    @property
    def T(self):
        return self.permute(*range(self.data_.ndim)[::-1])

    def t(self):
        return self.T

    def repeat(self, *n):
        return Tensor(np.tile(self.data_, _dims(n)))

    def expand(self, *s):
        s = tuple(self.data_.shape[i] if v == -1 else v for i, v in enumerate(_dims(s)))
        a = self.data_
        return _make(np.broadcast_to(a, s), (self,), lambda g: (_unbroadcast(g, a.shape),))

    # --- reductions
    def sum(self, dim=None, keepdim=False):
        a = self.data_
        dim = tuple(dim) if isinstance(dim, list) else dim

        def back(g):
            if dim is not None and not keepdim:
                g = np.expand_dims(g, dim)
            return (np.broadcast_to(g, a.shape).copy(),)
        src = a.astype(np.int64) if a.dtype == np.bool_ else a
        return _make(np.asarray(src.sum(axis=dim, keepdims=keepdim)), (self,), back)

    def mean(self, dim=None, keepdim=False):
        if self.data_.dtype.kind != "f":
            raise RuntimeError("mean(): could not infer output dtype. Input dtype must be either a floating point "
                               f"or complex dtype. Got: {self.dtype.name}")
        s = self.sum(dim, keepdim)
        return s / (self.data_.size / builtins.max(s.data_.size, 1))

    def var(self, dim=None, unbiased=True):
        n = self.data_.size if dim is None else self.data_.shape[dim]
        d = self - self.mean(dim, keepdim=dim is not None)
        return (d * d).sum(dim) / (n - 1 if unbiased else n)

    def std(self, dim=None, unbiased=True):
        return sqrt(self.var(dim, unbiased))

    def norm(self):
        return sqrt((self * self).sum())

    def max(self, dim=None, keepdim=False):
        return _extreme(self, dim, keepdim, np.argmax)

    def min(self, dim=None, keepdim=False):
        return _extreme(self, dim, keepdim, np.argmin)

    def argmax(self, dim=None, keepdim=False):
        return Tensor(np.asarray(np.argmax(self.data_, axis=dim, keepdims=keepdim), dtype=np.int64))

    def argmin(self, dim=None, keepdim=False):
        return Tensor(np.asarray(np.argmin(self.data_, axis=dim, keepdims=keepdim), dtype=np.int64))

    def argsort(self, dim=-1, descending=False):
        return Tensor(np.argsort(-self.data_ if descending else self.data_, axis=dim, kind="stable"))

    def topk(self, k, dim=-1):
        idx = np.flip(np.argsort(self.data_, axis=dim, kind="stable"), axis=dim).take(range(k), axis=dim)
        return _Pair(Tensor(np.take_along_axis(self.data_, idx, dim)), Tensor(idx))

    def any(self):
        return Tensor(np.asarray(self.data_.any()))

    def all(self):
        return Tensor(np.asarray(self.data_.all()))

    def nonzero(self):
        return Tensor(np.argwhere(self.data_))

    # --- element-wise
    def exp(self):
        out = np.exp(self.data_)
        return _make(out, (self,), lambda g: (g * out,))

    def log(self):
        a = self.data_
        return _make(np.log(a), (self,), lambda g: (g / a,))

    def sqrt(self):
        out = np.sqrt(self.data_)
        return _make(out, (self,), lambda g: (g / (2 * out),))

    def abs(self):
        a = self.data_
        return _make(np.abs(a), (self,), lambda g: (g * np.sign(a),))

    def relu(self):
        a = self.data_
        return _make(np.maximum(a, 0), (self,), lambda g: (g * (a > 0),))

    def sigmoid(self):
        out = 1 / (1 + np.exp(-np.clip(self.data_, -88, 88)))
        return _make(out, (self,), lambda g: (g * out * (1 - out),))

    def tanh(self):
        out = np.tanh(self.data_)
        return _make(out, (self,), lambda g: (g * (1 - out * out),))

    def softmax(self, dim):
        a = self.data_ - self.data_.max(axis=dim, keepdims=True)
        e = np.exp(a)
        out = e / e.sum(axis=dim, keepdims=True)
        return _make(out, (self,), lambda g: (out * (g - (g * out).sum(axis=dim, keepdims=True)),))

    def log_softmax(self, dim):
        a = self.data_ - self.data_.max(axis=dim, keepdims=True)
        out = a - np.log(np.exp(a).sum(axis=dim, keepdims=True))
        return _make(out, (self,), lambda g: (g - np.exp(out) * g.sum(axis=dim, keepdims=True),))

    def clamp(self, min=None, max=None):
        a = self.data_
        out = np.clip(a, min, max)
        return _make(out, (self,), lambda g: (g * (out == a),))

    def round(self):
        return Tensor(np.round(self.data_))

    def masked_fill(self, mask, value):
        m = _arr(mask)
        a = self.data_
        return _make(np.where(m, np.asarray(value, dtype=a.dtype), a), (self,),
                     lambda g: (_unbroadcast(np.where(m, 0, g).astype(a.dtype), a.shape),))

    def matmul(self, o):
        return matmul(self, o)

    dot = matmul

    # --- in place
    def zero_(self):
        self.data_ = np.zeros_like(self.data_)
        return self

    def fill_(self, v):
        self.data_ = np.full_like(self.data_, v)
        return self

    def copy_(self, o):
        self.data_ = np.array(_arr(o), dtype=self.data_.dtype)
        return self

    def __isub__(self, o):
        return self._inplace(np.subtract, o)

    def __iadd__(self, o):
        return self._inplace(np.add, o)

    def _inplace(self, fn, o):
        if _grad_on and (self._req or (isinstance(o, Tensor) and o._req)):
            if self._req and self._back is None:
                raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
            return self + o if fn is np.add else self - o
        self.data_ = fn(self.data_, _arr(o)).astype(self.data_.dtype)
        return self


class _Pair(tuple):
    def __new__(cls, values, indices):
        return super().__new__(cls, (values, indices))

    values = property(lambda s: s[0])
    indices = property(lambda s: s[1])


def _extreme(t, dim, keepdim, argfn):
    a = t.data_
    if dim is None:
        i = argfn(a)

        def back(g):
            out = np.zeros_like(a)
            out.reshape(-1)[i] = g
            return (out,)
        return _make(np.asarray(a.reshape(-1)[i]), (t,), back)
    idx = argfn(a, axis=dim)
    full = np.expand_dims(idx, dim)
    val = np.take_along_axis(a, full, dim)

    def back(g):
        out = np.zeros_like(a)
        np.put_along_axis(out, full, g if keepdim else np.expand_dims(g, dim), dim)
        return (out,)
    return _Pair(_make(val if keepdim else val.squeeze(dim), (t,), back), Tensor(full if keepdim else idx))


def _make(data, parents, back):
    req = _grad_on and any_(p._req for p in parents)
    data = np.asarray(data)
    return Tensor(data, True, parents, back) if req else Tensor(data)


any_ = builtins.any


def _binary(a, b, fn, back):
    if not isinstance(a, Tensor):
        a = Tensor(np.asarray(a))
    if not isinstance(b, Tensor):
        if isinstance(b, np.ndarray):
            b = Tensor(b)
        else:
            kind = a.data_.dtype if a.data_.dtype.kind == "f" or isinstance(b, int) else np.float32
            b = Tensor(np.asarray(b, dtype=kind))
    x, y = a.data_, b.data_
    if fn is np.true_divide and x.dtype.kind != "f" and y.dtype.kind != "f":
        x, y = x.astype(np.float32), y.astype(np.float32)
    elif x.dtype != y.dtype and x.dtype.kind != y.dtype.kind:
        t = x.dtype if x.dtype.kind == "f" else y.dtype if y.dtype.kind == "f" else np.int64
        x, y = x.astype(t), y.astype(t)
    try:
        out = fn(x, y)
    except ValueError:
        raise RuntimeError(f"The size of tensor a {tuple(x.shape)} must match the size of tensor b {tuple(y.shape)}") from None

    def bk(g):
        ga, gb = back(g, x, y)
        return _unbroadcast(np.asarray(ga), x.shape), _unbroadcast(np.asarray(gb), y.shape)
    return _make(out, (a, b), bk)


def matmul(a, b):
    x, y = a.data_, b.data_
    if x.dtype != y.dtype:
        raise RuntimeError(f"mat1 and mat2 must have the same dtype, but got {_BY_NP[x.dtype].name} and {_BY_NP[y.dtype].name}")
    if x.shape[-1] != y.shape[-2 if y.ndim > 1 else 0]:
        f = lambda s: "x".join(map(str, (int(np.prod(s[:-1])), s[-1]) if len(s) > 2 else s))
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({f(x.shape)} and {f(y.shape)})")

    def back(g):
        if x.ndim == 1 and y.ndim == 1:
            return g * y, g * x
        if y.ndim == 1:
            return _unbroadcast(g[..., None] * y, x.shape), _unbroadcast((np.swapaxes(x, -1, -2) @ g[..., None])[..., 0], y.shape)
        if x.ndim == 1:
            return g @ np.swapaxes(y, -1, -2), np.outer(x, g)
        return (_unbroadcast(g @ np.swapaxes(y, -1, -2), x.shape), _unbroadcast(np.swapaxes(x, -1, -2) @ g, y.shape))
    return _make(x @ y, (a, b), back)


def tensor(data, dtype=None, requires_grad=False, device=None):
    if isinstance(data, Tensor):
        a = data.data_.copy()
    elif isinstance(data, (np.ndarray, np.generic)):
        a = np.array(data)
    else:
        def plain(d):
            return [plain(v) for v in d] if isinstance(d, (list, tuple)) else (d.item() if isinstance(d, Tensor) and d.data_.ndim == 0 else d)
        try:
            a = np.array(plain(data))
        except ValueError:
            raise ValueError("expected sequence of equal length: all rows of a tensor must have the same length") from None
        if a.dtype == np.float64 and not _has_np_float(data):
            a = a.astype(np.float32)
    if a.dtype.kind in "OUS":
        raise TypeError(f"can't convert {type(data).__name__} of text to a tensor: a network only reads numbers")
    if dtype is not None:
        a = a.astype(dtype.np)
    elif a.dtype not in _BY_NP or (_SMALL_INT and a.dtype == np.int32):
        a = a.astype(np.int64 if a.dtype.kind in "iu" else np.float32)
    return Tensor(a, requires_grad)


def _has_np_float(d):
    while isinstance(d, (list, tuple)) and len(d):
        d = d[0]
    return isinstance(d, (np.ndarray, np.floating)) and d.dtype == np.float64


def _d(dtype, default=float32):
    return (dtype or default).np


def zeros(*s, dtype=None, requires_grad=False, device=None):
    return Tensor(np.zeros(_dims(s), _d(dtype)), requires_grad)


def ones(*s, dtype=None, requires_grad=False, device=None):
    return Tensor(np.ones(_dims(s), _d(dtype)), requires_grad)


def full(s, v, dtype=None):
    return Tensor(np.full(s, v, _d(dtype, float32 if isinstance(v, float) else int64)))


def eye(n):
    return Tensor(np.eye(n, dtype=np.float32))


def rand(*s, requires_grad=False):
    return Tensor(_rng.random(_dims(s), dtype=np.float32), requires_grad)


def randn(*s, requires_grad=False):
    return Tensor(_rng.standard_normal(_dims(s), dtype=np.float32), requires_grad)


def randint(low, high, size=None):
    if size is None:
        low, high, size = 0, low, high
    return Tensor(_rng.integers(low, high, size))


def randperm(n):
    return Tensor(_rng.permutation(n))


def arange(*a, dtype=None):
    r = np.arange(*a)
    return Tensor(r.astype(_d(dtype, float32 if r.dtype.kind == "f" else int64)))


def zeros_like(t):
    return Tensor(np.zeros_like(t.data_))


def ones_like(t):
    return Tensor(np.ones_like(t.data_))


def from_numpy(a):
    return Tensor(a)


def stack(ts, dim=0):
    ts = list(ts)
    return _make(np.stack([t.data_ for t in ts], dim), tuple(ts),
                 lambda g: tuple(np.take(g, i, axis=dim) for i in range(len(ts))))


def cat(ts, dim=0):
    ts = list(ts)
    cuts = np.cumsum([t.data_.shape[dim] for t in ts])[:-1]
    try:
        out = np.concatenate([t.data_ for t in ts], dim)
    except ValueError:
        raise RuntimeError("Sizes of tensors must match except in dimension " + str(dim)) from None
    return _make(out, tuple(ts), lambda g: tuple(np.split(g, cuts, axis=dim)))


def where(c, a, b):
    c = _arr(c)
    a = a if isinstance(a, Tensor) else tensor(a)
    b = b if isinstance(b, Tensor) else tensor(b)
    return _make(np.where(c, a.data_, b.data_), (a, b),
                 lambda g: (_unbroadcast(np.where(c, g, 0), a.data_.shape), _unbroadcast(np.where(c, 0, g), b.data_.shape)))


def tril(t, diagonal=0):
    return Tensor(np.tril(t.data_, diagonal))


def triu(t, diagonal=0):
    return Tensor(np.triu(t.data_, diagonal))


def _fn(name):
    def f(t, *a, **k):
        return getattr(t, name)(*a, **k)
    f.__name__ = name
    return f


sum, mean, exp, log, sqrt, abs, relu, sigmoid, tanh, softmax, log_softmax, argmax, argmin, argsort, topk, flatten, \
    reshape, squeeze, unsqueeze, transpose, permute, clamp, std, var, round = map(_fn, (
        "sum mean exp log sqrt abs relu sigmoid tanh softmax log_softmax argmax argmin argsort topk flatten "
        "reshape squeeze unsqueeze transpose permute clamp std var round").split())
max, min = _fn("max"), _fn("min")


def equal(a, b):
    return builtins.bool(a.data_.shape == b.data_.shape and np.all(a.data_ == b.data_))


def allclose(a, b, rtol=1e-5, atol=1e-8):
    return builtins.bool(np.allclose(a.data_, b.data_, rtol=rtol, atol=atol))


def isnan(t):
    return Tensor(np.isnan(t.data_))


def bincount(t, minlength=0):
    return Tensor(np.bincount(t.data_, minlength=minlength))


class device:
    def __init__(self, name="cpu"):
        self.type = str(name)

    def __repr__(self):
        return f"device(type='{self.type}')"

    def __str__(self):
        return self.type


# ------------------------------------------------------------------ nn
class Parameter(Tensor):
    def __init__(self, t, requires_grad=True):
        super().__init__(np.array(_arr(t)), requires_grad)

    def __repr__(self):
        return "Parameter containing:\n" + super().__repr__()


class Module:
    def __init__(self, *a, **k):
        self.__dict__.setdefault("_params", {})
        self.__dict__.setdefault("_mods", {})
        self.__dict__.setdefault("_bufs", {})
        self.__dict__["training"] = True

    def __setattr__(self, k, v):
        if isinstance(v, (Module, Parameter)):
            if "_mods" not in self.__dict__:
                raise AttributeError("cannot assign module before Module.__init__() call")
            (self._mods if isinstance(v, Module) else self._params)[k] = v
        self.__dict__[k] = v

    def register_buffer(self, k, t):
        self._bufs[k] = t
        self.__dict__[k] = t

    def forward(self, *a, **k):
        raise NotImplementedError(f'Module [{type(self).__name__}] is missing the required "forward" function')

    def __call__(self, *a, **k):
        if "_mods" not in self.__dict__:
            raise AttributeError("super().__init__() was not called in your model")
        return self.forward(*a, **k)

    def children(self):
        return iter(self._mods.values())

    def modules(self):
        yield self
        for m in self._mods.values():
            yield from m.modules()

    def named_parameters(self, prefix=""):
        for k, p in self._params.items():
            yield prefix + k, p
        for k, m in self._mods.items():
            yield from m.named_parameters(prefix + k + ".")

    def parameters(self):
        for _, p in self.named_parameters():
            yield p

    def _state(self, prefix=""):
        for k, p in self._params.items():
            yield prefix + k, self, k
        for k in self._bufs:
            yield prefix + k, self, k
        for k, m in self._mods.items():
            yield from m._state(prefix + k + ".")

    def state_dict(self):
        return {name: _Live(getattr(m, k)) for name, m, k in self._state()}

    def load_state_dict(self, sd):
        for name, m, k in self._state():
            getattr(m, k).data_ = np.array(_arr(sd[name]))

    def train(self, mode=True):
        for m in self.modules():
            m.__dict__["training"] = mode
        return self

    def eval(self):
        return self.train(False)

    def to(self, *a, **k):
        return self

    def cpu(self):
        return self

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def requires_grad_(self, v=True):
        for p in self.parameters():
            p.requires_grad = v
        return self

    def extra_repr(self):
        return ""

    def __repr__(self):
        if not self._mods:
            return f"{type(self).__name__}({self.extra_repr()})"
        rows = [f"  ({k}): " + repr(m).replace("\n", "\n  ") for k, m in self._mods.items()]
        return type(self).__name__ + "(\n" + "\n".join(rows) + "\n)"


class _Live(Tensor):
    """state_dict() entries share memory with the model, as in PyTorch: clone() to keep a copy."""
    def __init__(self, src):
        self._src = src
        self._req, self.grad, self._parents, self._back = False, None, (), None

    @property
    def data_(self):
        return self._src.data_

    def __deepcopy__(self, memo):
        return Tensor(self.data_.copy())


def _uniform(shape, bound):
    return Tensor(_rng.uniform(-bound, bound, shape).astype(np.float32))


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        b = 1 / math.sqrt(in_features)
        self.weight = Parameter(_uniform((out_features, in_features), b))
        self.bias = Parameter(_uniform((out_features,), b)) if bias else None

    def forward(self, x):
        out = matmul(x, self.weight.T)
        return out + self.bias if self.bias is not None else out

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def _act(name, method, **fixed):
    def forward(self, x):
        return getattr(x, method)()
    return type(name, (Module,), {"forward": forward})


ReLU, Sigmoid, Tanh = _act("ReLU", "relu"), _act("Sigmoid", "sigmoid"), _act("Tanh", "tanh")


class LeakyReLU(Module):
    def __init__(self, negative_slope=0.01):
        super().__init__()
        self.s = negative_slope

    def forward(self, x):
        return x.relu() - (-x).relu() * self.s


class Softmax(Module):
    def __init__(self, dim=None):
        super().__init__()
        self.dim_ = -1 if dim is None else dim

    def forward(self, x):
        return x.softmax(self.dim_)


class Identity(Module):
    def forward(self, x):
        return x


class Flatten(Module):
    def forward(self, x):
        return x.flatten(1)


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = (_rng.random(x.data_.shape) >= self.p) / (1 - self.p)
        return x * Tensor(keep.astype(x.data_.dtype))

    def extra_repr(self):
        return f"p={self.p}"


class BatchNorm1d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features, self.eps, self.momentum = num_features, eps, momentum
        self.weight = Parameter(ones(num_features))
        self.bias = Parameter(zeros(num_features))
        self.register_buffer("running_mean", zeros(num_features))
        self.register_buffer("running_var", ones(num_features))

    def forward(self, x):
        if self.training:
            if len(x) < 2:
                raise ValueError(f"Expected more than 1 value per channel when training, got input size {x.shape}")
            m = x.mean(0)
            v = x.var(0, unbiased=False)
            n = len(x)
            k = self.momentum
            self.running_mean.data_ = (1 - k) * self.running_mean.data_ + k * m.data_
            self.running_var.data_ = (1 - k) * self.running_var.data_ + k * v.data_ * n / (n - 1)
        else:
            m, v = self.running_mean, self.running_var
        return (x - m) / sqrt(v + self.eps) * self.weight + self.bias

    def extra_repr(self):
        return str(self.num_features)


class LayerNorm(Module):
    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = Parameter(ones(n))
        self.bias = Parameter(zeros(n))

    def forward(self, x):
        m = x.mean(-1, keepdim=True)
        v = ((x - m) * (x - m)).mean(-1, keepdim=True)
        return (x - m) / sqrt(v + self.eps) * self.weight + self.bias


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.weight = Parameter(randn(num_embeddings, embedding_dim))

    def forward(self, idx):
        i = idx.data_
        if i.dtype.kind != "i":
            raise RuntimeError("Expected tensor for argument #1 'indices' to have scalar type Long; but got Float instead")
        if i.size and (i.max() >= self.num_embeddings or i.min() < 0):
            raise IndexError("index out of range in self")
        return self.weight[idx]

    def extra_repr(self):
        return f"{self.num_embeddings}, {self.embedding_dim}"


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        b = 1 / math.sqrt(in_channels * kernel_size ** 2)
        self.weight = Parameter(_uniform((out_channels, in_channels, kernel_size, kernel_size), b))
        self.bias = Parameter(_uniform((out_channels,), b))

    def forward(self, x):
        k, s, p = self.kernel_size, self.stride, self.padding
        a = x.data_
        if a.ndim != 4 or a.shape[1] != self.in_channels:
            raise RuntimeError(f"Given groups=1, weight of size {list(self.weight.shape)}, expected input"
                               f"{list(a.shape)} to have {self.in_channels} channels, but got {a.shape[1] if a.ndim == 4 else a.ndim} channels instead")
        pad = np.pad(a, ((0, 0), (0, 0), (p, p), (p, p)))
        win = np.lib.stride_tricks.sliding_window_view(pad, (k, k), axis=(2, 3))[:, :, ::s, ::s]
        w = self.weight.data_
        out = np.einsum("bchwij,ocij->bohw", win, w, optimize=True) + self.bias.data_[None, :, None, None]

        def back(g):
            gw = np.einsum("bohw,bchwij->ocij", g, win, optimize=True)
            gx = None
            if x._req:
                gp = np.zeros_like(pad)
                part = np.einsum("bohw,ocij->bchwij", g, w, optimize=True)
                for i in range(k):
                    for j in range(k):
                        H, W = g.shape[2], g.shape[3]
                        gp[:, :, i:i + H * s:s, j:j + W * s:s] += part[..., i, j]
                gx = gp[:, :, p:p + a.shape[2], p:p + a.shape[3]]
            return gx, gw, g.sum(axis=(0, 2, 3))
        return _make(out.astype(a.dtype), (x, self.weight, self.bias), back)

    def extra_repr(self):
        return f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None):
        super().__init__()
        self.k = kernel_size

    def forward(self, x):
        k = self.k
        b, c, h, w = x.shape
        a = x[:, :, :h // k * k, :w // k * k].reshape(b, c, h // k, k, w // k, k).permute(0, 1, 2, 4, 3, 5)
        return a.reshape(b, c, h // k, w // k, k * k).max(-1)[0]

    def extra_repr(self):
        return f"kernel_size={self.k}"


class _Recurrent(Module):
    gates = 1

    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=False, bidirectional=False, nonlinearity="tanh", dropout=0):
        super().__init__()
        self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, num_layers
        self.batch_first, self.bidirectional = batch_first, bidirectional
        self.dirs = 2 if bidirectional else 1
        b = 1 / math.sqrt(hidden_size)
        G = self.gates
        for l in range(num_layers):
            for d in range(self.dirs):
                n = input_size if l == 0 else hidden_size * self.dirs
                s = f"_l{l}" + ("_reverse" if d else "")
                setattr(self, "weight_ih" + s, Parameter(_uniform((G * hidden_size, n), b)))
                setattr(self, "weight_hh" + s, Parameter(_uniform((G * hidden_size, hidden_size), b)))
                setattr(self, "bias_ih" + s, Parameter(_uniform((G * hidden_size,), b)))
                setattr(self, "bias_hh" + s, Parameter(_uniform((G * hidden_size,), b)))

    def forward(self, x, state=None):
        if x.ndim != 3:
            raise RuntimeError(f"expected a 3-D input [batch, seq_len, input_size], got {x.ndim}-D")
        if x.shape[-1] != self.input_size:
            raise RuntimeError(f"input.size(-1) must be equal to input_size. Expected {self.input_size}, got {x.shape[-1]}")
        if self.batch_first:
            x = x.transpose(0, 1)
        T, B = x.shape[0], x.shape[1]
        hs, cs = [], []
        for l in range(self.num_layers):
            outs = []
            for d in range(self.dirs):
                s = f"_l{l}" + ("_reverse" if d else "")
                W, U, b = (getattr(self, "weight_ih" + s).T, getattr(self, "weight_hh" + s).T,
                           getattr(self, "bias_ih" + s) + getattr(self, "bias_hh" + s))
                h, c = zeros(B, self.hidden_size), zeros(B, self.hidden_size)
                wx = matmul(x, W) + b
                steps = [None] * T
                for t in (range(T - 1, -1, -1) if d else range(T)):
                    h, c = self.cell(wx[t] + matmul(h, U), h, c)
                    steps[t] = h
                outs.append(stack(steps))
                hs.append(h)
                cs.append(c)
            x = cat(outs, dim=2) if self.dirs == 2 else outs[0]
        out = x.transpose(0, 1) if self.batch_first else x
        return out, self.pack(stack(hs), stack(cs))

    def extra_repr(self):
        return f"{self.input_size}, {self.hidden_size}, num_layers={self.num_layers}, batch_first={self.batch_first}"


class RNN(_Recurrent):
    def cell(self, z, h, c):
        return z.tanh(), c

    def pack(self, h, c):
        return h


class LSTM(_Recurrent):
    gates = 4

    def cell(self, z, h, c):
        n = self.hidden_size
        i, f, g, o = z[:, :n].sigmoid(), z[:, n:2 * n].sigmoid(), z[:, 2 * n:3 * n].tanh(), z[:, 3 * n:].sigmoid()
        c = f * c + i * g
        return o * c.tanh(), c

    def pack(self, h, c):
        return h, c


class Sequential(Module):
    def __init__(self, *mods):
        super().__init__()
        for i, m in enumerate(mods):
            self._mods[str(i)] = m

    def forward(self, x):
        for m in self._mods.values():
            x = m(x)
        return x

    def __getitem__(self, i):
        got = list(self._mods.values())[i]
        return Sequential(*got) if isinstance(i, slice) else got

    def __len__(self):
        return len(self._mods)

    def __iter__(self):
        return iter(self._mods.values())


class ModuleList(Sequential):
    def __init__(self, mods=()):
        super().__init__(*mods)


def cross_entropy(logits, target, weight=None, ignore_index=-100, reduction="mean"):
    if target.data_.dtype != np.int64:
        raise RuntimeError(f"expected scalar type Long but found {target.dtype.name.capitalize()} (class labels must be integers)")
    if logits.ndim == 1:
        logits, target = logits.unsqueeze(0), target.reshape(1)
    y = target.data_
    if logits.ndim > 2:
        logits = logits.transpose(1, -1).reshape(-1, logits.shape[1])
        y = np.moveaxis(y, 0, 0).reshape(-1)
    if y.ndim != 1:
        raise RuntimeError("0D or 1D target tensor expected, multi-target not supported")
    if len(y) != logits.shape[0]:
        raise ValueError(f"Expected input batch_size ({logits.shape[0]}) to match target batch_size ({len(y)}).")
    C = logits.shape[1]
    keep = y != ignore_index
    if keep.any() and (y[keep].max() >= C or y[keep].min() < 0):
        raise IndexError(f"Target {int(y[keep].max())} is out of bounds.")
    w = np.ones(C, np.float32) if weight is None else weight.data_
    safe = np.where(keep, y, 0)
    ws = np.where(keep, w[safe], 0).astype(np.float32)
    picked = logits.log_softmax(1)[np.arange(len(y)), safe]
    loss = -(picked * Tensor(ws))
    if reduction == "none":
        return loss
    return loss.sum() / float(ws.sum()) if reduction == "mean" else loss.sum()


def mse_loss(a, b, reduction="mean"):
    d = (a - b) ** 2
    return d if reduction == "none" else getattr(d, reduction)()


class CrossEntropyLoss(Module):
    def __init__(self, weight=None, ignore_index=-100, reduction="mean"):
        super().__init__()
        self.weight, self.ignore_index, self.reduction = weight, ignore_index, reduction

    def forward(self, x, y):
        return cross_entropy(x, y, self.weight, self.ignore_index, self.reduction)


class MSELoss(Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, a, b):
        return mse_loss(a, b, self.reduction)


class BCEWithLogitsLoss(Module):
    def __init__(self, pos_weight=None, reduction="mean"):
        super().__init__()
        self.pos_weight, self.reduction = pos_weight, reduction

    def forward(self, x, y):
        if x.shape != y.shape:
            raise ValueError(f"Target size ({y.shape}) must be the same as input size ({x.shape})")
        softplus = lambda z: _make(np.logaddexp(0, z.data_).astype(z.data_.dtype), (z,), lambda g: (g / (1 + np.exp(-z.data_)),))
        pw = self.pos_weight if self.pos_weight is not None else 1.0
        l = y * softplus(-x) * pw + (1 - y) * softplus(x)
        return l if self.reduction == "none" else getattr(l, self.reduction)()


class BCELoss(Module):
    def forward(self, p, y):
        p = p.clamp(1e-7, 1 - 1e-7)
        return -(y * p.log() + (1 - y) * (1 - p).log()).mean()


# ------------------------------------------------------------------ optim
class Optimizer:
    def __init__(self, params, lr, weight_decay=0):
        params = list(params)
        if params and isinstance(params[0], dict):
            self.param_groups = [{"lr": lr, "weight_decay": weight_decay, **g, "params": list(g["params"])} for g in params]
        else:
            if not params:
                raise ValueError("optimizer got an empty parameter list")
            self.param_groups = [{"lr": lr, "weight_decay": weight_decay, "params": params}]
        self.state = {}

    def zero_grad(self, set_to_none=True):
        for g in self.param_groups:
            for p in g["params"]:
                p.grad = None

    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    p.data_ = (p.data_ + self.update(p, p.grad.data_, g)).astype(p.data_.dtype)


class SGD(Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0, weight_decay=0):
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum

    def update(self, p, g, grp):
        g = g + grp["weight_decay"] * p.data_
        if self.momentum:
            old = self.state.get(id(p))
            g = self.state[id(p)] = g if old is None else self.momentum * old + g
        return -grp["lr"] * g


class Adam(Optimizer):
    decoupled = False

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        super().__init__(params, lr, weight_decay)
        self.betas, self.eps = betas, eps

    def update(self, p, g, grp):
        wd, lr = grp["weight_decay"], grp["lr"]
        decay = 0
        if self.decoupled:
            decay = -lr * wd * p.data_
        else:
            g = g + wd * p.data_
        m, v, t = self.state.get(id(p), (0, 0, 0))
        b1, b2 = self.betas
        m, v, t = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g, t + 1
        self.state[id(p)] = (m, v, t)
        return decay - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + self.eps)


class AdamW(Adam):
    decoupled = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, betas, eps, weight_decay)


# ------------------------------------------------------------------ data
class Dataset:
    pass


class TensorDataset(Dataset):
    def __init__(self, *tensors):
        if any_(len(t) != len(tensors[0]) for t in tensors):
            raise AssertionError("Size mismatch between tensors")
        self.tensors = tensors

    def __len__(self):
        return len(self.tensors[0])

    def __getitem__(self, i):
        return tuple(t[i] for t in self.tensors)


def _collate(items):
    first = items[0]
    if isinstance(first, tuple):
        return [_collate([it[k] for it in items]) for k in range(len(first))]
    return stack(items) if isinstance(first, Tensor) else tensor(items)


class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, collate_fn=None, drop_last=False):
        self.dataset, self.batch_size, self.shuffle, self.drop_last = dataset, batch_size, shuffle, drop_last
        self.collate_fn = collate_fn

    def __len__(self):
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        order = _rng.permutation(n) if self.shuffle else np.arange(n)
        for b in range(len(self)):
            idx = order[b * self.batch_size:(b + 1) * self.batch_size]
            if self.collate_fn is None and isinstance(self.dataset, TensorDataset):
                yield [t[idx] for t in self.dataset.tensors]
            else:
                yield (self.collate_fn or _collate)([self.dataset[int(i)] for i in idx])


def pad_sequence(seqs, batch_first=False, padding_value=0):
    n = builtins.max(len(s) for s in seqs)
    out = np.full((len(seqs), n) + tuple(seqs[0].shape[1:]), padding_value, dtype=seqs[0].data_.dtype)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s.data_
    return Tensor(out if batch_first else np.swapaxes(out, 0, 1))


def clip_grad_norm_(params, max_norm):
    ps = [p for p in params if p.grad is not None]
    total = math.sqrt(builtins.sum(float((p.grad.data_ ** 2).sum()) for p in ps))
    if total > max_norm:
        for p in ps:
            p.grad = Tensor((p.grad.data_ * (max_norm / (total + 1e-6))).astype(p.data_.dtype))
    return Tensor(np.float32(total))


# ------------------------------------------------------------------ graphs
def _scatter_add(src, index, n):
    i = _arr(index)
    out = np.zeros((n,) + src.data_.shape[1:], src.data_.dtype)
    np.add.at(out, i, src.data_)
    return _make(out, (src,), lambda g: (g[i],))


class GCNConv(Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.lin = Linear(in_channels, out_channels, bias=False)
        self.bias = Parameter(zeros(out_channels))

    def forward(self, x, edge_index):
        n = x.shape[0]
        src, dst = edge_index.data_
        src, dst = np.append(src, np.arange(n)), np.append(dst, np.arange(n))
        deg = np.bincount(dst, minlength=n).astype(np.float32)
        norm = (1 / np.sqrt(deg[src] * deg[dst])).astype(np.float32)[:, None]
        return _scatter_add(self.lin(x)[src] * Tensor(norm), dst, n) + self.bias

    def extra_repr(self):
        return f"{self.in_channels}, {self.out_channels}"


class SAGEConv(Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin_l = Linear(in_channels, out_channels)
        self.lin_r = Linear(in_channels, out_channels, bias=False)

    def forward(self, x, edge_index):
        return self.lin_l(global_mean_pool(x[edge_index.data_[0]], Tensor(edge_index.data_[1]), x.shape[0])) + self.lin_r(x)


def global_mean_pool(x, batch, size=None):
    b = _arr(batch) if batch is not None else np.zeros(len(x), np.int64)
    n = size or int(b.max()) + 1
    cnt = np.maximum(np.bincount(b, minlength=n), 1).astype(np.float32)[:, None]
    return _scatter_add(x, b, n) / Tensor(cnt)


def global_add_pool(x, batch):
    return _scatter_add(x, batch, int(_arr(batch).max()) + 1)


class Data:
    def __init__(self, x=None, edge_index=None, y=None, **k):
        self.x, self.edge_index, self.y = x, edge_index, y
        self.__dict__.update(k)

    @property
    def num_nodes(self):
        return self.x.shape[0]

    @property
    def num_edges(self):
        return self.edge_index.shape[1]

    def to(self, d):
        return self


class Batch(Data):
    @staticmethod
    def from_data_list(gs):
        off = np.cumsum([0] + [g.num_nodes for g in gs])
        b = Batch(cat([g.x for g in gs]), Tensor(np.concatenate([g.edge_index.data_ + o for g, o in zip(gs, off)], 1)),
                  cat([g.y.reshape(-1) for g in gs]) if gs[0].y is not None else None)
        b.batch = Tensor(np.repeat(np.arange(len(gs)), np.diff(off)))
        b.num_graphs = len(gs)
        return b


class GeoLoader(DataLoader):
    def __init__(self, dataset, batch_size=1, shuffle=False):
        super().__init__(dataset, batch_size, shuffle, Batch.from_data_list)


# ------------------------------------------------------------------ scikit-learn
class StandardScaler:
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_, self.n_samples_seen_ = X.mean(0), len(X)
        s = X.std(0)
        self.scale_ = np.where(s == 0, 1, s)
        return self

    def transform(self, X):
        if not hasattr(self, "mean_"):
            raise ValueError("This StandardScaler instance is not fitted yet. Call 'fit' first.")
        return (np.asarray(X, float) - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class MinMaxScaler(StandardScaler):
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = self.data_min_ = X.min(0)
        self.data_max_, self.n_samples_seen_ = X.max(0), len(X)
        r = self.data_max_ - self.data_min_
        self.scale_ = np.where(r == 0, 1, r)
        return self


class LabelEncoder:
    def fit(self, y):
        self.classes_ = np.unique(y)
        return self

    def transform(self, y):
        return np.searchsorted(self.classes_, y)

    def fit_transform(self, y):
        return self.fit(y).transform(y)


def train_test_split(*arrays, test_size=None, train_size=None, random_state=None, shuffle=True, stratify=None):
    n = len(arrays[0])
    if test_size is None:
        test_size = 0.25 if train_size is None else (1 - train_size if train_size < 1 else n - train_size)
    nt = int(math.ceil(test_size * n - 1e-9)) if test_size < 1 else test_size
    rng = np.random.default_rng(random_state)
    if not shuffle:
        tr, te = np.arange(n - nt), np.arange(n - nt, n)
    elif stratify is None:
        p = rng.permutation(n)
        te, tr = p[:nt], p[nt:]
    else:
        lab = np.asarray(stratify)
        cls, cnt = np.unique(lab, return_counts=True)
        exact = cnt * nt / n
        take = np.floor(exact).astype(int)
        for i in np.argsort(take - exact)[:nt - take.sum()]:
            take[i] += 1
        parts = [rng.permutation(np.flatnonzero(lab == c)) for c in cls]
        te = rng.permutation(np.concatenate([p[:k] for p, k in zip(parts, take)]))
        tr = rng.permutation(np.concatenate([p[k:] for p, k in zip(parts, take)]))
    pick = lambda a, i: [a[j] for j in i] if isinstance(a, list) else a[i]
    return [v for a in arrays for v in (pick(a, tr), pick(a, te))]


def _yy(t, p):
    t, p = np.asarray(t).reshape(-1), np.asarray(p).reshape(-1)
    if len(t) != len(p):
        raise ValueError(f"Found input variables with inconsistent numbers of samples: [{len(t)}, {len(p)}]")
    return t, p


def accuracy_score(t, p):
    t, p = _yy(t, p)
    return float((t == p).mean())


def confusion_matrix(t, p):
    t, p = _yy(t, p)
    c = np.unique(np.concatenate([t, p]))
    return np.array([[int(((t == a) & (p == b)).sum()) for b in c] for a in c])


def _prf(which):
    def f(t, p, average="binary", pos_label=1, zero_division=0):
        t, p = _yy(t, p)
        c = np.unique(np.concatenate([t, p]))
        if average == "binary" and len(c) > 2:
            raise ValueError("Target is multiclass but average='binary'. Please choose another average setting, "
                             "one of [None, 'micro', 'macro', 'weighted'].")
        tp = np.array([((t == k) & (p == k)).sum() for k in c], float)
        pp = np.array([(p == k).sum() for k in c], float)
        tt = np.array([(t == k).sum() for k in c], float)
        if average == "micro":
            return float(tp.sum() / len(t))
        num, den = {"p": (tp, pp), "r": (tp, tt), "f": (2 * tp, pp + tt)}[which]
        s = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        if average is None:
            return s
        if average == "macro":
            return float(s.mean())
        if average == "weighted":
            return float((s * tt).sum() / tt.sum())
        return float(s[list(c).index(pos_label)]) if pos_label in c else 0.0
    return f


precision_score, recall_score, f1_score = _prf("p"), _prf("r"), _prf("f")


def roc_auc_score(t, s):
    t, s = np.asarray(t), np.asarray(s, float)
    a, b = s[t == 1][:, None], s[t == 0][None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def _d2(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


class KMeans:
    def __init__(self, n_clusters=8, n_init=10, random_state=None):
        self.n_clusters, self.n_init, self.seed = n_clusters, 10 if n_init == "auto" else n_init, random_state

    def fit(self, X):
        X = np.asarray(X, float)
        rng, best = np.random.default_rng(self.seed), np.inf
        for _ in range(self.n_init):
            C = X[rng.integers(len(X))][None]
            while len(C) < self.n_clusters:
                d = _d2(X, C).min(1)
                C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
            for _ in range(100):
                l = _d2(X, C).argmin(1)
                N = np.array([X[l == k].mean(0) if (l == k).any() else C[k] for k in range(len(C))])
                if np.allclose(N, C):
                    break
                C = N
            inertia = _d2(X, C).min(1).sum()
            if inertia < best:
                best, self.cluster_centers_, self.labels_, self.inertia_ = inertia, C, _d2(X, C).argmin(1), float(inertia)
        return self

    def predict(self, X):
        return _d2(np.asarray(X, float), self.cluster_centers_).argmin(1)

    def fit_predict(self, X):
        return self.fit(X).labels_

    def transform(self, X):
        return np.sqrt(_d2(np.asarray(X, float), self.cluster_centers_))


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps, self.min_samples = eps, min_samples

    def fit(self, X):
        near = _d2(np.asarray(X, float), np.asarray(X, float)) <= self.eps ** 2
        core = near.sum(1) >= self.min_samples
        lab, k = np.full(len(near), -1), 0
        for i in range(len(near)):
            if core[i] and lab[i] == -1:
                todo = [i]
                lab[i] = k
                while todo:
                    j = todo.pop()
                    if core[j]:
                        for m in np.flatnonzero(near[j] & (lab == -1)):
                            lab[m] = k
                            todo.append(m)
                k += 1
        self.labels_ = lab
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


class OneClassSVM:
    def __init__(self, kernel="rbf", gamma="scale", nu=0.5):
        self.kernel, self.gamma, self.nu = kernel, gamma, nu

    def _k(self, A, B):
        return np.exp(-self.g * _d2(A, B)) if self.kernel == "rbf" else A @ B.T

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        n = len(X)
        self.g = 1 / (X.shape[1] * X.var()) if self.gamma == "scale" else self.gamma
        K, total = self._k(X, X), self.nu * n
        a = np.full(n, self.nu)
        z, tk, step = a.copy(), 1.0, 1 / np.linalg.eigvalsh(K)[-1]

        def project(v):
            lo, hi = v.min() - 1, v.max()
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.clip(v - mid, 0, 1).sum() > total else (lo, mid)
            return np.clip(v - lo, 0, 1)
        for _ in range(1500):
            new = project(z - step * (K @ z))
            t2 = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
            z, a, tk = new + (tk - 1) / t2 * (new - a), new, t2
        f = K @ a
        edge = (a > 1e-4) & (a < 1 - 1e-4)
        self.rho = f[edge].mean() if edge.any() else np.quantile(f, self.nu)
        keep = a > 1e-6
        self.a, self.X = a[keep], X[keep]
        self.n_samples_seen_ = n
        return self

    def score_samples(self, X):
        return self._k(np.asarray(X, float), self.X) @ self.a

    def decision_function(self, X):
        return self.score_samples(X) - self.rho

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


class IsolationForest:
    def __init__(self, n_estimators=100, max_samples="auto", contamination="auto", random_state=None):
        self.n, self.cont, self.seed = n_estimators, contamination, random_state

    @staticmethod
    def _c(n):
        return 0 if n <= 1 else 1 if n == 2 else 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        self.psi = builtins.min(256, len(X))
        depth = math.ceil(math.log2(builtins.max(self.psi, 2)))

        def grow(A, d):
            if d >= depth or len(A) <= 1 or np.all(A == A[0]):
                return len(A)
            j = rng.choice(np.flatnonzero(A.max(0) > A.min(0)))
            s = rng.uniform(A[:, j].min(), A[:, j].max())
            return j, s, grow(A[A[:, j] <= s], d + 1), grow(A[A[:, j] > s], d + 1)
        self.trees = [grow(X[rng.choice(len(X), self.psi, replace=False)], 0) for _ in range(self.n)]
        self.offset_ = -0.5 if self.cont == "auto" else np.quantile(self.score_samples(X), self.cont)
        self.n_samples_seen_ = len(X)
        return self

    def score_samples(self, X):
        X = np.asarray(X, float)
        total = np.zeros(len(X))

        def walk(t, idx, d):
            if not len(idx):
                return
            if isinstance(t, int):
                total[idx] += d + self._c(t)
                return
            left = X[idx, t[0]] <= t[1]
            walk(t[2], idx[left], d + 1)
            walk(t[3], idx[~left], d + 1)
        for t in self.trees:
            walk(t, np.arange(len(X)), 0)
        return -2.0 ** (-total / self.n / self._c(self.psi))

    def decision_function(self, X):
        return self.score_samples(X) - self.offset_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


# ------------------------------------------------------------------ install as real module names
def _install():
    me = globals()

    def mod(name, **items):
        m = types.ModuleType(name)
        m.__dict__.update(items)
        m.__path__ = []
        sys.modules[name] = m
        if "." in name:
            parent, _, leaf = name.rpartition(".")
            setattr(sys.modules[parent], leaf, m)
        return m
    pick = lambda names: {n: me[n] for n in names.split()}
    t = mod("torch", **pick(
        "tensor Tensor Size zeros ones full eye rand randn randint randperm arange zeros_like ones_like from_numpy stack cat "
        "where tril triu matmul sum mean exp log sqrt abs relu sigmoid tanh softmax log_softmax argmax argmin argsort topk "
        "flatten reshape squeeze unsqueeze transpose permute clamp std var round max min equal allclose isnan bincount device "
        "no_grad set_grad_enabled is_grad_enabled manual_seed float32 float64 int64 int32"),
        long=int64, bool=bool_, float=float32, double=float64, int=int32, mm=matmul, bmm=matmul, concat=cat, __version__="mini (browser)")
    mod("torch.cuda", is_available=lambda: False)
    mod("torch.nn", **pick(
        "Module Parameter Linear ReLU Sigmoid Tanh LeakyReLU Softmax Identity Flatten Dropout BatchNorm1d LayerNorm Embedding "
        "Conv2d MaxPool2d RNN LSTM Sequential ModuleList CrossEntropyLoss MSELoss BCEWithLogitsLoss BCELoss"))
    mod("torch.nn.functional", relu=relu, softmax=softmax, sigmoid=sigmoid, tanh=tanh, log_softmax=log_softmax,
        cross_entropy=cross_entropy, mse_loss=mse_loss)
    mod("torch.nn.utils", clip_grad_norm_=clip_grad_norm_)
    mod("torch.nn.utils.rnn", pad_sequence=pad_sequence)
    mod("torch.optim", SGD=SGD, Adam=Adam, AdamW=AdamW, Optimizer=Optimizer)
    mod("torch.utils")
    mod("torch.utils.data", Dataset=Dataset, TensorDataset=TensorDataset, DataLoader=DataLoader)
    mod("torch_geometric")
    mod("torch_geometric.nn", GCNConv=GCNConv, SAGEConv=SAGEConv, global_mean_pool=global_mean_pool, global_add_pool=global_add_pool)
    mod("torch_geometric.data", Data=Data, Batch=Batch)
    mod("torch_geometric.loader", DataLoader=GeoLoader)
    mod("sklearn")
    mod("sklearn.preprocessing", StandardScaler=StandardScaler, MinMaxScaler=MinMaxScaler, LabelEncoder=LabelEncoder)
    mod("sklearn.model_selection", train_test_split=train_test_split)
    mod("sklearn.metrics", **pick("accuracy_score confusion_matrix precision_score recall_score f1_score roc_auc_score"))
    mod("sklearn.cluster", KMeans=KMeans, DBSCAN=DBSCAN)
    mod("sklearn.svm", OneClassSVM=OneClassSVM)
    mod("sklearn.ensemble", IsolationForest=IsolationForest)
    return t


_install()
