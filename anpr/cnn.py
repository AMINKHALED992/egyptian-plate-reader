"""A very small convolutional network written in numpy.

No deep-learning framework is used: the project stays installable with numpy and
OpenCV only, the network is small enough to ship its weights in the repo (a few
hundred kilobytes), and every forward and backward step can be read and
explained.  It classifies one segmented glyph at 24x24 pixels.
"""
import numpy as np

SIZE = 24
N_CLASSES = 26


def _im2col_offsets(k=3):
    return [(dy, dx) for dy in range(k) for dx in range(k)]


def conv_forward(x, w, b):
    """x: (N,C,H,W), w: (O,C,3,3) -> out (N,O,H,W), cache for backward."""
    n, c, h, wd = x.shape
    o = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((n, o, h, wd), np.float32)
    for oi in range(o):
        acc = np.zeros((n, h, wd), np.float32)
        for ci in range(c):
            for dy, dx in _im2col_offsets():
                acc += w[oi, ci, dy, dx] * xp[:, ci, dy:dy + h, dx:dx + wd]
        out[:, oi] = acc + b[oi]
    return out, xp


def conv_backward(dout, xp, w, shape):
    n, c, h, wd = shape
    o = w.shape[0]
    dw = np.zeros_like(w)
    db = dout.sum(axis=(0, 2, 3))
    dxp = np.zeros_like(xp)
    for oi in range(o):
        for ci in range(c):
            for dy, dx in _im2col_offsets():
                dw[oi, ci, dy, dx] = np.sum(dout[:, oi] * xp[:, ci, dy:dy + h, dx:dx + wd])
                dxp[:, ci, dy:dy + h, dx:dx + wd] += dout[:, oi] * w[oi, ci, dy, dx]
    return dw, db, dxp[:, :, 1:1 + h, 1:1 + wd]


def pool_forward(x):
    """2x2 max pooling, returns out and the argmax mask."""
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    xr = x[:, :, :h2 * 2, :w2 * 2].reshape(n, c, h2, 2, w2, 2)
    xr = xr.transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h2, w2, 4)
    idx = xr.argmax(axis=4)
    out = np.take_along_axis(xr, idx[..., None], axis=4)[..., 0]
    return out, idx


def pool_backward(dout, idx, shape):
    n, c, h, w = shape
    h2, w2 = h // 2, w // 2
    dxr = np.zeros((n, c, h2, w2, 4), np.float32)
    np.put_along_axis(dxr, idx[..., None], dout[..., None], axis=4)
    dx = dxr.reshape(n, c, h2, w2, 2, 2).transpose(0, 1, 2, 4, 3, 5)
    out = np.zeros((n, c, h, w), np.float32)
    out[:, :, :h2 * 2, :w2 * 2] = dx.reshape(n, c, h2 * 2, w2 * 2)
    return out


class GlyphCNN:
    """conv8-3x3 -> pool -> conv12-3x3 -> pool -> dense 32 -> dense 26."""

    def __init__(self, seed=0, n_classes=N_CLASSES):
        rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        self.p = {
            "w1": (rng.standard_normal((8, 1, 3, 3)) * np.sqrt(2.0 / 9)).astype(np.float32),
            "b1": np.zeros(8, np.float32),
            "w2": (rng.standard_normal((12, 8, 3, 3)) * np.sqrt(2.0 / 72)).astype(np.float32),
            "b2": np.zeros(12, np.float32),
            "w3": (rng.standard_normal((12 * 6 * 6, 32)) * np.sqrt(2.0 / (12 * 36))).astype(np.float32),
            "b3": np.zeros(32, np.float32),
            "w4": (rng.standard_normal((32, n_classes)) * np.sqrt(2.0 / 32)).astype(np.float32),
            "b4": np.zeros(n_classes, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    # ---------- forward / backward ----------
    def forward(self, x, cache=None):
        p = self.p
        c1, xp1 = conv_forward(x, p["w1"], p["b1"])
        r1 = np.maximum(c1, 0)
        p1, i1 = pool_forward(r1)
        c2, xp2 = conv_forward(p1, p["w2"], p["b2"])
        r2 = np.maximum(c2, 0)
        p2, i2 = pool_forward(r2)
        flat = p2.reshape(p2.shape[0], -1)
        z3 = flat @ p["w3"] + p["b3"]
        r3 = np.maximum(z3, 0)
        logits = r3 @ p["w4"] + p["b4"]
        if cache is not None:
            cache.update(x=x, xp1=xp1, c1=c1, p1=p1, i1=i1, xp2=xp2, c2=c2, p2=p2,
                         i2=i2, flat=flat, z3=z3, r3=r3, logits=logits)
        return logits

    def backward(self, dlogits, cache):
        p = self.p
        g = {}
        g["w4"] = cache["r3"].T @ dlogits
        g["b4"] = dlogits.sum(axis=0)
        dr3 = dlogits @ p["w4"].T
        dz3 = dr3 * (cache["z3"] > 0)
        g["w3"] = cache["flat"].T @ dz3
        g["b3"] = dz3.sum(axis=0)
        dflat = dz3 @ p["w3"].T
        dp2 = dflat.reshape(cache["p2"].shape)
        dr2 = pool_backward(dp2, cache["i2"], cache["c2"].shape)
        dc2 = dr2 * (cache["c2"] > 0)
        g["w2"], g["b2"], dp1 = conv_backward(dc2, cache["xp2"], p["w2"], cache["p1"].shape)
        dr1 = pool_backward(dp1, cache["i1"], cache["c1"].shape)
        dc1 = dr1 * (cache["c1"] > 0)
        g["w1"], g["b1"], _ = conv_backward(dc1, cache["xp1"], p["w1"], cache["x"].shape)
        return g

    # ---------- training ----------
    def step(self, g, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for k in self.p:
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g[k]
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g[k] ** 2)
            mh = self.m[k] / (1 - beta1 ** self.t)
            vh = self.v[k] / (1 - beta2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    def predict(self, x, batch=256):
        out = []
        for i in range(0, len(x), batch):
            out.append(self.forward(x[i:i + batch]).argmax(axis=1))
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def save(self, path):
        np.savez_compressed(path, **self.p)

    def load(self, path):
        with np.load(path) as z:
            for k in self.p:
                self.p[k] = z[k].astype(np.float32)
        return self


def softmax_xent(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    prob = e / e.sum(axis=1, keepdims=True)
    n = len(y)
    loss = -np.log(prob[np.arange(n), y] + 1e-9).mean()
    d = prob.copy()
    d[np.arange(n), y] -= 1.0
    return loss, d / n
