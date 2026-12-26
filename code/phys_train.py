"""phys_train.py - Phase 5 small models trained here (registry R20-R22), first-pass check (S-train).

    python p5/phys_train.py --model fno      # fno pinn slot_attention
fno             Darcy flow on a 64 x 64 grid (1000 train / 200 test, made here with a sparse finite-difference solver).
                Metric: relative L2 error. Reference: the mean training solution.
pinn            Burgers equation (nu = 0.01 / pi, the example of the paper); exact solution from the Cole-Hopf formula.
                Metric: relative L2 error. Reference: the same network trained on the initial and boundary data only.
slot_attention  Autoencoder on synthetic 64 x 64 scenes with 2-5 coloured shapes on grey, no masks used in training.
                Metric: foreground adjusted Rand index on 320 test scenes. Reference: the network before training.
Pass: the loss falls clearly and the metric is better than the reference. A run cut by the time limit is blocked.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import finish, loss_decreased, make_run, seed  # noqa: E402

NOTES = {
    "fno": "Fourier Neural Operator (Li et al. 2021) from the neuraloperator package, 4 layers, 16 x 16 modes, 32 channels",
    "pinn": "Physics-informed neural network (Raissi et al. 2019), own PyTorch code, 8 x 20 tanh network, 100 initial / "
            "boundary points, 10000 collocation points, Adam",
    "slot_attention": "Slot Attention autoencoder (Locatello et al. 2020), own PyTorch code, 6 slots, 3 iterations, "
                      "spatial broadcast decoder",
}


class Cut(Exception):
    pass


def fit(run, steps, params, lr, loss_fn, warm=100, clip=1.0, final=0.01):
    opt = torch.optim.Adam(params, lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * (final + (1 - final) * 0.5 * (
        1 + np.cos(np.pi * min(1, i / steps)))))
    for i in range(steps):
        loss = loss_fn(i)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        sched.step()
        if run and i % 20 == 0:
            run.log(i, loss=loss.item())
        if run and run.out_of_time() and i < steps - 1:
            raise Cut(f"time limit after {i + 1} of {steps} steps")


# ------------------------------------------------------------------ FNO
def darcy(n, rng, s=64):
    """-div(a grad u) = 1, u = 0 on the border; a in {3, 12} from a thresholded smooth random field."""
    from scipy.fft import idctn
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    k = np.arange(s)
    amp = (np.pi ** 2 * (k[:, None] ** 2 + k[None] ** 2) + 9) ** -1.0
    idx, h = np.arange(s * s).reshape(s, s), 1 / (s + 1)
    A, U = np.empty((n, s, s), np.float32), np.empty((n, s, s), np.float32)
    for j in range(n):
        a = np.where(idctn(amp * rng.normal(size=(s, s)), norm="ortho") > 0, 12.0, 3.0)
        diag, R, C, V = np.zeros((s, s)), [], [], []
        for ax in (0, 1):
            p, q = [slice(None)] * 2, [slice(None)] * 2
            p[ax], q[ax] = slice(0, -1), slice(1, None)
            p, q = tuple(p), tuple(q)
            w = 2 * a[p] * a[q] / (a[p] + a[q])                                    # harmonic mean on the faces
            diag[p] += w
            diag[q] += w
            R += [idx[p].ravel(), idx[q].ravel()]
            C += [idx[q].ravel(), idx[p].ravel()]
            V += [-w.ravel(), -w.ravel()]
            for e in (0, -1):
                b = [slice(None)] * 2
                b[ax] = e
                diag[tuple(b)] += a[tuple(b)]
        M = coo_matrix((np.concatenate(V + [diag.ravel()]), (np.concatenate(R + [idx.ravel()]),
                                                           np.concatenate(C + [idx.ravel()]))), (s * s,) * 2).tocsc()
        A[j], U[j] = a, spsolve(M, np.full(s * s, h * h)).reshape(s, s)
    return A, U


def m_fno(run, a, rng, dev):
    from neuralop.models import FNO
    ntr, nte = (1000, 200) if a.steps > 100 else (40, 20)
    A, U = darcy(ntr + nte, rng)
    A, U = (torch.from_numpy(v)[:, None].to(dev) for v in (A, U))
    A = (A - 7.5) / 4.5
    mu, sd = U[:ntr].mean(0, keepdim=True), U[:ntr].std()
    net = FNO(n_modes=(16, 16), in_channels=1, out_channels=1, hidden_channels=32, n_layers=4).to(dev)
    rel = lambda p, u: ((p - u).flatten(1).norm(dim=1) / u.flatten(1).norm(dim=1)).mean()

    def loss(i):
        k = torch.from_numpy(rng.choice(ntr, min(20, ntr), replace=False)).to(dev)
        return rel(net(A[k]) * sd + mu, U[k])
    fit(run, a.steps or 5000, list(net.parameters()), 2e-3, loss)
    with torch.no_grad():
        p = torch.cat([net(A[i:i + 50]) * sd + mu for i in range(ntr, ntr + nte, 50)])
        v, r = rel(p, U[ntr:]).item(), rel(mu.expand_as(p), U[ntr:]).item()
    return "relative L2 error (lower is better)", v, r, False, f"{ntr} / {nte} problems"


# ------------------------------------------------------------------ PINN
NU = 0.01 / np.pi


def burgers(x, t):
    """Cole-Hopf solution for u(x, 0) = -sin(pi x), Gauss-Hermite quadrature."""
    z, w = np.polynomial.hermite.hermgauss(100)
    y = x[..., None] - np.sqrt(4 * NU * np.maximum(t, 1e-12))[..., None] * z
    e = -np.cos(np.pi * y) / (2 * np.pi * NU)
    f = w * np.exp(e - e.max(-1, keepdims=True))
    return -(np.sin(np.pi * y) * f).sum(-1) / f.sum(-1)


def m_pinn(run, a, rng, dev):
    from scipy.stats import qmc
    def net_():
        L, d = [], 2
        for _ in range(8):
            L += [nn.Linear(d, 20), nn.Tanh()]
            d = 20
        n = nn.Sequential(*L, nn.Linear(20, 1))
        for m in n:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        return n.to(dev)
    t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=dev)
    xi, tb = rng.uniform(-1, 1, 50), rng.uniform(0, 1, 50)
    D = t(np.r_[np.c_[xi, np.zeros(50)], np.c_[rng.choice([-1.0, 1.0], 50), tb]])
    y = t(np.r_[-np.sin(np.pi * xi), np.zeros(50)])[:, None]
    X = t(qmc.LatinHypercube(2, seed=int(rng.integers(1 << 31))).random(10000) * [2, 1] - [1, 0]).requires_grad_(True)

    def physics(net):
        u = net(X)
        g = torch.autograd.grad(u.sum(), X, create_graph=True)[0]
        uxx = torch.autograd.grad(g[:, 0].sum(), X, create_graph=True)[0][:, :1]
        return ((g[:, 1:] + u * g[:, :1] - NU * uxx) ** 2).mean()
    gx, gt = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(0.01, 0.99, 99))
    ex, G = burgers(gx, gt).ravel(), t(np.c_[gx.ravel(), gt.ravel()])

    def err(net):
        with torch.no_grad():
            return float(np.linalg.norm(net(G).cpu().numpy()[:, 0] - ex) / np.linalg.norm(ex))
    steps = a.steps or 20000
    ref = net_()
    fit(None, steps, list(ref.parameters()), 2e-3, lambda i: F.mse_loss(ref(D), y))
    net = net_()
    fit(run, steps, list(net.parameters()), 2e-3, lambda i: F.mse_loss(net(D), y) + physics(net))
    return "relative L2 error (lower is better)", err(net), err(ref), False, "256 x 99 evaluation points"


# ------------------------------------------------------------------ Slot Attention
PAL = np.array([[230, 40, 40], [40, 200, 60], [50, 80, 230], [240, 210, 40], [220, 60, 220], [40, 210, 220], [240, 240, 240]])


def scenes(n, rng, s=64):
    """Images (n, 3, s, s) in [-1, 1] and object ids (0 = background). Later objects cover earlier ones."""
    yy, xx = np.indices((s, s))
    im, ids = np.full((n, s, s, 3), 90.0, np.float32), np.zeros((n, s, s), np.int64)
    for i in range(n):
        for k in range(1, int(rng.integers(2, 6)) + 1):
            c, r, kind = rng.uniform(10, s - 10, 2), rng.uniform(6, 11), rng.integers(3)
            dy, dx = yy - c[0], xx - c[1]
            m = dy ** 2 + dx ** 2 < r * r if kind == 0 else np.maximum(abs(dy), abs(dx)) < r * 0.85 if kind == 1 else \
                (dy < r * 0.7) & (dy > 2 * abs(dx) - r)
            im[i][m], ids[i][m] = PAL[rng.integers(len(PAL))], k
    return torch.from_numpy(im / 127.5 - 1).permute(0, 3, 1, 2), ids


class Pos(nn.Module):
    def __init__(self, d, s):
        super().__init__()
        g = torch.linspace(0, 1, s)
        y, x = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("g", torch.stack([y, x, 1 - y, 1 - x], -1))
        self.fc = nn.Linear(4, d)

    def forward(self, x):                                                         # B D H W
        return x + self.fc(self.g).permute(2, 0, 1)


class SlotAE(nn.Module):
    def __init__(self, k=6, d=64):
        super().__init__()
        self.k, self.d = k, d
        c = lambda i: nn.Sequential(nn.Conv2d(i, d, 5, padding=2), nn.ReLU())
        self.enc = nn.Sequential(c(3), c(d), c(d), c(d), Pos(d, 64))
        self.pre = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.mu, self.ls = nn.Parameter(torch.randn(1, 1, d) * 0.1), nn.Parameter(torch.zeros(1, 1, d) - 1)
        self.q, self.kk, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.gru, self.ns, self.nm = nn.GRUCell(d, d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, d))
        up = lambda: nn.Sequential(nn.ConvTranspose2d(d, d, 5, 2, 2, 1), nn.ReLU())
        self.dec = nn.Sequential(Pos(d, 8), up(), up(), up(), c(d), nn.Conv2d(d, 4, 3, padding=1))

    def forward(self, x):
        b = len(x)
        f = self.pre(self.enc(x).flatten(2).transpose(1, 2))
        K, V = self.kk(f), self.v(f)
        s = self.mu + self.ls.exp() * torch.randn(b, self.k, self.d, device=x.device)
        for _ in range(3):
            p = s
            at = (torch.einsum("bnd,bkd->bnk", K, self.q(self.ns(s))) / self.d ** 0.5).softmax(-1) + 1e-8
            u = torch.einsum("bnk,bnd->bkd", at / at.sum(1, keepdim=True), V)
            s = self.gru(u.reshape(-1, self.d), p.reshape(-1, self.d)).view(b, self.k, self.d)
            s = s + self.mlp(self.nm(s))
        o = self.dec(s.reshape(-1, self.d, 1, 1).expand(-1, -1, 8, 8)).view(b, self.k, 4, 64, 64)
        m = o[:, :, 3:].softmax(1)
        return (o[:, :, :3] * m).sum(1), m[:, :, 0]


def m_slot(run, a, rng, dev):
    from sklearn.metrics import adjusted_rand_score
    steps, bs = a.steps or 15000, 32
    n = 20000 if a.steps == 0 else 256
    X, _ = scenes(n, rng)
    X = (X * 127.5 + 127.5).round().to(torch.uint8)
    Xt, It = scenes(320 if a.steps == 0 else 32, np.random.default_rng(12345))
    net = SlotAE().to(dev)

    def ari():
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xt), 32):
                seg = net(Xt[i:i + 32].to(dev))[1].argmax(1).cpu().numpy()
                out += [adjusted_rand_score(g[g > 0], p[g > 0]) for g, p in zip(It[i:i + 32], seg) if g.max() > 1]
        net.train()
        return float(np.mean(out))
    ref = ari()

    def loss(i):
        x = X[torch.from_numpy(rng.integers(n, size=bs))].to(dev).float() / 127.5 - 1
        return F.mse_loss(net(x)[0], x)
    fit(run, steps, list(net.parameters()), 4e-4, loss, warm=min(1000, steps))
    return "foreground ARI", ari(), ref, True, f"{n} training scenes, batch {bs}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=0, help="0 = the fixed budget of the model (fno 5000, pinn 20000, slots 15000)")
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    rng = np.random.default_rng(seed())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = make_run(f"phys_{a.model}", "PHYS", "S-train", a.max_min)
    if a.model == "fno" and a.steps == 0:
        a.steps = 5000
    try:
        met, v, r, up, extra = {"fno": m_fno, "pinn": m_pinn, "slot_attention": m_slot}[a.model](run, a, rng, dev)
    except Cut as e:
        finish(run, "blocked", f"{e} (GPU shared?), run again", notes=NOTES[a.model])
        print(f"phys_{a.model}: blocked, {e}")
        return
    except ImportError as e:
        finish(run, "blocked", f"install: {e}", notes=NOTES[a.model])
        print(f"phys_{a.model}: blocked, {e}")
        return
    conv = loss_decreased(run)
    ok = conv and (v > r if up else v < r)
    finish(run, "pass" if ok else "fail", "converged, better than the reference" if ok else
           ("no loss decrease" if not conv else "not better than the reference"), met, round(v, 5), round(r, 5),
           f"{NOTES[a.model]}; {extra}")
    print(f"phys_{a.model}: {'pass' if ok else 'fail'} {met} {v:.4f} (reference {r:.4f}) | {extra}")


if __name__ == "__main__":
    main()
