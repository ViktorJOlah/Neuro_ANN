"""The Standard's full staged training pipeline, from scratch, on one cell's real Allen recording.

Run from "Isolated L2_3 circuit/" (each stage reads the previous stage's output, so it can be resumed):
    python experiments/standard_pipeline/pipeline.py --cell 521409057 --stage izh       # 1
    ... --stage frontend   # 2      ... --stage spike    # 3      ... --stage branches  # 4
    ... --stage ls         # 5      ... --stage isi      # 6      ... --stage export    # Standard-format folder + test predictions

This is the exact sequence that produced the Standard (cell 487661754, NEURON sims), with the same model
classes, losses, optimisers, step counts and Nelder-Mead settings, imported from the original scripts:
  1 izh       experiments/izhikevich_subthreshold/run.py --variant spiking: Izhikevich layer alone on spike-free
              square + noise; steady-state I-V least squares with the rheobase pinned to the cell's, grid over
              time_scale and a, then 600 Adam steps (batch 32) on V0, Vs, a, time_scale; best validation kept.
  2 frontend  experiments/current_window/run.py --model cnnlstm: CNN-LSTM on the 64 ms current window -> Izhikevich
              input, closed loop over whole subthreshold traces (square, noise, ramp pooled), Vm MSE after 200 ms,
              600 Adam steps (batch 16), best validation kept.
  3 spike     experiments/spiking/spiking.py: front end frozen, Nelder-Mead (250) on V_th, c, d; 384 segments of
              300 ms clamp + 1000 ms free; loss clipped Vm + van Rossum (10 ms) + 0.1 count, normalised.
  4 branches  experiments/conductance_branches/spiking_branches.py --fast-k: NaTs+Nap, Ca->SK (SK pinned at 1),
              Kv3.1, BK; Nelder-Mead (500, adaptive) from 3 starts on 11 parameters; 256 segments, 1000 ms clamp,
              a quarter spike-free.
  5 ls        experiments/conductance_branches/fit_currents.py --slow: invert the Izhikevich layer along the recorded
              Vm, bounded weighted least squares for 7 branch scales + bias + d (-50..-40 mV weighted 5x), then
              Nelder-Mead (150) on V_th, c, bias on the free-running spike loss.
  6 isi       fit_currents.py --keep-base --isi-loss 1.0: the same Nelder-Mead plus the first-ISI term.

Adaptations forced by real data (everything else is unchanged):
  * Data: the cell's training sweeps (real_cells split: Long Square, Noise 1, two Ramps; ~1.9 min). Subthreshold
    pool for stages 1-2 = spike-free Long Squares + the stretch of every spiking sweep up to 10 ms before its first
    spike, cut into <= 3000 ms pieces (63 ms current history kept); validation = 2 spike-free squares + one
    Noise 1 sweep's pre-spike stretch (stage 1-2 checkpoint choice only; stages 3-6 use every training sweep).
  * Stage 1 uses square + noise as the original (no ramp); stage 2 adds ramp as the original.
  * Rheobase pinned to the cell's measured one (lowest spiking training Long Square).
  * The original drew segments without replacement from hundreds of sims; with ~13 spiking sweeps they are drawn
    with replacement (random start each time).
  * "Strong steps" for the first-ISI term: the original used >= 180 pA = 2.15 x its rheobase. This cell's largest
    step is 1.67 x rheobase, so the term uses the training steps >= 1.25 x rheobase.
  * No NEURON block references exist for a real cell, so the SK/Kv/BK block tests are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from scipy.optimize import lsq_linear, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
sys.path.insert(0, os.path.join(EXP, "conductance_branches"))
import fit_currents as fc  # noqa: E402  (also imports spiking_branches, spiking, current_window, base)

sb, sp, fs, base = fc.sb, fc.sp, fc.fs, fc.base
cw = sp.cw
RC = os.path.join(EXP, "real_cells")
CHUNK, SKIP = 3000, base.SKIP_MS
STRONG_X_RHEO = 1.25
VAL_SQUARES = (33, 44)


# ------------------------------------------------------------------ data
def load_sweeps(cell):
    meta = json.load(open(os.path.join(RC, "data", cell, "dataset.json")))
    z = np.load(os.path.join(RC, "data", cell, "sweeps_1ms.npz"))
    out = []
    for r in meta["sweeps"]:
        k = f"s{r['sweep']}"
        V = z[k + "_V"].astype(np.float32)
        S = fs.gt_spikes(V[None])[0]
        out.append(dict(r, I=z[k + "_I"].astype(np.float32), V=V, first=int(np.flatnonzero(S)[0]) if S.any() else None))
    return out


def rheobase(train):
    return min(s["amp_pA"] for s in train if s["protocol"] == "square" and s["amp_pA"] > 0 and s["n_spikes"] > 0)


def sub_pieces(s):
    """Subthreshold pieces of one sweep: from the start to 10 ms before the first spike, cut into <= CHUNK ms
    pieces. Each piece carries 63 ms of real current history in front (I_ext) so the window is exact."""
    end = len(s["V"]) if s["first"] is None else s["first"] - 10
    out, st = [], 0
    while end - st >= 600:
        L = min(CHUNK, end - st)
        pre = s["I"][max(0, st - 63):st]
        pre = np.concatenate([np.full(63 - len(pre), s["I"][0], np.float32), pre])
        out.append(dict(Iext=np.concatenate([pre, s["I"][st:st + L]]), V=s["V"][st:st + L], proto=s["protocol"],
                        sweep=s["sweep"], start=st))
        st += CHUNK - SKIP
    return out


def sub_pools(train_sweeps):
    tr, va = [], []
    val_noise = [s["sweep"] for s in train_sweeps if s["protocol"] == "noise"][-1]
    for s in train_sweeps:
        is_val = s["sweep"] in VAL_SQUARES or s["sweep"] == val_noise
        (va if is_val else tr).extend(sub_pieces(s))
    return tr, va


def pad_stack(pieces, key, T, ext=0):
    return np.stack([np.pad(p[key], (0, T + ext - len(p[key])), mode="edge") for p in pieces]).astype(np.float32)


def spiking_sets(sweeps):
    """sets[(protocol, split)] = dict(I, V, n_spikes): equal-length arrays per protocol (ramps cropped to the shortest)."""
    sets = {}
    for split in ("train", "test"):
        for pr in sp.PROTOS:
            ss = [s for s in sweeps if s["split"] == split and s["protocol"] == pr]
            T = min(len(s["I"]) for s in ss)
            I = np.stack([s["I"][:T] for s in ss]); V = np.stack([s["V"][:T] for s in ss])
            sets[(pr, split)] = dict(I=I, V=V, n_spikes=fs.gt_spikes(V).sum(1), sweeps=[s["sweep"] for s in ss])
    return sets


def draw_segments(pool, rng, n):
    """As spiking.draw_segments, with replacement (few sweeps)."""
    L = sp.SEG_CLAMP + sp.SEG_FREE
    keys = [(pr, i) for pr in sp.PROTOS for i in np.flatnonzero(pool[pr]["n"] > 0) if pool[pr]["V"].shape[1] >= L]
    cols = [[], [], [], []]
    for j in rng.integers(len(keys), size=n):
        pr, i = keys[j]
        t0 = rng.integers(0, pool[pr]["V"].shape[1] - L + 1)
        for c_, k in zip(cols, ("x", "V", "S", "M")):
            c_.append(pool[pr][k][i, t0:t0 + L])
    return [tf.constant(np.stack(c_)) for c_ in cols]


def draw_mixed(pool, rng, n, frac_free=0.25):
    """As spiking_branches.draw_mixed, with replacement."""
    n_free = int(round(frac_free * n))
    spk = draw_segments(pool, rng, n - n_free)
    L = sp.SEG_CLAMP + sp.SEG_FREE
    keys = [(pr, i) for pr in ("square", "noise") for i in np.flatnonzero(pool[pr]["n"] == 0)]
    cols = [[], [], [], []]
    for j in rng.integers(len(keys), size=n_free):
        pr, i = keys[j]
        t0 = rng.integers(0, pool[pr]["V"].shape[1] - L + 1)
        for c_, k in zip(cols, ("x", "V", "S", "M")):
            c_.append(pool[pr][k][i, t0:t0 + L])
    return [tf.concat([a_, tf.constant(np.stack(c_))], 0) for a_, c_ in zip(spk, cols)]


# ------------------------------------------------------------------ stage 1: Izhikevich alone
def stage_izh(cell, out, sweeps, args):
    train = [s for s in sweeps if s["split"] == "train"]
    rheo = rheobase(train)
    base.RHEOBASE_PA = float(rheo)
    tr, va = sub_pools(train)
    # as the original: square + noise only, whole spike-free traces
    sq_free = [s for s in train if s["protocol"] == "square" and s["n_spikes"] == 0 and s["sweep"] not in VAL_SQUARES]
    sets = {("square", "train"): dict(I=np.stack([s["I"] for s in sq_free]), V=np.stack([s["V"] for s in sq_free]),
                                      ids=np.array([s["sweep"] for s in sq_free]))}
    init = base.steady_state_init(sets, "spiking")
    # time_init on every spike-free training square (the original drew 32 of hundreds)
    s = sets[("square", "train")]
    best = (np.inf, None)
    for ts in np.logspace(-3, 0.5, 15):
        for a in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            q = dict(init, time_scale=float(ts), a=a, c=-65.0, d=8.0, dt=1.0, n_substeps=2)
            with np.errstate(all="ignore"):
                e = np.nanmean((base.simulate_np(s["I"], q) - s["V"])[:, SKIP:] ** 2)
            if np.isfinite(e) and e < best[0]:
                best = (e, dict(time_scale=float(ts), a=a))
    init.update(best[1])
    print("init", init, "rheobase model %.1f pA (cell %.0f pA)" % (base.rheobase_pA(init), rheo), flush=True)

    noise_tr = [p for p in tr if p["proto"] == "noise"]
    noise_va = [p for p in va if p["proto"] == "noise"]
    Tn = min(len(p["V"]) for p in noise_tr + noise_va)
    pools = {("square", "train"): sets[("square", "train")],
             ("noise", "train"): dict(I=np.stack([p["Iext"][63:63 + Tn] for p in noise_tr]), V=np.stack([p["V"][:Tn] for p in noise_tr])),
             ("square", "val"): dict(I=np.stack([x["I"] for x in train if x["sweep"] in VAL_SQUARES]),
                                     V=np.stack([x["V"] for x in train if x["sweep"] in VAL_SQUARES])),
             ("noise", "val"): dict(I=np.stack([p["Iext"][63:63 + Tn] for p in noise_va]), V=np.stack([p["V"][:Tn] for p in noise_va]))}
    model = base.Readout(init, ("V0", "Vs", "a", "time_scale"))
    model(tf.zeros((1, 10)))
    floor = {"I0": 1.0, "V0": 1.0}
    opts = {v.name: keras.optimizers.Adam(0.01 * max(abs(float(np.ravel(v.numpy())[0])), floor.get(v.name, 1e-3)))
            for v in model.trainable_variables}
    for v in model.trainable_variables:
        opts[v.name].build([v])

    @tf.function(reduce_retracing=True)
    def step(I, V):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(model(I)[:, SKIP:] - V[:, SKIP:]))
        grads = tape.gradient(loss, model.trainable_variables)
        for g, v in zip(grads, model.trainable_variables):
            g = tf.where(tf.math.is_finite(g), g, tf.zeros_like(g))
            opts[v.name].apply([tf.clip_by_norm(g, 100.0)], [v])
        return loss

    def val_loss():
        tot, n = 0.0, 0
        for pr in ("square", "noise"):
            q = pools[(pr, "val")]
            p = model(tf.constant(q["I"])).numpy()
            tot += np.sum((p - q["V"])[:, SKIP:] ** 2); n += p[:, SKIP:].size
        return float(np.sqrt(tot / n))

    rng = np.random.default_rng(0)
    tf.random.set_seed(0)
    w_sq = pools[("square", "train")]["I"].size
    w_no = pools[("noise", "train")]["I"].size
    hist, best_v, best_w, t0 = [], np.inf, None, time.time()
    for it in range(args.iters + 1):
        if it % 25 == 0:
            vl = val_loss()
            if vl < best_v:
                best_v, best_w = vl, [v.numpy() for v in model.weights]
            hist.append(dict(iter=it, val_rmse_mV=vl, **base.params_of(model)))
            print(f"izh it {it:4d}  val RMSE {vl:7.3f} mV  {time.time()-t0:.0f}s", flush=True)
        if it == args.iters:
            break
        pr = "square" if rng.random() < w_sq / (w_sq + w_no) else "noise"
        q = pools[(pr, "train")]
        b = rng.choice(len(q["I"]), min(32, len(q["I"])), replace=False)
        step(tf.constant(q["I"][b]), tf.constant(q["V"][b]))
    for v, w in zip(model.weights, best_w):
        v.assign(w)
    p = base.params_of(model)
    p["rheobase_pA"] = base.rheobase_pA(p)
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    json.dump(dict(init=init, params=p, best_val_rmse_mV=best_v, cell_rheobase_pA=rheo,
                   n_traces={f"{k[0]}_{k[1]}": len(v["I"]) for k, v in pools.items()}),
              open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print("izh done", p, "best val RMSE %.3f mV" % best_v, flush=True)


# ------------------------------------------------------------------ stage 2: CNN-LSTM front end
class FrontEnd(cw.CurrentWindowIzhikevich):
    """current_window.run's model; the window gets the piece's real 63 ms current history (I_ext)."""

    def current_ext(self, Iext):
        I = Iext[:, 63:]
        lin = (self.g * (I + self.I0))[..., None]
        win = tf.signal.frame(Iext, 64, 1, axis=1)
        B, T = tf.shape(I)[0], tf.shape(I)[1]
        y = self.net(tf.reshape(win, (-1, 64, 1)) / cw.I_SCALE)
        return lin + tf.reshape(y, (B, T, 1))

    def call_ext(self, Iext):
        return self.izh(self.current_ext(Iext))[..., 0] * self.Vs + self.V0


def build_front_end(out_dir):
    init = json.load(open(os.path.join(out_dir, "izh", "metrics.json")))["params"]
    m = FrontEnd(init, "cnnlstm")
    m(tf.zeros((1, 10)))
    return m


def stage_frontend(cell, out, sweeps, args):
    train = [s for s in sweeps if s["split"] == "train"]
    tr, va = sub_pools(train)
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    m = build_front_end(os.path.dirname(out))
    opts = {}
    for v in m.trainable_variables:
        lr = 1e-3 if "net" in v.path.split("/")[:-1] else 0.005 * max(abs(float(np.ravel(v.numpy())[0])),
                                                                         {"V0": 1.0, "I0": 1.0}.get(v.name, 1e-3))
        opts[v.path] = keras.optimizers.Adam(lr)
        opts[v.path].build([v])

    @tf.function(reduce_retracing=True)
    def step(Ie, V, M):
        with tf.GradientTape() as tape:
            e = tf.square(m.call_ext(Ie)[:, SKIP:] - V[:, SKIP:]) * M[:, SKIP:]
            loss = tf.reduce_sum(e) / tf.reduce_sum(M[:, SKIP:])
        grads = tape.gradient(loss, m.trainable_variables)
        for g, v in zip(grads, m.trainable_variables):
            g = tf.where(tf.math.is_finite(g), g, tf.zeros_like(g))
            opts[v.path].apply([tf.clip_by_norm(g, 100.0)], [v])
        return loss

    T_max = max(len(p["V"]) for p in tr + va)
    P_I = np.stack([np.pad(p["Iext"], (0, T_max + 63 - len(p["Iext"])), mode="edge") for p in tr]).astype(np.float32)
    P_V = pad_stack(tr, "V", T_max)
    P_M = np.stack([np.arange(T_max) < len(p["V"]) for p in tr]).astype(np.float32)
    V_I = np.stack([np.pad(p["Iext"], (0, T_max + 63 - len(p["Iext"])), mode="edge") for p in va]).astype(np.float32)
    V_V = pad_stack(va, "V", T_max)
    V_M = np.stack([np.arange(T_max) < len(p["V"]) for p in va]).astype(np.float32)
    print(f"training pool: {len(tr)} pieces ({sum(len(p['V']) for p in tr)/6e4:.2f} min), val {len(va)}, "
          f"padded to {T_max} ms; protocols {pd.Series([p['proto'] for p in tr]).value_counts().to_dict()}", flush=True)

    def val_rmse():
        tot, n = 0.0, 0
        for k in range(0, len(V_I), 8):
            e = ((m.call_ext(tf.constant(V_I[k:k + 8])).numpy() - V_V[k:k + 8]) ** 2 * V_M[k:k + 8])[:, SKIP:]
            tot, n = tot + e.sum(), n + V_M[k:k + 8, SKIP:].sum()
        return float(np.sqrt(tot / n))

    hist, best, best_w, t0 = [], np.inf, None, time.time()
    batch = min(16, len(tr))
    for it in range(args.iters + 1):
        if it % 50 == 0:
            vl = val_rmse()
            if vl < best:
                best, best_w = vl, [v.numpy() for v in m.weights]
            hist.append(dict(iter=it, val_rmse_mV=vl))
            print(f"frontend it {it:4d}  val RMSE {vl:7.3f} mV  {time.time()-t0:.0f}s", flush=True)
        if it == args.iters:
            break
        b = np.sort(rng.choice(len(tr), batch, replace=False))
        step(tf.constant(P_I[b]), tf.constant(P_V[b]), tf.constant(P_M[b]))
    for v, w in zip(m.weights, best_w):
        v.assign(w)
    m.save_weights(os.path.join(out, "model.weights.h5"))
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    json.dump(dict(params=cw.seq.params_of(m), best_val_rmse_mV=best, n_pieces=dict(train=len(tr), val=len(va))),
              open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print("frontend done, best val RMSE %.3f mV" % best, flush=True)


def front_end_x(out_dir, sets):
    """Frozen front-end current for every spiking set (cached)."""
    cache = os.path.join(out_dir, "frontend", "x_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return {(pr, s): z[f"{pr}_{s}"] for pr in sp.PROTOS for s in ("train", "test")}
    m = build_front_end(out_dir)
    m.load_weights(os.path.join(out_dir, "frontend", "model.weights.h5"))
    xs = {k: sp.input_current(m, v["I"]) for k, v in sets.items()}
    np.savez(cache, **{f"{pr}_{s}": v for (pr, s), v in xs.items()})
    return xs


def frozen_params(out_dir):
    return json.load(open(os.path.join(out_dir, "frontend", "metrics.json")))["params"]


def terms_fn(cell, K, C):
    @tf.function
    def terms(X, V, S, M):
        vm, s = cell.run(X, V, S, M, C)
        vm, s, V, S = vm[:, C:], s[:, C:], V[:, C:], S[:, C:]
        return tf.stack([tf.reduce_mean(tf.square(tf.minimum(vm, sp.V_CLIP) - tf.minimum(V, sp.V_CLIP))),
                         tf.reduce_mean(tf.square(sp.smooth(s, K) - sp.smooth(S, K))),
                         tf.reduce_mean(tf.square(tf.reduce_sum(s, 1) - tf.reduce_sum(S, 1)))])

    def batched(seg, chunk=96):
        n = int(seg[0].shape[0])
        return np.sum([terms(*(a_[k:k + chunk] for a_ in seg)).numpy() * min(chunk, n - k) for k in range(0, n, chunk)], 0) / n
    return batched


def test_eval(cell, test, out):
    preds, res = sp.evaluate(cell, test)
    json.dump(res, open(os.path.join(out, "test_eval.json"), "w"), indent=1)
    print(json.dumps({pr: {q: round(v, 3) for q, v in r["cont"].items()} for pr, r in res.items()}), flush=True)
    return res


# ------------------------------------------------------------------ stage 3: spike layer (V_th, c, d)
def stage_spike(cell_id, out, sweeps, args):
    od = os.path.dirname(out)
    sets = spiking_sets(sweeps)
    xs = front_end_x(od, sets)
    train, test = (sp.pools({k: v for k, v in sets.items()}, xs, s) for s in ("train", "test"))
    p = frozen_params(od)
    old = sp.SEG_CLAMP
    sp.SEG_CLAMP = 300                       # spiking.py's own clamp (spiking_branches sets 1000 on import)
    cell = sp.SpikingCell(p)
    K = sp.gauss_kernel()
    tseg = draw_segments(train, np.random.default_rng(0), 384)
    batched = terms_fn(cell, K, sp.SEG_CLAMP)
    set_q = lambda q: (cell.V_th.assign(q[0]), cell.c_mV.assign(q[1]), cell.d.assign(q[2]))
    q0 = np.array([sp.INIT["V_th"], sp.INIT["c_mV"], sp.INIT["d"]])
    set_q(q0)
    norm = np.maximum(batched(tseg), 1e-6)
    w = np.array([1.0, sp.W_SPIKE, sp.W_COUNT]) / norm
    hist, t0 = [], time.time()

    def objective(q):
        set_q(q)
        tv = batched(tseg)
        loss = float(np.sum(w * tv)) if np.all(np.isfinite(tv)) else 1e6
        hist.append(dict(eval=len(hist), loss=loss, vm=tv[0], vr=tv[1], count=tv[2], V_th=q[0], c_mV=q[1], d=q[2]))
        if len(hist) % 10 == 1:
            print(f"spike eval {len(hist):4d} loss {loss:.4f}  q {np.round(q, 2)}  {time.time()-t0:.0f}s", flush=True)
        return loss

    simplex = np.array([q0, q0 + [2, 0, 0], q0 + [0, 4, 0], q0 + [0, 0, 4]])
    o = minimize(objective, q0, method="Nelder-Mead",
                 options=dict(maxfev=args.evals or 250, xatol=0.02, fatol=1e-4, initial_simplex=simplex))
    set_q(o.x)
    trained = dict(V_th=float(o.x[0]), c_mV=float(o.x[1]), d=float(o.x[2]))
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    res = test_eval(cell, test, out)
    json.dump(dict(trained=trained, frozen=p, loss_norm=norm.tolist(), train_loss=float(o.fun), eval=res),
              open(os.path.join(out, "metrics.json"), "w"), indent=2)
    sp.SEG_CLAMP = old
    print("spike done", trained, flush=True)


# ------------------------------------------------------------------ stage 4: branches (spiking_branches --fast-k)
def stage_branches(cell_id, out, sweeps, args):
    od = os.path.dirname(out)
    sets = spiking_sets(sweeps)
    xs = front_end_x(od, sets)
    train, test = (sp.pools(sets, xs, s) for s in ("train", "test"))
    p = frozen_params(od)
    st1 = json.load(open(os.path.join(od, "spike", "metrics.json")))["trained"]
    fixed = dict(ln_s_sk=0.0, **sb.SLOW_OFF, **sb.TH_OFF)
    fit = [k for k in sb.NAMES if k not in fixed]
    cell = sb.BranchCell(p, dict(st1, **sb.STARTS[0]))
    K = sp.gauss_kernel()
    tseg = draw_mixed(train, np.random.default_rng(0), 256)
    batched = terms_fn(cell, K, sp.SEG_CLAMP)
    edges = (cell.na_on, cell.sk_on, cell.kv_on, cell.bk_on, cell.kp_on, cell.im_on, cell.ih_on)
    for e_ in edges:
        e_.assign(0.0)
    cell.set(dict(st1, b_na=0.0, b_sk=0.0, b_kv=0.0, b_bk=0.0, b_kp=0.0, b_im=0.0, b_ih=0.0))
    norm = np.maximum(batched(tseg), 1e-6)
    for e_ in edges:
        e_.assign(1.0)
    w = np.array([1.0, sp.W_SPIKE, sp.W_COUNT]) / norm
    print("stage-1 terms: Vm %.2f mV^2, vR %.4f, count %.2f" % tuple(norm), flush=True)
    hist, best, t0 = [], [np.inf, None], time.time()

    def objective(q):
        vals = {**dict(zip(fit, map(float, q))), **fixed}
        cell.set(vals)
        tv = batched(tseg)
        loss = float(np.sum(w * tv)) if np.all(np.isfinite(tv)) else 1e6
        hist.append(dict(eval=len(hist), loss=loss, vm=tv[0], vr=tv[1], count=tv[2], **vals))
        if loss < best[0]:
            best[0], best[1] = loss, vals
        if len(hist) % 50 == 1:
            print(f"branches eval {len(hist):5d} loss {loss:.4f} best {best[0]:.4f}  {time.time()-t0:.0f}s", flush=True)
        return loss

    for j, stt in enumerate(sb.STARTS):
        v0 = {**st1, **stt, **fixed}
        q0 = np.array([v0[k] for k in fit])
        simplex = np.vstack([q0] + [q0 + np.eye(len(fit))[i] * sb.STEP[k] for i, k in enumerate(fit)])
        o = minimize(objective, q0, method="Nelder-Mead",
                     options=dict(maxfev=args.evals or 500, xatol=1e-3, fatol=1e-4, initial_simplex=simplex, adaptive=True))
        print(f"start {j}: loss {o.fun:.4f} ({o.nfev} evals); best {best[0]:.4f}", flush=True)
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    fitted = best[1]
    cell.set(fitted)
    res = test_eval(cell, test, out)
    json.dump(dict(trained=fitted, scales={k: float(np.exp(fitted[k])) for k in sb.NAMES if k.startswith("ln_")},
                   frozen=p, loss_norm_stage1=norm.tolist(), fixed=fixed, eval=res),
              open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print("branches done", {k: round(v, 3) for k, v in fitted.items()}, flush=True)


# ------------------------------------------------------------------ stages 5-6: fit_currents --slow, then --isi-loss
def stage_currents(cell_id, out, sweeps, args, isi):
    od = os.path.dirname(out)
    sets = spiking_sets(sweeps)
    xs = front_end_x(od, sets)
    train, test = (sp.pools(sets, xs, s) for s in ("train", "test"))
    r = json.load(open(os.path.join(od, "ls" if isi else "branches", "metrics.json")))
    cell = sb.BranchCell(r["frozen"], r["trained"])
    g = float(r["frozen"]["g"])
    br = fc.BR + fc.SLOW_BR
    t0 = time.time()

    def design(split, rng, per):
        A, y, w = [], [], []
        for pr in sp.PROTOS:
            s = sets[(pr, split)]
            I, V, x = s["I"], s["V"], xs[(pr, split)].astype(np.float32)
            c = fc.components(cell, x, I, V)
            lhs = c["z"] + c["u0"] - x
            rr, cc = np.nonzero(c["w"])
            if len(rr) > per:
                j = rng.choice(len(rr), per, replace=False); rr, cc = rr[j], cc[j]
            cols = [g * c["cur"][k][rr, cc] for k in br] + [np.full(len(rr), g), -c["u1"][rr, cc]]
            A.append(np.stack(cols, 1)); y.append(lhs[rr, cc]); w.append(c["w"][rr, cc])
            print(f"  {pr} {split}: {len(rr)} samples  {time.time()-t0:.0f}s", flush=True)
        return np.concatenate(A), np.concatenate(y), np.concatenate(w)

    old = {**sb.FAST_K_OFF, **sb.SLOW_OFF, **r["trained"]}
    if not isi:
        A, y, w = design("train", np.random.default_rng(0), 400000)
        sw = np.sqrt(w)
        sol = lsq_linear(A * sw[:, None], y * sw, bounds=([0] * len(br) + [-np.inf, -20.0], [np.inf] * len(br) + [np.inf, 40.0]))
        scales, b_all, d = dict(zip(br, sol.x[:len(br)])), sol.x[-2], sol.x[-1]
        old_vec = np.array([np.exp(old[f"ln_s_{k}"]) for k in br] + [sum(old.get(f"b_{k}", 0.0) for k in br), old["d"]])
        rms = lambda vec: float(np.sqrt(np.sum(w * (A @ vec - y) ** 2) / np.sum(w)))
        print("LS solution:", {**{f"s_{k}": round(float(v), 3) for k, v in scales.items()}, "b": round(float(b_all), 2),
                               "d": round(float(d), 3)}, "weighted RMS base %.3f -> LS %.3f" % (rms(old_vec), rms(sol.x)), flush=True)
        lg = lambda v_: float(np.log(max(v_, 1e-12)))
        vals = {**old, **{f"ln_s_{k}": lg(v) for k, v in scales.items()}, **{f"b_{k}": 0.0 for k in br},
                "b_na": float(b_all), "d": float(d)}
        ls_info = dict(ls_solution=sol.x.tolist(), ls_rms=dict(base=rms(old_vec), ls=rms(sol.x)))
    else:                                     # --keep-base
        vals, ls_info = dict(old), {}
    cell.set(vals)

    K = sp.gauss_kernel()
    tseg = draw_mixed(train, np.random.default_rng(0), 192)
    batched = terms_fn(cell, K, sp.SEG_CLAMP)
    norm = np.array(json.load(open(os.path.join(od, "branches", "metrics.json")))["loss_norm_stage1"])
    wl = np.array([1.0, sp.W_SPIKE, sp.W_COUNT]) / norm
    ISI_END, ISI_CAP = 800, 300.0
    isi_w = 1.0 if isi else 0.0
    if isi:
        sq = sets[("square", "train")]
        rheo = rheobase([s for s in sweeps if s["split"] == "train"])
        strong = np.flatnonzero((sq["I"][:, 1000] >= STRONG_X_RHEO * rheo) & (sq["n_spikes"] > 1))
        Vq = sq["V"][strong, :ISI_END]
        xq = xs[("square", "train")][strong, :ISI_END].astype(np.float32)
        Sq, Mq = sp.gt_masks(Vq)

        def first_isi(spk):
            t_ = np.flatnonzero(spk[500:]); return float(t_[1] - t_[0]) if len(t_) > 1 else ISI_CAP
        isi_gt = np.array([first_isi(Sq[i] > 0.5) for i in range(len(Sq))])
        frun = tf.function(cell.run)
        print(f"first-ISI term: {len(strong)} strong steps ({sq['I'][strong, 1000].round().tolist()} pA), "
              f"recorded first ISIs {isi_gt.tolist()} ms", flush=True)

    def isi_term():
        _, s_ = frun(tf.constant(xq), tf.constant(Vq), tf.constant(Sq), tf.constant(Mq), tf.constant(base.SEED_MS), tf.constant(False))
        s_ = s_.numpy() > 0.5
        m_ = np.array([first_isi(s_[i]) for i in range(len(s_))])
        return float(np.mean(((m_ - isi_gt) / isi_gt) ** 2)), float(np.median(m_)), m_.tolist()

    free = ["V_th", "c_mV", "b_na"]
    nm_step = dict(V_th=1.5, c_mV=3.0, b_na=3.0)
    hist = []

    def obj(q):
        qd = dict(zip(free, map(float, q)))
        cell.set({**vals, **qd})
        if q[1] > q[0] - 3.0:
            return 1e3 + float(q[1] - q[0])
        tv = batched(tseg)
        loss = float(np.sum(wl * tv)) if np.all(np.isfinite(tv)) else 1e6
        it = isi_term() if isi else (0.0, np.nan, [])
        loss += isi_w * it[0]
        hist.append(dict(loss=loss, **qd, vm=tv[0], vr=tv[1], count=tv[2], isi_err=it[0], isi_med=it[1]))
        if len(hist) % 25 == 1:
            print(f"  NM {len(hist)} loss {loss:.4f} {({k: round(v, 2) for k, v in qd.items()})} isi {it[1]}  {time.time()-t0:.0f}s", flush=True)
        return loss

    q0 = np.array([vals[k] for k in free])
    simplex = np.vstack([q0] + [q0 + np.eye(3)[i] * nm_step[k] for i, k in enumerate(free)])
    o = minimize(obj, q0, method="Nelder-Mead", options=dict(maxfev=args.evals or 150, xatol=1e-2, fatol=1e-4, initial_simplex=simplex))
    vals.update(dict(zip(free, map(float, o.x))))
    cell.set(vals)
    extra = {}
    if isi:
        e, med, per = isi_term()
        extra = dict(first_isi_model_ms=per, first_isi_recorded_ms=isi_gt.tolist())
        print("first ISI model", per, "recorded", isi_gt.tolist(), flush=True)
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    res = test_eval(cell, test, out)
    json.dump(dict(trained=vals, frozen=r["frozen"], loss_norm_stage1=norm.tolist(), train_spike_loss=float(o.fun),
                   eval=res, **ls_info, **extra), open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print("done", {k: round(v, 3) for k, v in vals.items()}, flush=True)


# ------------------------------------------------------------------ export: Standard-format folder + test predictions
def stage_export(cell_id, out, sweeps, args):
    od = os.path.dirname(out)
    import shutil
    sys.path.insert(0, os.path.join(ROOT, "Standard"))
    import standard_model as sm
    m = build_front_end(od)
    m.load_weights(os.path.join(od, "frontend", "model.weights.h5"))
    os.makedirs(os.path.join(out, "weights"), exist_ok=True)
    np.savez(os.path.join(out, "weights", "front_end_cnnlstm.npz"), **{f"w{i}": w for i, w in enumerate(m.net.get_weights())})
    r = json.load(open(os.path.join(od, "isi", "metrics.json")))
    p = dict(r["frozen"])
    json.dump(dict(name=f"Standard pipeline from scratch, cell {cell_id}", cell=f"Allen specimen {cell_id}, real recording",
                   izhikevich=p, branches=r["trained"]), open(os.path.join(out, "params.json"), "w"), indent=2)
    shutil.copy(os.path.join(ROOT, "Standard", "channels.py"), out)
    cell = sm.load(out)
    # check: the exported cell reproduces the fitting code's front-end current
    sets = spiking_sets(sweeps)
    xs = front_end_x(od, sets)
    x_exp = cell.current(sets[("square", "test")]["I"][:2])
    print("export check, max |dx| =", float(np.abs(x_exp - xs[("square", "test")][:2]).max()), flush=True)
    dest = os.path.join(RC, "results", cell_id, "standard_pipeline")
    os.makedirs(dest, exist_ok=True)
    preds = {}
    for s in sweeps:
        if s["split"] != "test":
            continue
        vm, spk = cell.simulate(s["I"][None], V_seed=s["V"][None], seed_ms=base.SEED_MS)
        preds[f"s{s['sweep']}_vm"] = vm[0].astype(np.float32)
        preds[f"s{s['sweep']}_spk"] = np.flatnonzero(spk[0]).astype(np.float64)
        print(f"test sweep {s['sweep']} ({s['stimulus']}, {s['amp_pA']:.0f} pA): spikes {s['n_spikes']} -> {int(spk[0].sum())}", flush=True)
    np.savez_compressed(os.path.join(dest, "predictions.npz"), **preds)
    shutil.copy(os.path.join(out, "weights", "front_end_cnnlstm.npz"), os.path.join(dest, "front_end.npz"))
    json.dump(dict(cell=cell_id, izhikevich=p, branches=r["trained"], recipe="experiments/standard_pipeline/pipeline.py"),
              open(os.path.join(dest, "params.json"), "w"), indent=1)


STAGES = dict(izh=stage_izh, frontend=stage_frontend, spike=stage_spike, branches=stage_branches,
              ls=lambda *a: stage_currents(*a, isi=False), isi=lambda *a: stage_currents(*a, isi=True), export=stage_export)
ITERS = dict(izh=600, frontend=600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--evals", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    args.iters = args.iters or ITERS.get(args.stage, 0)
    out = os.path.join(args.out, args.cell, "model" if args.stage == "export" else args.stage)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    STAGES[args.stage](args.cell, out, load_sweeps(args.cell), args)
    print(f"stage {args.stage} total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
