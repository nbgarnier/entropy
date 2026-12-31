"""
Compares the functions of the library with exact ("theoretical") values, in every
threading mode, and gives the computation time of each function.

    python test_exact_values.py                      # modes: single, auto, 4 threads
    python test_exact_values.py --threads 2 4 8      # modes: single, auto, 2, 4 and 8 threads
    python test_exact_values.py --only Renyi MI      # only tests with these words in their name

Signals (x,y,z) are a Gaussian autoregressive process of order 1, so every entropy or
information is known exactly from its covariance matrix. Three things are checked:
  VALUE   : the single-threaded estimate is within "tol" of the exact value,
  THREADS : the other modes give the same number as the single-threaded one. The sampling
            seed is imposed, so the values must agree up to rounding errors,
  SAMPLING: the function used the requested number of realizations.
Each mode runs in its own process: a crash is reported, and the next tests still run.
The exit code is the number of tests that failed (0 if all is OK).

The tolerances take into account the bias and the scatter of the estimators, measured over
20 seeds: a small failure with another --seed may be statistical, a large one is not.

2026-12-31 : first version
"""
import argparse, json, subprocess, sys
from math import erf, log, pi, e, sqrt
from time import perf_counter
import numpy as np

N_PTS, N_EFF, N_REAL = 100000, 4096, 10              # size of signals, and sampling parameters
SAME = 1e-8                                          # tolerance between two threading modes

# ------------------------------------------------------------------ the process and its exact entropies
A = np.array([[.7, 0., .3],         # x(t) = .7 x(t-1)             + .3 z(t-1) + noise
              [.4, .5, .2],         # y(t) = .4 x(t-1) + .5 y(t-1) + .2 z(t-1) + noise
              [0., 0., .6]])        # z(t) =                         .6 z(t-1) + noise
SIGMA = np.linalg.solve(np.eye(9) - np.kron(A, A), np.eye(3).ravel()).reshape(3, 3)  # S = A S A^T + 1
X, Y, Z = 0, 1, 2

def signals(n, seed):
    noise = np.random.default_rng(seed).normal(size=(n+1000, 3))
    v = np.zeros_like(noise)
    for t in range(1, len(v)):
        v[t] = A @ v[t-1] + noise[t]
    return np.ascontiguousarray(v[1000:].T)

def cov(points):
    """covariance matrix of a list of points (variable, delay); a delay <0 is in the future"""
    c = lambda p, q: (np.linalg.matrix_power(A, q[1]-p[1]) @ SIGMA)[p[0], q[0]] if q[1] >= p[1] else c(q, p)
    return np.array([[c(p, q) for q in points] for p in points])

def H(points, combination=None):
    """exact entropy of these points, or of linear combinations of them (e.g., increments)"""
    C = cov(points)
    if combination is not None:
        L = np.atleast_2d(combination);  C = L @ C @ L.T
    return .5*np.linalg.slogdet(2*pi*e*C)[1]

def I(a, b, c=[]):
    """exact (conditional) mutual information I(a;b|c)"""
    return H(a+c) + H(b+c) - H(a+b+c) - (H(c) if c else 0.)

def KL(Cx, Cy, d):
    """exact KL divergence between two Gaussian variables; d is the difference of their means"""
    M = np.linalg.inv(Cy)
    return .5*(np.trace(M @ Cx) + d @ M @ d - len(d) + np.linalg.slogdet(Cy)[1] - np.linalg.slogdet(Cx)[1])

past = lambda v, m, tau=1, start=0: [(v, start + j*tau) for j in range(m)]

# ------------------------------------------------------------------ list of tests: (name, exact value, function, tol, N_real)
def list_of_tests(seed):
    import entropy.entropy as ent
    v = signals(N_PTS, 100*seed);  x, y, z = v[:1], v[1:2], v[2:3]
    mask = np.zeros(N_PTS, dtype='i1');  mask[N_PTS//4:3*N_PTS//4] = 1
    bad  = np.where(mask > 0, v, 5*v)                       # wrong amplitude wherever the mask is 0
    xb, yb, zb = (np.ascontiguousarray(bad[i:i+1]) for i in range(3))
    full = dict(Theiler=1, N_eff=-1, N_real=1)              # to use all points at once
    G    = dict(k=-1)                                       # Gaussian estimates
    small = 1e-15
    T = []
    def test(name, exact, func, tol=.04, n_real=N_REAL):  T.append((name, float(exact), func, tol, n_real))

    def with_algo(algo, version, func):                     # selects an algorithm, then back to default
        def f():
            ent.choose_algorithm(algo, version)
            try:     return func()
            finally: ent.choose_algorithm(1, 1)
        return f

    # Shannon entropy
    test("entropy",                     H(past(X,1)),         lambda: ent.compute_entropy(x))
    test("entropy, 3-d signal",         H([(X,0),(Y,0),(Z,0)]), lambda: ent.compute_entropy(v), .08)
    test("entropy, embedding",          H(past(X,2,2)),       lambda: ent.compute_entropy(x, n_embed=2, stride=2), .06)
    test("entropy, amplitude 1e-15",    H(past(X,1)),         lambda: ent.compute_entropy(small*x) - log(small))
    test("entropy, mask",               H(past(X,2,2)),       lambda: ent.compute_entropy(xb, n_embed=2, stride=2, mask=mask), .06)
    test("entropy, Gaussian",           H([(X,0),(Y,0),(Z,0)]), lambda: ent.compute_entropy(v, **G), .06)
    # increments
    d1, d2, dm = [1,-1], [1,-2,1], [1,-1/3,-1/3,-1/3]
    test("increments, order 1",         H(past(X,2,3), d1),   lambda: ent.compute_entropy_increments(x, stride=3))
    test("increments, order 2",         H(past(X,3,3), d2),   lambda: ent.compute_entropy_increments(x, order=2, stride=3))
    test("increments, averaged",        H(past(X,4), dm),     lambda: ent.compute_entropy_increments(x, inc_type=2, stride=3))
    test("increments, mask",            H(past(X,2,3), d1),   lambda: ent.compute_entropy_increments(xb, stride=3, mask=mask))
    test("increments, Gaussian",        H(past(X,2,3), d1),   lambda: ent.compute_entropy_increments(x, stride=3, **G))
    # entropy rate, regularity index
    rate = H(past(X,3,2)) - H(past(X,2,2))
    for method, exact in ((0, H(past(X,2,2))/2), (1, rate), (2, rate)):
        test("entropy rate, method %d" % method, exact,
             lambda method=method: ent.compute_entropy_rate(x, method=method, m=2, stride=2), .05)
    test("entropy rate, mask",          rate,                 lambda: ent.compute_entropy_rate(xb, m=2, stride=2, mask=mask))
    test("entropy rate, Gaussian",      rate,                 lambda: ent.compute_entropy_rate(x, m=2, stride=2, **G))
    reg = H(past(X,2,2), d1) - H(past(X,2,2)) + H(past(X,1))
    test("regularity index",            reg,                  lambda: ent.compute_regularity_index(x, stride=2)[0])
    test("regularity index, Gaussian",  reg,                  lambda: ent.compute_regularity_index(x, stride=2, **G)[0])
    # relative entropy (KL divergence) and cross-entropy, for two samples of different sizes
    w  = 1.4*signals(30000, 100*seed+1) + .5;  w2, v2 = np.ascontiguousarray(w[:2]), np.ascontiguousarray(v[:2,:40000])
    wx = np.ascontiguousarray(w[:1])
    C  = cov([(X,0),(Y,0)]);  kl, hx = KL(C, 1.96*C, np.full(2,.5)), H([(X,0),(Y,0)])
    C1 = cov(past(X,2,2));    kl_embed = KL(C1, 1.96*C1, np.full(2,.5))
    RE = ent.compute_relative_entropy
    test("KL divergence",               kl,                   lambda: RE(v2, w2, **full), n_real=1)
    test("KL divergence, embedding",    kl_embed,             lambda: RE(x, wx, n_embed_x=2, n_embed_y=2, stride=2))
    test("KL divergence, amplitude 1e-15", kl,                lambda: RE(small*v2, small*w2, **full), n_real=1)
    test("KL divergence, y=x",          0.,                   lambda: RE(x, x, **full), 1e-9, 1)
    test("KL divergence, Gaussian",     kl,                   lambda: RE(v2, w2, **full, **G), n_real=1)
    test("KL divergence, Gaussian, random", kl,               lambda: RE(v2, w2, Theiler=-3, N_real=-1, **G), .08, 1)
    test("cross-entropy",               kl + hx,              lambda: RE(v2, w2, do_KLdiv=0, **full), n_real=1)
    test("cross-entropy, Gaussian",     kl + hx,              lambda: RE(v2, w2, do_KLdiv=0, **full, **G), n_real=1)
    # mutual information
    mi = I([(X,0)], past(Y,2,2))
    MI = lambda a=x, b=y, i=0, **kw: ent.compute_MI(a, b, n_embed_y=2, stride=2, **kw)[i]
    test("MI",                          mi,                   MI)
    test("MI, algorithm 2",             mi,                   with_algo(2, 1, lambda: MI(i=1)))
    test("MI, ANN counting",            mi,                   with_algo(1, 2, MI))
    test("MI, algorithm 2, ANN counting", mi,                 with_algo(2, 2, lambda: MI(i=1)))
    test("MI, mask",                    mi,                   lambda: MI(xb, yb, mask=mask))
    test("MI, Gaussian",                mi,                   lambda: MI(**G))
    # partial mutual information
    pmi = I([(X,0)], [(Y,0)], past(Z,2))
    PMI = lambda a=x, b=y, c=z, i=0, **kw: ent.compute_PMI(a, b, c, n_embed_z=2, **kw)[i]
    test("PMI",                         pmi,                  PMI)
    test("PMI, algorithm 2",            pmi,                  with_algo(2, 1, lambda: PMI(i=1)))
    test("PMI, ANN counting",           pmi,                  with_algo(1, 2, PMI))
    test("PMI, algorithm 2, ANN counting", pmi,               with_algo(2, 2, lambda: PMI(i=1)))
    test("PMI, mask",                   pmi,                  lambda: PMI(xb, yb, zb, mask=mask))
    test("PMI, Gaussian",               pmi,                  lambda: PMI(**G))
    # transfer entropies, directed information
    te = I([(Y,-1)], past(X,2), [(Y,0)])
    TE = lambda a=x, b=y, **kw: ent.compute_TE(a, b, n_embed_x=2, **kw)[0]
    test("TE",                          te,                   TE)
    test("TE, no influence",            I([(X,-1)], [(Y,0)], past(X,1)+past(Z,1)),
                                                              lambda: ent.compute_PTE(y, x, z)[0])
    test("TE, mask",                    te,                   lambda: TE(xb, yb, mask=mask))
    test("TE, Gaussian",                te,                   lambda: TE(**G))
    pte = I([(Y,-2)], [(X,0)], [(Y,0),(Z,0)])
    test("PTE, lag 2",                  pte,                  lambda: ent.compute_PTE(x, y, z, lag=2)[0])
    test("PTE, mask",                   pte,                  lambda: ent.compute_PTE(xb, yb, zb, lag=2, mask=mask)[0])
    di = I([(Y,0)], [(X,0)]) + I([(Y,0)], past(X,2), [(Y,1)])
    test("DI",                          di,                   lambda: ent.compute_DI(x, y, 2)[0])
    test("DI, mask",                    di,                   lambda: ent.compute_DI(xb, yb, 2, mask=mask)[0])
    test("DI, Gaussian",                di,                   lambda: ent.compute_DI(x, y, 2, **G)[0])
    # Renyi entropy of n Gaussian variables: H_q = H + n/2 (ln(q)/(q-1) - 1)
    for q in (.5, 2., 2.5):
        test("Renyi, q=%g" % q,         H([(X,0),(Y,0)]) + log(q)/(q-1) - 1,
                                                              lambda q=q: ent.compute_entropy_Renyi(v2, q), .15 if q<1 else .06)
    test("Renyi, q=1.5, increments",    H(past(X,2), d1) + .5*(log(1.5)/.5 - 1),
                                                              lambda: ent.compute_entropy_Renyi(x, 1.5, inc_type=1), .04)
    test("Renyi, q=1.5, mask",          H(past(X,1)) + .5*(log(1.5)/.5 - 1),
                                                              lambda: ent.compute_entropy_Renyi(xb, 1.5, mask=mask), .04)
    # images: white noise, std=2
    img = 2*np.random.default_rng(100*seed+2).normal(size=(600,500));  h1 = .5*log(2*pi*e*4)
    test("entropy 2d",                  h1,                   lambda: ent.compute_entropy_2d(img), n_real=None)
    test("entropy 2d, embedding",       2*h1,                 lambda: ent.compute_entropy_2d(img, n_embed=2, stride_x=2, stride_y=3), .06, None)
    test("entropy 2d, increments",      h1 + .5*log(2),       lambda: ent.compute_entropy_2d(img, method=1, stride_x=2, stride_y=3), n_real=None)
    # complexities (not threaded): white noise, std=1
    wn = np.random.default_rng(100*seed+3).normal(size=(1,N_PTS));  r = .5
    u  = np.linspace(-8, 8, 4001);  phi = np.exp(-u**2/2)/sqrt(2*pi)
    p  = np.array([.5*(erf((a+r)/sqrt(2)) - erf((a-r)/sqrt(2))) for a in u])
    test("SampEn",                      -log(erf(r/2)),       lambda: ent.compute_complexities(wn, 1, r=r, N_eff=2048)[1][1])
    test("ApEn",                        -np.sum(phi*np.log(np.maximum(p, 1e-300)))*(u[1]-u[0]),
                                                              lambda: ent.compute_complexities(wn, 1, r=r, N_eff=2048)[0][1])
    return ent, T

# ------------------------------------------------------------------ one process per threading mode
def worker(mode, start, only, repeat, seed):
    ent, T = list_of_tests(seed)
    ent.set_verbosity(0)
    ent.set_sampling(4, N_eff=N_EFF, N_real=N_REAL, seed=seed)
    ent.multithreading(int(mode) if mode.isdigit() else mode)
    say = lambda **k: print("\n@@" + json.dumps(k), flush=True)
    for i, (name, exact, func, tol, n_real) in enumerate(T):
        if i < start or (only and not any(w.lower() in name.lower() for w in only)): continue
        say(i=i, name=name, exact=exact, tol=tol)
        times = []
        for _ in range(repeat):
            t = perf_counter();  value = func();  times.append(perf_counter() - t)
        used = ent.get_last_sampling()[5]
        say(i=i, value=float(value), ms=1e3*min(times),
            sampling="" if n_real in (None, used) else "%d realization(s) instead of %d" % (used, n_real))

def run_mode(mode, args):
    results, start = {}, 0
    while True:
        cmd = [sys.executable, __file__, "--worker", mode, str(start), "--repeat", str(args.repeat), "--seed", str(args.seed)]
        if args.only: cmd += ["--only", *args.only]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        for line in proc.stdout.splitlines():
            if line.startswith("@@"):
                d = json.loads(line[2:]);  results.setdefault(d["i"], {}).update(d)
        if proc.returncode == 0: return results
        unfinished = [i for i in results if i >= start and "value" not in results[i]]
        if not unfinished:
            print("FAILED  mode '%s' could not start:\n%s\n" % (mode, proc.stderr.strip()[-600:]))
            return None
        i = unfinished[-1]
        results[i]["error"] = (proc.stderr.strip().splitlines() or ["killed by signal %d" % -proc.returncode])[-1]
        results[i]["value"] = None
        start = i + 1                                       # resume after the test that crashed

def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("--threads", type=int, nargs="+", default=[4], help="imposed numbers of threads (default: 4)")
    P.add_argument("--only",    nargs="+", help="run only the tests with one of these words in their name")
    P.add_argument("--repeat",  type=int, default=3, help="the time given is the best of REPEAT calls (default: 3)")
    P.add_argument("--seed",    type=int, default=1, help="seed for the signals and for the sampling (default: 1)")
    P.add_argument("--worker",  nargs=2, help=argparse.SUPPRESS)
    args = P.parse_args()
    if args.worker: return worker(args.worker[0], int(args.worker[1]), args.only, args.repeat, args.seed)

    modes = ["single", "auto"] + [str(n) for n in args.threads]
    label = lambda m: m + " thr." if m.isdigit() else m
    res   = {m: run_mode(m, args) for m in modes}
    n_failed = sum(r is None for r in res.values())         # a mode that could not start is a failure
    modes = [m for m in modes if res[m] is not None]
    if "single" not in modes: sys.exit(max(n_failed, 1))
    print("%-34s %9s %9s %8s  | time (ms):" % ("function", "exact", "single", "diff.") + "".join("%9s" % label(m) for m in modes))
    total = dict.fromkeys(modes, 0.)
    for i, ref in sorted(res["single"].items()):
        v0, problems = ref["value"], []
        if v0 is None:                                problems.append("CRASH in single: " + ref["error"])
        elif not abs(v0 - ref["exact"]) < ref["tol"]: problems.append("VALUE (tol. %g)" % ref["tol"])
        if ref.get("sampling"):                       problems.append("SAMPLING: " + ref["sampling"])
        for m in modes[1:]:
            v = res[m][i]["value"]
            if v is None:                                       problems.append("CRASH in %s: %s" % (label(m), res[m][i]["error"]))
            elif v0 is not None and not abs(v - v0) < SAME:     problems.append("THREADS: %s gives %.5f" % (label(m), v))
        for m in modes: total[m] += res[m][i].get("ms", 0.)
        n_failed += bool(problems)
        print("%-34s %9.4f %9s %8s  |           " % (ref["name"], ref["exact"], "-" if v0 is None else "%.4f" % v0,
                                                     "-" if v0 is None else "%+.4f" % (v0 - ref["exact"]))
              + "".join("%9s" % ("%.1f" % res[m][i]["ms"] if "ms" in res[m][i] else "-") for m in modes)
              + "   " + ("ok" if not problems else "FAILED  " + "; ".join(problems)))
    print("%-34s %9s %9s %8s  |           " % ("total", "", "", "") + "".join("%9.1f" % total[m] for m in modes))
    print("\n%d tests, %d failure(s)" % (len(res["single"]), n_failed))
    sys.exit(n_failed)

if __name__ == "__main__":
    main()
