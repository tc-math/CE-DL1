"""Numerical examples for Section 3.1 of ChenEwald-CAMC-rev4-red.tex (Python 3, NumPy).

Run python ChenEwald-CAMC-experiments.py to reproduce the results.
Add --figure wedge.tex to write the TikZ picture embedded in the manuscript.
All vectors in the derivation are columns. Arrays of samples here store one
sample per row. The hidden parameters W and b are the original layer
parameters throughout gradient descent, with no projection or re-fitting.
"""
import argparse
import os
from pathlib import Path

# Fix the BLAS thread count for these small dense matrices.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

RADIUS = 0.01
SEED = 2026
PAIRS = 256
STEPS = (0, 20, 80, 400, 1600)
PANELS = (0, 20, 80, 1600)
ETA = 0.01


def ball_sample(seed):
    """Antithetic samples in B_r(e_j), with empirical means e_j."""
    rng = np.random.Generator(np.random.PCG64(seed))
    g = rng.standard_normal((3, PAIRS, 3))
    direction = g / np.linalg.norm(g, axis=-1, keepdims=True)
    offset = direction * RADIUS * rng.random((3, PAIRS, 1)) ** (1 / 3)
    x = np.eye(3)[:, None, :] + np.concatenate((offset, -offset), axis=1)
    return x.reshape(-1, 3), np.repeat(np.eye(3), 2 * PAIRS, axis=0)


def axes(q):
    return (np.full((q, q), 1 / q) - np.eye(q)) * np.sqrt(q / (q - 1))


def parameters(mu, output):
    """Use opening pi/2. The desired effective output on truncation coordinates
    is z -> output @ z, including the cancellation of the cumulative bias.
    """
    q = len(mu)
    eye = np.eye(q)
    u = np.ones(q) / np.sqrt(q)
    lam = 1 / np.sqrt(q - 1)
    star = lam * eye + (1 - lam) * np.outer(u, u)
    V, c = eye, np.zeros(q)
    W, b = [], []
    for j, f in enumerate(axes(q)):
        # Quarter turn from f to u, identity on their common orthogonal complement.
        rot = (eye - np.outer(f, f) - np.outer(u, u)
               + np.outer(u, f) - np.outer(f, u))
        new_V = star @ rot
        new_c = -new_V[:, j] + mu[j] * u
        W.append(np.linalg.solve(V.T, new_V.T).T)
        b.append(new_c - W[-1] @ c)
        V, c = new_V, new_c
    W.append(np.linalg.solve(V.T, output.T).T)
    b.append(-W[-1] @ c)
    return W, b


def forward(W, b, x):
    h, a = [x], []
    for weight, bias in zip(W[:-1], b[:-1]):
        a.append(h[-1] @ weight.T + bias)
        h.append(np.maximum(a[-1], 0.0))
    return h[-1] @ W[-1].T + b[-1], h, a


def cost(residual):
    # Equal class sizes for both experiments. Divide by N_j, not total N.
    return np.linalg.norm(residual) / np.sqrt(len(residual) // residual.shape[1])


def check_construction(x, y):
    P = np.eye(3) + 0.05 * axes(3).T
    W, b = parameters([-0.05] * 3, np.linalg.solve(P, np.eye(3)))
    pred, h, a = forward(W, b, x)
    V, c = np.eye(3), np.zeros(3)
    for j in range(3):
        V, c = W[j] @ V, W[j] @ c + b[j]
        z = np.linalg.solve(V, (h[j+1] - c).T).T
        expected = x.copy()
        for k in range(j+1):
            expected[y[:, k] == 1] = P[:, k]
        assert np.max(np.abs(z - expected)) < 1.e-13
        assert np.all(a[j][y[:, j] == 1] < 0) and np.all(a[j][y[:, j] == 0] > 0)
    print("Constructed C_N = %.12e, maximum component error = %.12e" %
          (cost(pred - y), np.max(np.abs(pred - y))))
    assert cost(pred - y) < 1.e-13


def check_descent(x, y):
    # Section 6.1 in two dimensions, then the same displacement on the 3D sample.
    for q in (2, 3):
        if q == 2:
            targets = np.repeat(np.eye(q), 2, axis=0)
            data = targets + np.array([1, -1, 1, -1])[:, None] * RADIUS * axes(2)[0]
        else:
            data, targets = x, y
        previous = np.inf
        for t in (0.05, 0.04):
            W, b = parameters([-t] + [0.05] * (q-1), np.eye(q))
            _, h, a = forward(W, b, data)
            assert np.all(a[0][targets[:, 0] == 1] < 0)
            assert np.all(a[0][targets[:, 0] == 0] > 0)
            assert all(np.min(aj) > 0 for aj in a[1:])
            # The augmented matrix can be rank deficient. Solve for the affine
            # output by SVD without substituting the analytic residual formula.
            design = np.column_stack((h[-1], np.ones(len(data))))
            coeff = np.linalg.lstsq(design, targets, rcond=None)[0]
            value = cost(design @ coeff - targets)**2
            print("Q = %d, t = %.2f, optimized C_N^2 = %.12e" % (q, t, value))
            assert value < previous
            previous = value
            if q == 2:
                exact = 2 * RADIUS**2 / ((np.sqrt(2) - t)**2 + 2 * RADIUS**2)
                assert abs(exact - value) < 1.e-15


def gradients(W, h, a, residual):
    """Full gradient of C_N^2/2, with ReLU derivative zero at zero."""
    delta = residual / (len(residual) // residual.shape[1])
    dw, db = [None]*len(W), [None]*len(W)
    for j in reversed(range(len(W))):
        dw[j] = delta.T @ h[j]
        db[j] = delta.sum(axis=0)
        if j:
            delta = (delta @ W[j]) * (a[j-1] > 0)
    return dw, db


def tabulate(a, y):
    # Row j counts class j at hidden layer j by number of zero coordinates.
    return np.array([np.bincount((aj[y[:, j] == 1] <= 0).sum(1), minlength=4)
                     for j, aj in enumerate(a)])


def train(x, y, alpha, record=False):
    output = alpha * np.eye(3) + (1-alpha) * np.ones((3, 3)) / 3
    W, b = parameters([0.015]*3, output)
    rows, snapshots = {}, {}
    least_pre = np.inf
    for n in range(STEPS[-1] + 1):
        pred, h, a = forward(W, b, x)
        least_pre = min(least_pre, *(aj.min() for aj in a))
        if n == 0:
            assert least_pre > 0
        if n in STEPS:
            counts = tabulate(a, y)
            rows[n] = cost(pred - y), counts
            if record and n in PANELS:
                selection = y[:, 0] == 1
                snapshots[n] = (W[0].copy(), b[0].copy(), h[1][selection])
        if n == STEPS[-1]:
            break
        dw, db = gradients(W, h, a, pred - y)
        for j in range(len(W)):
            W[j] -= ETA * dw[j]
            b[j] -= ETA * db[j]
    return rows, snapshots, least_pre


def project(snapshot):
    """Orthogonal projection in input space, in units of the input radius.
    The horizontal and vertical axes are the normalized difference and sum
    of the first two unit row normals. The apex projects to the intersection
    of the first two supporting lines.
    """
    W, b, h = snapshot
    normals = W[:2] / np.linalg.norm(W[:2], axis=1, keepdims=True)
    basis = np.array([normals[0]-normals[1], normals[0]+normals[1]])
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    p = np.linalg.solve(W, -b)
    z = np.linalg.solve(W, (h-b).T).T
    center = np.eye(3)[0]
    xy = (z-center) @ basis.T / RADIUS
    apex = (p-center) @ basis.T / RADIUS
    v = normals[0] @ basis.T
    slope = v[0] / v[1]
    gap = xy[:, 1] - apex[1] - slope*np.abs(xy[:, 0]-apex[0])
    assert np.min(gap) > -1.e-10
    boundary = (h[:, :2] == 0).any(axis=1)
    assert np.array_equal(boundary, np.abs(gap) < 1.e-10)
    return xy, apex, slope, boundary


def picture(snapshots):
    """Return a self-contained TikZ figure. Merge coincident printed points."""
    lines = [r'\begin{tikzpicture}[x=34pt,y=34pt,font=\footnotesize]',
             r'\def\dotat#1#2{(#1,#2) circle[radius=\dotsize]}']
    fmt = lambda p: '(%0.4f,%0.4f)' % tuple(p)
    for j, n in enumerate(PANELS):
        xy, apex, slope, boundary = project(snapshots[n])
        reach = (1.32 - apex[1]) / slope
        xends = (max(-1.16, apex[0]-reach), min(1.16, apex[0]+reach))
        ends = [(x, apex[1]+slope*abs(x-apex[0])) for x in xends]
        lines += [r'\begin{scope}[shift={(%.2f,0)}]' % (2.59*j),
                  r'\node at (0,-1.65) {$n=%d$};' % n,
                  r'\draw[black!55,densely dashed,line width=.38pt] (0,0) circle[radius=34pt];',
                  r'\draw[black!75,line width=.42pt] %s--%s--%s;' %
                  (fmt(ends[0]),fmt(apex),fmt(ends[1]))]
        for mask, gray, radius in ((~boundary, 62, '.56pt'), (boundary, 100, '.72pt')):
            pts = np.unique(np.round(xy[mask], 3), axis=0)
            if not len(pts):
                continue
            lines.append(r'\def\dotsize{%s}' % radius)
            for start in range(0, len(pts), 6):
                chunk = pts[start:start+6]
                lines.append(r'\fill[black!%d] '%gray + ' '.join(
                    r'\dotat{%.3f}{%.3f}' % tuple(p) for p in chunk) + ';')
        lines.append(r'\end{scope}')
    lines.append(r'\end{tikzpicture}')
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', type=Path, help='write the inline TikZ figure')
    args = parser.parse_args()
    print('NumPy', np.__version__)
    x, y = ball_sample(SEED)
    check_construction(x, y)
    check_descent(x, y)
    results = []
    for seed in range(SEED, SEED + 10):
        x, y = ball_sample(seed)
        rows, snapshots, _ = train(x, y, 0.9, record=(seed == SEED))
        control, _, least = train(x, y, 1.1)
        assert least > 0
        if seed == SEED:
            if args.figure:
                args.figure.write_text(picture(snapshots), encoding='utf-8')
            for n, (cn, counts) in rows.items():
                print('n=%4d C_N=%.9g control=%.9g' % (n, cn, control[n][0]))
                print('  counts by class, columns for 0,1,2,3 zero coordinates:')
                print(counts)
                print('  % on boundary:', 100*(1-counts[:, 0]/(2*PAIRS)))
                print('  % at apex:', 100*counts[:, 3]/(2*PAIRS))
        cn, counts = rows[STEPS[-1]]
        results.append([cn, control[STEPS[-1]][0], least, *list(counts[:, 3]/(2*PAIRS))])
    print('At n=%d, columns: C_N, control C_N, control minimum preactivation' % STEPS[-1],
          '(all steps), then the three apex fractions')
    print('minima', np.min(results, axis=0))
    print('maxima', np.max(results, axis=0))


if __name__ == '__main__':
    main()
