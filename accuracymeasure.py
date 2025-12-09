import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import entropy
from scipy.spatial import cKDTree
import math

# ---------- User settings ----------
PM_FILE = "pm_cell_positions.npy"
NAIVE_FILE = "naive_cell_positions.npy"
CELL_RADIUS = 0.5             # physical radius (for normalization)
PLOT_SHOW = False             # set True if running with GUI; otherwise saved to files
OUT_PREFIX = "pm_vs_naive"
# -----------------------------------

L = 10.0             # Domain size
pm = np.load(PM_FILE)   # shape (T, N, 2)
naive = np.load(NAIVE_FILE)
assert pm.shape == naive.shape, "Mismatch in shapes (steps, N, 2)."

T, N, _ = pm.shape
print(f"Loaded T={T} steps, N={N} cells")

# ---------- Utility metrics ----------
def rmsd_positions(A, B):
    return np.sqrt(np.mean(np.sum((A - B)**2, axis=1)))

def per_particle_errors(A, B):
    diff = A - B
    dists = np.linalg.norm(diff, axis=1)
    return dists

# ---------- 1) Per-step RMSD (no matching) ----------
rmsd_t = np.array([rmsd_positions(pm[t], naive[t]) for t in range(T)])
np.save(f"{OUT_PREFIX}_rmsd_over_time.npy", rmsd_t)

# ---------- 2) Final-time per-particle errors ----------
pm_final = pm[-1]
naive_final = naive[-1]
dists_final = per_particle_errors(pm_final, naive_final)
mean_err = np.mean(dists_final)
rmse_final = np.sqrt(np.mean(dists_final**2))
max_err = np.max(dists_final)

# ---------- 3) Optimal matching (Hungarian) at final time ----------
# Compute cost matrix (squared distances) — may be memory heavy for large N
# For large N, use greedy or kNN-based partial matching.
cost = np.sum((pm_final[:,None,:] - naive_final[None,:,:])**2, axis=2)  # (N,N) matrix
row_idx, col_idx = linear_sum_assignment(cost)
matched_pm = pm_final[row_idx]
matched_naive = naive_final[col_idx]
rmsd_matched = rmsd_positions(matched_pm, matched_naive)

# ---------- 4) Histograms (radial) + L2 + KL ----------
pm_r = np.linalg.norm(pm_final, axis=1)
naive_r = np.linalg.norm(naive_final, axis=1)
bins = np.linspace(0, max(pm_r.max(), naive_r.max()), 40)
hist_pm, _ = np.histogram(pm_r, bins=bins, density=True)
hist_na, _ = np.histogram(naive_r, bins=bins, density=True)
hist_l2 = np.sqrt(np.sum((hist_pm - hist_na)**2))
kl = entropy(hist_pm + 1e-12, hist_na + 1e-12)

# ---------- 5) Center-of-mass difference over time ----------
com_pm = np.mean(pm, axis=1)    # (T,2)
com_na = np.mean(naive, axis=1)
com_diff = np.linalg.norm(com_pm - com_na, axis=1)

# ---------- 6) Pair correlation (g(r)) on final frame ----------
def pair_correlation(positions, r_max=5.0, dr=0.05):
    tree = cKDTree(positions)
    rs = np.arange(0.0 + dr/2, r_max, dr)
    g = np.zeros_like(rs)
    N = len(positions)
    area = math.pi * r_max**2
    rho = N / area
    for k, r in enumerate(rs):
        # count neighbors in annulus r-dr/2..r+dr/2
        r1 = max(r - dr/2, 0.0)
        r2 = r + dr/2
        counts = 0
        for p in positions:
            counts += len(tree.query_ball_point(p, r2)) - len(tree.query_ball_point(p, r1))
        # each pair counted twice; normalize
        shell_area = math.pi*(r2**2 - r1**2)
        expected = N * shell_area * rho
        g[k] = (counts / 1.0) / expected if expected>0 else 0
    return rs, g

rs_pm, g_pm = pair_correlation(pm_final, r_max=L/2, dr=0.1)
rs_na, g_na = pair_correlation(naive_final, r_max=L/2, dr=0.1)
g_l2 = np.sqrt(np.sum((g_pm - g_na)**2))

# ---------- 7) Force-level comparison (if you have functions) ----------
# If you can compute F_ref = compute_total_forces(naive_final, ...) and
# F_pm = interpolate_force(pm_final, ...), compute:
#   RMSE_F = sqrt(mean(|F_pm - F_ref|^2))
# This section is left as a placeholder.

# ---------- Print numeric summary ----------
print("\n===== POSITION ERROR METRICS =====")
print(f"Mean error      : {mean_err:.4f}")
print(f"RMSE            : {rmse_final:.4f}")
print(f"Max deviation   : {max_err:.4f}")
print(f"RMSD after matching (Hungarian) : {rmsd_matched:.4f}")

print("\n===== DISTRIBUTION METRICS =====")
print(f"Histogram L2 distance : {hist_l2:.6f}")
print(f"KL divergence         : {kl:.6f}")

print("\n===== BULK METRICS =====")
print(f"COM difference final : {com_diff[-1]:.6f}")
print(f"Max COM difference over time: {com_diff.max():.6f}")
print(f"Pair-corr L2 final : {g_l2:.6f}")

# ---------- Plots ----------
plt.figure(figsize=(6,4))
plt.plot(rmsd_t)
plt.title("RMSD over time (no matching)")
plt.xlabel("step"); plt.ylabel("RMSD")
plt.grid(True)
plt.savefig(f"{OUT_PREFIX}_rmsd_over_time.png", dpi=150)

plt.figure(figsize=(6,6))
plt.scatter(naive_final[:,0], naive_final[:,1], s=5, label="Naive", alpha=0.6)
plt.scatter(pm_final[:,0], pm_final[:,1], s=5, label="PM", alpha=0.6)
plt.legend(); plt.axis("equal"); plt.title("Final positions")
plt.savefig(f"{OUT_PREFIX}_final_scatter.png", dpi=150)

plt.figure(figsize=(6,4))
plt.plot(bins[:-1], hist_pm, label="PM")
plt.plot(bins[:-1], hist_na, label="Naive")
plt.title("Radial distribution")
plt.legend(); plt.grid(True)
plt.savefig(f"{OUT_PREFIX}_radial_dist.png", dpi=150)

plt.figure(figsize=(6,4))
plt.plot(rs_pm, g_pm, label="PM")
plt.plot(rs_na, g_na, label="Naive")
plt.title("Pair correlation g(r)")
plt.legend(); plt.grid(True)
plt.savefig(f"{OUT_PREFIX}_paircorr.png", dpi=150)

print("\nPlots saved with prefix:", OUT_PREFIX)
