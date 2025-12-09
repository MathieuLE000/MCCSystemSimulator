import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time, os

# --- Simulation parameters ---
L = 10.0           # domain size
Ncells = 500        # number of cells
steps = 3000       # simulation steps
DT = 0.0001          # time step
rseed = 1          # random seed
SAVE_FRAMES = False
RECORD_POSITIONS = True
BIN_SIZE = 1.0 

# --- Force parameters (C++ equivalents) ---
REVERSE_LAMBDA = 1.0        # controls attraction range (exp decay)
ELIMINATION_BIAS = 2.5      # repulsion strength
ADHESION_BIAS = 0.3         # adhesion (reduces repulsion)

# --- Initialize cells in circular cluster ---
np.random.seed(rseed)
center = np.array([0.0, 0.0])
radius_mean = 3.0
radius_std = 0.5
angles = np.random.uniform(0, 2 * np.pi, Ncells)
radii_circle = np.clip(np.random.normal(radius_mean, radius_std, Ncells), 0, L / 2.2)
cells = np.column_stack((
    center[0] + radii_circle * np.cos(angles),
    center[1] + radii_circle * np.sin(angles)
))
radii = np.full(Ncells, 0.5)  # uniform cell radius
weights = np.ones(Ncells)

# --- Numba-accelerated physics functions ---
@njit
def remote_force(pi, wi, pj, wj):
    dx = pj[0] - pi[0]
    dy = pj[1] - pi[1]
    dist = np.sqrt(dx*dx + dy*dy)
    if dist == 0.0:
        return 0.0, 0.0

    strength = wi * wj * np.exp(-dist * REVERSE_LAMBDA) / dist
    return dx * strength, dy * strength

# ==========================================================
# 2. Fixed repulsion function (clean + symmetric)
# ==========================================================
@njit
def repulsion_force(pi, ri, pj, rj):
    dx = pj[0] - pi[0]
    dy = pj[1] - pi[1]
    dist = np.sqrt(dx*dx + dy*dy)
    R = ri + rj

    if dist == 0.0 or dist >= R:
        return 0.0, 0.0

    overlap = (1.0 - dist / R)**2
    strength = overlap * (ELIMINATION_BIAS - ADHESION_BIAS) / dist
    return dx * strength, dy * strength

# ==========================================================
# 3. Build cell-list neighbor grid
# ==========================================================
@njit
def build_cell_list(cells, L, bin_size):
    nBins = int(L / bin_size)
    heads = -1 * np.ones((nBins, nBins), np.int64)
    next_id = -1 * np.ones(len(cells), np.int64)

    for i in range(len(cells)):
        # convert coordinates [-L/2, L/2] → [0, L]
        xi = int((cells[i,0] + L/2) / bin_size) % nBins
        yi = int((cells[i,1] + L/2) / bin_size) % nBins

        next_id[i] = heads[xi, yi]
        heads[xi, yi] = i

    return heads, next_id, nBins

# ==========================================================
# 4. Compute forces with:
#    - naive remote force (O(N²))
#    - neighbor-list repulsion (O(N))
# ==========================================================
@njit
def compute_forces(cells, radii, weights, L, bin_size):
    N = len(cells)
    F = np.zeros_like(cells)

    # ---- build cell list ----
    heads, next_id, nBins = build_cell_list(cells, L, bin_size)

    # ---- LOOP: remote force = naive O(N²) ----
    for i in range(N):
        for j in range(i+1, N):
            fx, fy = remote_force(cells[i], weights[i], cells[j], weights[j])
            F[i,0] += fx; F[i,1] += fy
            F[j,0] -= fx; F[j,1] -= fy

    # ---- LOOP: repulsion = neighbor list O(N) ----
    for ix in range(nBins):
        for iy in range(nBins):

            # loop over the 9 surrounding bins
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    jx = (ix + dx) % nBins
                    jy = (iy + dy) % nBins

                    # pointers
                    iCell = heads[ix, iy]
                    while iCell != -1:

                        jCell = heads[jx, jy]
                        while jCell != -1:

                            if jCell > iCell:   # avoid double counting
                                fx, fy = repulsion_force(
                                    cells[iCell], radii[iCell],
                                    cells[jCell], radii[jCell]
                                )
                                F[iCell,0] += fx; F[iCell,1] += fy
                                F[jCell,0] -= fx; F[jCell,1] -= fy

                            jCell = next_id[jCell]

                        iCell = next_id[iCell]

    return F

# --- Run simulation ---
print("🚀 Starting naive (pairwise) cluster formation simulation...")
start = time.time()
positions = np.zeros((steps, Ncells, 2)) if RECORD_POSITIONS else None

os.makedirs("frames", exist_ok=True)
for step in range(steps):

    # NEW: compute_total_forces now returns: F, remote_total, repulsion_total
    F= compute_forces(cells, radii, weights, L, BIN_SIZE)

    cells += F * DT  # overdamped motion (v = F)

    if RECORD_POSITIONS:
        positions[step] = cells

    if step % 100 == 0:
        avg_force = np.mean(np.linalg.norm(F, axis=1))
        print(f"Step {step}/{steps} | ⟨|F|⟩={avg_force:.4f} |")

    if SAVE_FRAMES and step % 10 == 0:
        plt.figure(figsize=(5, 5))
        plt.xlim(-L/2, L/2)
        plt.ylim(-L/2, L/2)
        plt.scatter(cells[:, 0], cells[:, 1], c='cyan', s=(radii * 100)**2, edgecolor='white')
        plt.title(f"Step {step}")
        plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        plt.savefig(f"frames/frame_{step:04d}.png", dpi=120)
        plt.close()

end = time.time()
print(f"✅ Simulation completed in {end - start:.2f} s "
      f"({(end - start) / steps:.5f} s/step)")

if RECORD_POSITIONS:
    np.save("naive_cell_positions.npy", positions)
    print("💾 Saved positions to naive_cell_positions.npy")
