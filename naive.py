import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time, os

# --- Simulation parameters ---
L = 10.0           # domain size
Ncells = 500        # number of cells
steps = 2000       # simulation steps
DT = 0.005          # time step
rseed = 1          # random seed
SAVE_FRAMES = False
RECORD_POSITIONS = True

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
def calc_remote_force(target_pos, target_weight, cell_pos, cell_weight):
    dx = target_pos[0] - cell_pos[0]
    dy = target_pos[1] - cell_pos[1]
    dist = np.sqrt(dx * dx + dy * dy)
    if dist == 0.0:
        return 0.0, 0.0
    weight = cell_weight * target_weight
    fmag = weight * np.exp(-dist * REVERSE_LAMBDA) / dist
    return dx * fmag, dy * fmag

@njit
def calc_volume_exclusion(target_pos, target_radius, cell_pos, cell_radius):
    dx = target_pos[0] - cell_pos[0]
    dy = target_pos[1] - cell_pos[1]
    dist = np.sqrt(dx * dx + dy * dy)
    sum_radius = target_radius + cell_radius
    if dist < sum_radius and dist != 0.0:
        overlap_term = (1.0 - dist / sum_radius) ** 2
        fmag = overlap_term * (ELIMINATION_BIAS - ADHESION_BIAS) / dist
        return dx * fmag, dy * fmag
    else:
        return 0.0, 0.0

@njit
def compute_total_forces(cells, radii, weights):
    N = len(cells)
    F = np.zeros_like(cells)
    remote_sum = 0.0
    repulsion_sum = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            fx1, fy1 = calc_remote_force(cells[j], weights[j], cells[i], weights[i])
            fx2, fy2 = calc_volume_exclusion(cells[j], radii[j], cells[i], radii[i])
            fx = fx1 + fx2
            fy = fy1 + fy2

            # accumulate norms to track magnitude
            remote_sum += np.sqrt(fx1**2 + fy1**2)
            repulsion_sum += np.sqrt(fx2**2 + fy2**2)

            # Newton's 3rd law
            F[i, 0] += fx
            F[i, 1] += fy
            F[j, 0] -= fx
            F[j, 1] -= fy

    return F, remote_sum, repulsion_sum

# --- Run simulation ---
print("🚀 Starting naive (pairwise) cluster formation simulation...")
start = time.time()
positions = np.zeros((steps, Ncells, 2)) if RECORD_POSITIONS else None

os.makedirs("frames", exist_ok=True)
for step in range(steps):
    F, remote_total, repulsion_total = compute_total_forces(cells, radii, weights)
    cells += F * DT  # overdamped motion (F = kv ⇒ v = F/k)

    if RECORD_POSITIONS:
        positions[step] = cells

    if step % 100 == 0:
        avg_force = np.mean(np.linalg.norm(F, axis=1))
        print(f"Step {step}/{steps} | ⟨|F|⟩={avg_force:.4f} "
              f"| Remote={remote_total:.2f} Repulsion={repulsion_total:.2f}")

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
