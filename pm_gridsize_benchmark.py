import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftfreq
from numba import njit

# Simulation parameters
L = 10.0
dt = 0.005
steps = 200
Ncells = 500
G = 1.0
DT = 0.005          # time step
REVERSE_LAMBDA = 1.0        # controls attraction range (exp decay)
ELIMINATION_BIAS = 2.5      # repulsion strength
ADHESION_BIAS = 0.3   

# Grid sizes to test
grid_sizes = [32, 64, 128, 256, 512]
pm_times = []

# Initialize cell positions 
def init_cells(Ncells, rseed=1):
    np.random.seed(rseed)
    center = np.array([0.0, 0.0])
    radius_mean = 3.0
    radius_std = 0.5
    angles = np.random.uniform(0, 2*np.pi, Ncells)
    radii_circle = np.clip(np.random.normal(radius_mean, radius_std, Ncells), 0, L/2.2)
    cells = np.column_stack((
        center[0] + radii_circle * np.cos(angles),
        center[1] + radii_circle * np.sin(angles)
    ))
    masses = np.ones(Ncells)
    return cells, masses

# Numba accelerated functions 
@njit
def deposit_density(cells, masses, N, L, dx):
    rho = np.zeros((N, N))
    for n in range(len(masses)):
        x, y = cells[n]
        i = int((x + L/2) / dx) % N
        j = int((y + L/2) / dx) % N
        rho[j, i] += masses[n] / dx**2
    return rho

@njit
def interpolate_force(cells, fx, fy, N, L, dx):
    F = np.zeros_like(cells)
    for n in range(cells.shape[0]):
        x, y = cells[n]
        i = int((x + L/2) / dx) % N
        j = int((y + L/2) / dx) % N
        F[n, 0] = fx[j, i]
        F[n, 1] = fy[j, i]
    return F

_ = deposit_density(np.zeros((10,2)), np.ones(10), 32, L, L/32)
_ = interpolate_force(np.zeros((10,2)), np.zeros((32,32)), np.zeros((32,32)), 32, L, L/32)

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
    #repulsion_sum = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            fx1, fy1 = calc_remote_force(cells[j], weights[j], cells[i], weights[i])
            #fx2, fy2 = calc_volume_exclusion(cells[j], radii[j], cells[i], radii[i])
            fx = fx1 #+ fx2
            fy = fy1 #+ fy2

            # accumulate norms to track magnitude
            remote_sum += np.sqrt(fx1**2 + fy1**2)
            #repulsion_sum += np.sqrt(fx2**2 + fy2**2)

            # Newton's 3rd law
            F[i, 0] += fx
            F[i, 1] += fy
            F[j, 0] -= fx
            F[j, 1] -= fy

    return F, remote_sum #, repulsion_sum


# Run benchmark for each grid size 
for N in grid_sizes:
    print(f"\nRunning PM with grid size {N}×{N} ...")
    dx = L / N
    cells, masses = init_cells(Ncells)

    # Precompute wavenumbers
    kx = 2 * np.pi * fftfreq(N, d=dx)
    ky = 2 * np.pi * fftfreq(N, d=dx)
    kx, ky = np.meshgrid(kx, ky)
    k2 = kx**2 + ky**2
    k2[0, 0] = 1e-10  # avoid division by zero

    start = time.time()
    for step in range(steps):
        rho = deposit_density(cells, masses, N, L, dx)
        phi = np.real(ifft2(-fft2(rho) / k2))
        fx = (np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)) * (-0.5 / dx)
        fy = (np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0)) * (-0.5 / dx)
        F = interpolate_force(cells, fx, fy, N, L, dx)
        cells += G * F * dt
    elapsed = time.time() - start

    pm_times.append(elapsed)
    print(f"   → {elapsed:.2f} s for N={N}")

def naive_forces(cells):
    N = cells.shape[0]
    F = np.zeros_like(cells)
    for i in range(N):
        for j in range(i + 1, N):
            dx = cells[j,0] - cells[i,0]
            dy = cells[j,1] - cells[i,1]
            dist = np.sqrt(dx*dx + dy*dy) + 1e-10
            f = np.exp(-dist) / dist
            fx = dx * f
            fy = dy * f
            F[i,0] += fx; F[i,1] += fy
            F[j,0] -= fx; F[j,1] -= fy
    return F

cells_test = np.copy(cells)
radii = np.full(Ncells, 0.5)  # uniform cell radius
weights = np.ones(Ncells)
_ = compute_total_forces(cells_test, radii, weights)

cells_naive = np.copy(cells)
start = time.time()

for step in range(steps):
    F, remote_total = compute_total_forces(cells_naive, radii, weights)
    cells_naive += F * DT

naive_time = time.time() - start
print(f"\nNaive pairwise time (REAL model): {naive_time:.2f} s")

# Plot results
plt.figure(figsize=(6,4))
plt.plot(grid_sizes, pm_times, 'o-', linewidth=2, label="PM algorithm")
plt.hlines(naive_time, grid_sizes[0], grid_sizes[-1], colors='r', linestyles='--', label="Naive pairwise (same number of cells)")
plt.xlabel("Grid size (N)")
plt.ylabel("Computation time (s)")
plt.title(f"PM computation time vs grid size ({Ncells} cells, {steps} steps)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("gridsize500cells.png", dpi=150)
plt.show()

print("\nBenchmark completed. Saved figure as pm_gridsize_vs_time.png")
