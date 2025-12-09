import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftfreq
from numba import njit

# ============================================================
# PARAMETERS
# ============================================================
L = 10.0
dt = 0.005
steps = 500

REVERSE_LAMBDA = 1.0
ELIMINATION_BIAS = 2.5
ADHESION_BIAS = 0.3
G = 1.0

cell_counts = [10, 50, 100, 200, 400, 800, 2000, 5000]
pm_times = []
naive_times = []

# ============================================================
# INITIALIZATION
# ============================================================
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
    radii = np.full(Ncells, 0.5)
    weights = np.ones(Ncells)
    return cells, masses, radii, weights

# ============================================================
# REPULSION — NEIGHBOR LIST (used by BOTH naive & PM)
# ============================================================
@njit
def build_cell_list(cells, L, rc):
    M = int(L / rc)
    head = -np.ones((M, M), np.int32)
    linked = -np.ones(len(cells), np.int32)

    for p in range(len(cells)):
        x, y = cells[p]
        i = int((x + L/2) / rc) % M
        j = int((y + L/2) / rc) % M
        linked[p] = head[j, i]
        head[j, i] = p
    return head, linked, M

@njit
def repulsion_neighborlist(cells, radii, L, rc):
    head, linked, M = build_cell_list(cells, L, rc)
    F_rep = np.zeros_like(cells)

    for j in range(M):
        for i in range(M):
            for dj in (-1,0,1):
                for di in (-1,0,1):
                    ni = (i + di) % M
                    nj = (j + dj) % M

                    p1 = head[j,i]
                    while p1 != -1:
                        p2 = head[nj,ni]
                        while p2 != -1:

                            if p2 > p1:
                                # standard repulsion law
                                dx = cells[p1,0] - cells[p2,0]
                                dy = cells[p1,1] - cells[p2,1]
                                dist = np.sqrt(dx*dx + dy*dy)
                                R = radii[p1] + radii[p2]

                                if dist < R and dist != 0.0:
                                    overlap = (1.0 - dist/R)**2
                                    mag = overlap*(ELIMINATION_BIAS-ADHESION_BIAS)/dist
                                    fx = dx*mag
                                    fy = dy*mag

                                    F_rep[p1,0] += fx
                                    F_rep[p1,1] += fy
                                    F_rep[p2,0] -= fx
                                    F_rep[p2,1] -= fy

                            p2 = linked[p2]
                        p1 = linked[p1]
    return F_rep

# ============================================================
# NAIVE ATTRACTION — O(N^2)
# ============================================================
@njit
def naive_remote_force(cells, weights):
    N = len(cells)
    F = np.zeros_like(cells)

    for i in range(N):
        for j in range(i+1, N):
            dx = cells[j,0] - cells[i,0]
            dy = cells[j,1] - cells[i,1]
            dist = np.sqrt(dx*dx + dy*dy)
            if dist == 0.0:
                continue
            strength = weights[i]*weights[j] * np.exp(-dist*REVERSE_LAMBDA) / dist

            fx = dx*strength
            fy = dy*strength

            F[i,0] += fx; F[i,1] += fy
            F[j,0] -= fx; F[j,1] -= fy

    return F

# ============================================================
# PARTICLE-MESH ATTRACTION
# ============================================================
@njit
def deposit_density(cells, masses, N, L, dx):
    rho = np.zeros((N,N))
    for n in range(len(cells)):
        i = int((cells[n,0]+L/2)/dx) % N
        j = int((cells[n,1]+L/2)/dx) % N
        rho[j,i] += masses[n]/dx**2
    return rho

@njit
def interpolate_force_PartMes(cells, fx, fy, N, L, dx):
    F = np.zeros_like(cells)
    for n in range(len(cells)):
        i = int((cells[n,0]+L/2)/dx) % N
        j = int((cells[n,1]+L/2)/dx) % N
        F[n,0] = fx[j,i]
        F[n,1] = fy[j,i]
    return F

# ---------------------------
# JIT / FFT warm-up 
# ---------------------------
print("Warming up JIT and kernels...")

# small temporary test arrays
tmp_Ngrid = 64
tmp_cells, tmp_masses, tmp_radii, tmp_weights = init_cells(50)
tmp_dx = L / tmp_Ngrid

# 1) Warm up Particle-Mesh kernels (deposit + interpolate)
# deposit_density is njit -> compile on first call
rho = deposit_density(tmp_cells, tmp_masses, tmp_Ngrid, L, tmp_dx)

# create fake fx, fy grids matching tmp_Ngrid to use with interpolate
fx_grid = np.zeros((tmp_Ngrid, tmp_Ngrid))
fy_grid = np.zeros((tmp_Ngrid, tmp_Ngrid))
# interpolate_force_PartMes is njit -> compile on first call
F_pm = interpolate_force_PartMes(tmp_cells, fx_grid, fy_grid, tmp_Ngrid, L, tmp_dx)

# 2) Warm up neighbor-list repulsion
# repulsion_neighborlist is njit -> compile on first call
F_rep = repulsion_neighborlist(tmp_cells, tmp_radii, L, rc=1.0)

# 3) Warm up naive remote (pairwise) attraction
# naive_remote_force is njit -> compile on first call
F_remote = naive_remote_force(tmp_cells, tmp_weights)

# 4) If you have any combined helper wrappers (e.g. compute_total_forces),
#    warm them too by calling them with small arrays. Example name:
#    compute_total_forces_naive(cells, radii, weights)  # only if you defined it
# (If you didn't define such wrapper, skip this step.)

print("Warm-up done.\n")


# ============================================================
# BENCHMARK LOOP
# ============================================================
for Ncells in cell_counts:
    print(f"\n=== Benchmark {Ncells} cells ===")

    # choose grid proportional to sqrt(Ncells)
    Ngrid = int(max(64, min(512, np.ceil(np.sqrt(Ncells))*4)))
    dx = L / Ngrid

    # FFT wavenumbers
    kx = 2*np.pi*fftfreq(Ngrid, d=dx)
    ky = 2*np.pi*fftfreq(Ngrid, d=dx)
    kx, ky = np.meshgrid(kx, ky)
    k2 = kx**2 + ky**2
    k2[0,0] = 1e-10

    # ======================================================
    # PM TIMING
    # ======================================================
    cells, masses, radii, weights = init_cells(Ncells)
    start = time.time()

    for s in range(steps):
        rho = deposit_density(cells, masses, Ngrid, L, dx)

        phi = np.real(ifft2(-fft2(rho)/k2))
        fx = (np.roll(phi,-1,axis=1)-np.roll(phi,1,axis=1))*(-0.5/dx)
        fy = (np.roll(phi,-1,axis=0)-np.roll(phi,1,axis=0))*(-0.5/dx)

        F = interpolate_force_PartMes(cells, fx, fy, Ngrid, L, dx)

        # add SAME repulsion as naive
        rc = 2.0*np.max(radii)
        F -= repulsion_neighborlist(cells, radii, L, rc)

        cells += G*F*dt

    pm_times.append(time.time()-start)

    # ======================================================
    # NAIVE TIMING (fair: BOTH use neighbor-list repulsion)
    # ======================================================
    cells, masses, radii, weights = init_cells(Ncells)
    start = time.time()

    for s in range(steps):
        F = naive_remote_force(cells, weights)

        rc = 2.0*np.max(radii)
        F -= repulsion_neighborlist(cells, radii, L, rc)

        cells += G*F*dt

    naive_times.append(time.time()-start)

# ============================================================
# PLOT
# ============================================================
plt.figure(figsize=(7,4))
plt.plot(cell_counts, naive_times, "o-", label="Naive")
plt.plot(cell_counts, pm_times, "s-", label="PM")
plt.xlabel("Number of cells")
plt.ylabel("Computation time (s)")
plt.title("Benchmark: Naive vs Particle–Mesh")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("benchmark_PM_vs_naive.png", dpi=150)

print("\nSaved plot: benchmark_PM_vs_naive.png")
