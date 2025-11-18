import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftfreq
from numba import njit

# Simulation parameters
L = 10.0
N = 128
dx = L / N
dt = 0.005
steps = 200        # shorter for benchmarking
RECORD_POSITIONS = False

# Force parameters 
G = 1.0
ELIMINATION_BIAS = 2.5
ADHESION_BIAS = 0.3
REVERSE_LAMBDA = 1.0

# Benchmark settings  
cell_counts = [10, 50, 100, 200, 400, 800, 2000, 5000]  # number of cells to test
pm_times = []
naive_times = []

# Helper functions for PM simulation 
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

kx = 2 * np.pi * fftfreq(N, d=dx)
ky = 2 * np.pi * fftfreq(N, d=dx)
kx, ky = np.meshgrid(kx, ky)
k2 = kx**2 + ky**2
k2[0,0] = 1e-10

@njit
def deposit_density(cells, masses, N, L, dx):
    rho = np.zeros((N,N))
    for n in range(len(masses)):
        x, y = cells[n]
        i = int((x + L/2) / dx) % N
        j = int((y + L/2) / dx) % N
        rho[j,i] += masses[n]/dx**2
    return rho

@njit
def interpolate_force(cells, fx, fy, N, L, dx):
    F = np.zeros_like(cells)
    for n in range(cells.shape[0]):
        x, y = cells[n]
        i = int((x + L/2)/dx) % N
        j = int((y + L/2)/dx) % N
        F[n,0] = fx[j,i]
        F[n,1] = fy[j,i]
    return F

# Numba-accelerated naive force 
@njit
def calc_remote_force(target_pos, target_weight, cell_pos, cell_weight):
    dx = target_pos[0] - cell_pos[0]
    dy = target_pos[1] - cell_pos[1]
    dist = np.sqrt(dx*dx + dy*dy)
    if dist == 0.0:
        return 0.0, 0.0
    weight = cell_weight * target_weight
    fmag = weight * np.exp(-dist*REVERSE_LAMBDA)/dist
    return dx*fmag, dy*fmag

@njit
def calc_volume_exclusion(target_pos, target_radius, cell_pos, cell_radius):
    dx = target_pos[0]-cell_pos[0]
    dy = target_pos[1]-cell_pos[1]
    dist = np.sqrt(dx*dx + dy*dy)
    sum_radius = target_radius + cell_radius
    if dist<sum_radius and dist!=0.0:
        overlap_term = (1.0 - dist/sum_radius)**2
        fmag = overlap_term*(ELIMINATION_BIAS-ADHESION_BIAS)/dist
        return dx*fmag, dy*fmag
    return 0.0, 0.0

@njit
def compute_total_forces(cells, radii, weights):
    N = len(cells)
    F = np.zeros_like(cells)
    for i in range(N):
        for j in range(i+1, N):
            fx1, fy1 = calc_remote_force(cells[j], weights[j], cells[i], weights[i])
            fx2, fy2 = calc_volume_exclusion(cells[j], radii[j], cells[i], radii[i])
            fx = fx1+fx2
            fy = fy1+fy2
            F[i,0] += fx; F[i,1] += fy
            F[j,0] -= fx; F[j,1] -= fy
    return F

#  Run benchmarks 
for Ncells in cell_counts:
    N = int(max(64, min(512, np.ceil(np.sqrt(Ncells)) * 4)))
    dx = L / N
    print(f"\n=== Benchmarking with {Ncells} cells | PM grid size: {N}x{N} ===")

    # Recompute FFT wave numbers for this N
    kx = 2 * np.pi * fftfreq(N, d=dx)
    ky = 2 * np.pi * fftfreq(N, d=dx)
    kx, ky = np.meshgrid(kx, ky)
    k2 = kx**2 + ky**2
    k2[0, 0] = 1e-10
    cells, masses, radii, weights = init_cells(Ncells)
    
    # PM timing
    start = time.time()
    for step in range(steps):
        rho = deposit_density(cells, masses, N, L, dx)
        phi = np.real(ifft2(-fft2(rho)/k2))
        fx = (np.roll(phi,-1,axis=1)-np.roll(phi,1,axis=1))*(-0.5/dx)
        fy = (np.roll(phi,-1,axis=0)-np.roll(phi,1,axis=0))*(-0.5/dx)
        F = interpolate_force(cells, fx, fy, N, L, dx)
        cells += G*F*dt
        if step % 10 == 0:
            print(f"  PM Step {step+1}/{steps} for {Ncells} cells completed.")
    pm_times.append(time.time()-start)
    
    # Naive timing
    cells, masses, radii, weights = init_cells(Ncells)
    start = time.time()
    for step in range(steps):
        F = compute_total_forces(cells, radii, weights)
        cells += G*F*dt
        if step % 10 == 0:
            print(f"  Naive Step {step+1}/{steps} for {Ncells} cells completed.")
    naive_times.append(time.time()-start)
    
#  Plot results 
plt.figure(figsize=(6,4))
plt.plot(cell_counts, naive_times, 'o-', label="Naive pairwise")
plt.plot(cell_counts, pm_times, 's-', label="Particle-Mesh")
plt.xlabel("Number of cells")
plt.ylabel("Computation time (s)")
plt.title("PM vs Naive computation time")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("computation_time_comparison_gridchange.png", dpi=150)
print("Figure saved as computation_time_comparison.png")

