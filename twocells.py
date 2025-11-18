import numpy as np
from scipy.fft import fft2, ifft2, fftfreq
from numba import njit
import os, time
import matplotlib.pyplot as plt

# --- Simulation parameters ---
N = 128              # Grid size
L = 10.0             # Domain size
dx = L / N
dt = 0.005
steps = 1000
Ncells = 10000  
rseed = 1
G = 1.0              # Attraction strength
SAVE_FRAMES = False  # Set to True to generate PNGs during run, slows down simulation

ELIMINATION_BIAS = 2.5      # repulsion strength
ADHESION_BIAS = 0.3         # adhesion (reduces repulsion)

# Initialize cell positions and masses 
np.random.seed(rseed)
# Parameters for circular initialization
center = np.array([0.0, 0.0])  # domain center
radius_mean = 3.0              # mean radius of circle (distance from center)
radius_std = 0.5               # random spread around that radius

# Random angles and radii
angles = np.random.uniform(0, 2 * np.pi, Ncells)
radii_circle = np.clip(np.random.normal(radius_mean, radius_std, Ncells), 0, L/2.2)

# Convert polar -> cartesian coordinates
cells = np.column_stack((
    center[0] + radii_circle * np.cos(angles),
    center[1] + radii_circle * np.sin(angles)
))

radii = np.full(Ncells, 0.5)  # physical cell radius for repulsion
masses = np.ones(Ncells)
# Prepare FFT wave numbers 
kx = 2 * np.pi * fftfreq(N, d=dx)
ky = 2 * np.pi * fftfreq(N, d=dx)
kx, ky = np.meshgrid(kx, ky)
k2 = kx**2 + ky**2
k2[0, 0] = 1e-10  # avoid division by zero

# Vectorized + Numba accelerated helper functions 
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
    F_rep = np.zeros_like(cells)
    for n in range(cells.shape[0]):
        x, y = cells[n]
        i = int((x + L/2) / dx) % N
        j = int((y + L/2) / dx) % N
        fxrep, fyrep = calc_volume_exclusion(cells[j], radii[j], cells[i], radii[i])
        F_rep[i, 0] += fxrep
        F_rep[i, 1] += fyrep
        F_rep[j, 0] -= fxrep   # Newton's 3rd law
        F_rep[j, 1] -= fyrep
        F[n, 0] = fx[j, i]
        F[n, 1] = fy[j, i]
    return F - F_rep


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

#os.makedirs("frames", exist_ok=True)

# Simulation
print("Starting simulation...")
start_time = time.time()
positions = np.zeros((steps, len(masses), 2))
for step in range(steps):
    # Deposit density field
    rho = deposit_density(cells, masses, N, L, dx)

    # Compute potential and force using FFT
    phi = np.real(ifft2(-fft2(rho) / k2))
    fx = (np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)) * (-0.5 / dx)
    fy = (np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0)) * (-0.5 / dx)

    # Interpolate and update positions
    F = interpolate_force(cells, fx, fy, N, L, dx)

    cells += G * F * dt

    if step % 100 == 0:

        mag_pm = np.mean(np.linalg.norm(F, axis=1))
        print(f"Step {step}: PM avg={mag_pm:.3f}")
    positions[step] = cells
    # Optional frame saving
    if SAVE_FRAMES and step % 10 == 0:
        plt.figure(figsize=(5,5))
        plt.imshow(phi, extent=[-L/2, L/2, -L/2, L/2], origin='lower', cmap='magma')
        plt.scatter(cells[:,0], cells[:,1], c='cyan', s=100, edgecolor='white')
        plt.title(f"Step {step}")
        plt.xlabel("x"); plt.ylabel("y")
        plt.colorbar(label="Potential")
        plt.tight_layout()
        plt.savefig(f"frames/frame_{step:04d}.png", dpi=120)
        plt.close()
np.save("cell_positions.npy", positions)
end_time = time.time()
total_time = end_time - start_time
print(f"Simulation completed in {total_time:.2f} s "
      f"({total_time/steps:.4f} s/step)")

#graph to compare time with number of grids
#evaluaate accuracy by comparing final positions