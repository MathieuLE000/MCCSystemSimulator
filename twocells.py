import numpy as np
from scipy.fft import fft2, ifft2, fftfreq
from numba import njit
import os, time, subprocess, shutil
import matplotlib.pyplot as plt

# --- Simulation parameters ---
N = 128              # Grid size
L = 10.0             # Domain size
dx = L / N
dt = 0.1
steps = 1000
G = 1.0              # Attraction strength
SAVE_FRAMES = False  # Set to True to generate PNGs during run, slows down simulation

# Initialize cell positions and masses 
cells = np.array([[-2.0, 0.0],
                  [ 2.0, 0.0]])
masses = np.array([1.0, 1.0])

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
    for n in range(cells.shape[0]):
        x, y = cells[n]
        i = int((x + L/2) / dx) % N
        j = int((y + L/2) / dx) % N
        F[n, 0] = fx[j, i]
        F[n, 1] = fy[j, i]
    return F

os.makedirs("frames", exist_ok=True)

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
        print(f"Step {step}/{steps}")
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

