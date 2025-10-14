import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftfreq
import os
import time

# Simulation parameters 
N = 128              # Grid size
L = 10.0             # Domain size
dx = L / N
dt = 0.1
steps = 1000
G = 1.0              # Attraction strength

# Initialize cell positions and masses 
cells = np.array([[-2.0, 0.0],
                  [ 2.0, 0.0]])
masses = np.array([1.0, 1.0])

# Prepare FFT wave numbers 
kx = 2 * np.pi * fftfreq(N, d=dx)
ky = 2 * np.pi * fftfreq(N, d=dx)
kx, ky = np.meshgrid(kx, ky)
k2 = kx**2 + ky**2
k2[0, 0] = 1e-10

# Helper functions 
def deposit_density(cells, masses):
    rho = np.zeros((N, N))
    for (x, y), m in zip(cells, masses):
        i = int(np.floor((x + L/2) / dx)) % N
        j = int(np.floor((y + L/2) / dx)) % N
        rho[j, i] += m / dx**2
    return rho

def compute_potential(rho):
    rho_k = fft2(rho)
    phi_k = -rho_k / k2
    phi = np.real(ifft2(phi_k))
    return phi

def compute_force(phi):
    fx = np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)
    fy = np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0)
    fx *= -0.5 / dx
    fy *= -0.5 / dx
    return fx, fy

def interpolate_force(cells, fx, fy):
    F = []
    for x, y in cells:
        i = int(np.floor((x + L/2) / dx)) % N
        j = int(np.floor((y + L/2) / dx)) % N
        F.append([fx[j, i], fy[j, i]])
    return np.array(F)

# Create output folder
os.makedirs("frames", exist_ok=True)

start_time = time.time() #record time
# Simulation loop 
for step in range(steps):
    rho = deposit_density(cells, masses)
    phi = compute_potential(rho)
    fx, fy = compute_force(phi)
    F = interpolate_force(cells, fx, fy)
    cells += G * F * dt  # update positions

    # Save frame every few steps
    if step % 5 == 0:
        plt.figure(figsize=(5,5))
        plt.imshow(phi, extent=[-L/2, L/2, -L/2, L/2], origin='lower', cmap='magma')
        plt.scatter(cells[:,0], cells[:,1], c='cyan', s=100, edgecolor='white')
        plt.title(f"Step {step}")
        plt.xlabel("x"); plt.ylabel("y")
        plt.colorbar(label="Potential")
        plt.tight_layout()
        plt.savefig(f"frames/frame_{step:04d}.png", dpi=150)
        plt.close()


end_time = time.time()  # record end time
total_time = end_time - start_time
print(f"✅ Simulation completed in {total_time:.2f} seconds "
      f"({total_time/steps:.4f} s per step on average).")
