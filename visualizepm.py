import numpy as np
import matplotlib.pyplot as plt
import os, subprocess, shutil

# --- Settings ---
L = 10.0
SAVE_FRAMES = True     # save PNG frames
MAKE_VIDEO = True      # combine with ffmpeg
DATA_FILE = "pm_cell_positions.npy"  # file saved from simulation
FRAME_INTERVAL = 10    # skip frames to reduce total
FPS = 10               # output video framerate

# --- Load data ---
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Could not find {DATA_FILE}. Run simulation first.")
positions = np.load(DATA_FILE)   # shape = (steps, n_cells, 2)
steps = positions.shape[0]
print(f"📂 Loaded {steps} timesteps from {DATA_FILE}")

# --- Create output folder ---
if os.path.exists("frames_pm"):
   for f in os.listdir("frames_pm"):
    if f.endswith(".png"):
        os.remove(os.path.join("frames_pm", f))
os.makedirs("frames_pm", exist_ok=True)

# --- Generate frames ---
for step in range(0, steps, FRAME_INTERVAL):
    plt.figure(figsize=(5, 5))
    plt.xlim(-L/2, L/2)
    plt.ylim(-L/2, L/2)
    plt.scatter(positions[step, :, 0], positions[step, :, 1],
                c='cyan', s=100, edgecolor='white')
    plt.title(f"Step {step}")
    plt.xlabel("x"); plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(f"frames_pm/frame_{step:04d}.png", dpi=120)
    plt.close()

print(f"Saved frames to ./frames_vpm/")

#Get-ChildItem frames\frame_*.png | Sort-Object Name | ForEach-Object {                                                                            
#>>     $new = "frame_{0:d4}.png" -f $i
#>>     Rename-Item $_.FullName (Join-Path $_.DirectoryName $new)
#>>     $i++
#>> }
# ffmpeg -framerate 10 -i frames_viz/frame_%04d.png -pix_fmt yuv420p two_cells_simulation.mp4   on Windows
