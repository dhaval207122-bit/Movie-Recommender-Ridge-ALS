import numpy as np
import matplotlib.pyplot as plt
from src.als import fit_als_dense

# 1. Toy 4x5 rating matrix (same as Phase 2)
R = np.array([
    [5.0, 3.0, np.nan, 1.0, np.nan],
    [4.0, np.nan, 2.0, 1.0, 3.0],
    [np.nan, 5.0, 4.0, np.nan, 2.0],
    [1.0, 2.0, np.nan, 5.0, 4.0],
])

# 2. Run Ridge ALS
d = 2
lambda_reg = 0.1
num_sweeps = 15
P, Q, history = fit_als_dense(R, d=d, lambda_reg=lambda_reg, num_sweeps=num_sweeps, seed=42)
R_hat = P @ Q.T

# Half-sweep x-axis: 0.0 (init), 0.5 (viewer), 1.0 (film), 1.5 (viewer), ...
sweeps = np.arange(len(history)) / 2.0

# 3. Create 3-panel visual
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# --- Panel 1: Objective vs. Sweep (Monotonicity Deliverable) ---
axes[0].plot(sweeps, history, marker="o", markersize=4, linewidth=2, color="#1f77b4")
axes[0].set_title(f"Objective vs. Sweep (d={d}, λ={lambda_reg})")
axes[0].set_xlabel("Sweep Number (0.5 = half-sweep)")
axes[0].set_ylabel("Regularized Objective J(P, Q)")
axes[0].grid(True, linestyle="--", alpha=0.5)

# --- Panel 2: Original Sparse Matrix R ---
cmap = plt.cm.YlGnBu.copy()
cmap.set_bad(color="#e0e0e0")  # Grey for missing NaNs
axes[1].imshow(R, cmap=cmap, vmin=1, vmax=5)
axes[1].set_title("Original Rating Matrix R (? = Missing)")
axes[1].set_xlabel("Film")
axes[1].set_ylabel("Viewer")
axes[1].set_xticks(range(R.shape[1]))
axes[1].set_yticks(range(R.shape[0]))
for u in range(R.shape[0]):
    for i in range(R.shape[1]):
        text = "?" if np.isnan(R[u, i]) else f"{R[u, i]:.0f}"
        axes[1].text(i, u, text, ha="center", va="center", color="black", fontweight="bold")

# --- Panel 3: Reconstructed Matrix P @ Q.T ---
im = axes[2].imshow(R_hat, cmap="YlGnBu", vmin=1, vmax=5)
axes[2].set_title("ALS Predicted Matrix (P @ Q.T)")
axes[2].set_xlabel("Film")
axes[2].set_ylabel("Viewer")
axes[2].set_xticks(range(R.shape[1]))
axes[2].set_yticks(range(R.shape[0]))
for u in range(R.shape[0]):
    for i in range(R.shape[1]):
        # Highlight originally missing cells in red so you can spot new predictions
        color = "crimson" if np.isnan(R[u, i]) else "black"
        axes[2].text(i, u, f"{R_hat[u, i]:.2f}", ha="center", va="center", color=color, fontweight="bold")

fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="Rating")
plt.tight_layout()
plt.savefig("phase2_convergence.png", dpi=150)
print("Saved plot to phase2_convergence.png")
plt.show()
