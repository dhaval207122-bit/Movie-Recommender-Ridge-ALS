# Matrix Factorisation: Film Recommendation via Ridge ALS

A from-scratch NumPy implementation of **Alternating Least Squares (ALS) with Ridge Regularization** for collaborative filtering, verified analytically and benchmarked on **MovieLens 100K (`u1.base` / `u1.test`)**.

---

## Project Structure

```text
├── .github/workflows/
│   └── tests.yml           # Automated pytest CI workflow
├── src/
│   ├── als.py              # Dense & sparse closed-form Ridge ALS solvers
│   ├── data.py             # Leak-free MovieLens loader, cold-start fallbacks, baseline
│   ├── evaluate.py         # Grid search & frequency-stratified test evaluation
│   ├── plot_phase2.py      # Half-sweep monotonicity & matrix reconstruction plots
│   └── demo.py             # Interactive Top-10 movie recommender demo
├── tests/
│   └── test_als.py         # 1D hand-check, monotonicity & single-rating unit tests
├── phase2_convergence.png
├── phase4_grid_search.png
└── requirements.txt
```

---

## 1. Mathematical Formulation & 1D Analytical Check

We minimize the regularized squared error strictly over observed viewer–film pairs $\Omega$:

$$J(P, Q) = \sum_{(u, i) \in \Omega} (r_{ui} - p_u^\top q_i)^2 + \lambda \left(\|P\|_F^2 + \|Q\|_F^2\right)$$

Fixing $Q$ decouples the problem into independent $d \times d$ Ridge Regression systems for each viewer $u$:

$$\left(\sum_{i \in \Omega_u} q_i q_i^\top + \lambda I_d\right) p_u = \sum_{i \in \Omega_u} r_{ui} q_i$$

**1D Hand-Check (`tests/test_als.py`):**  
For $q_1 = 1, q_2 = 2, r_1 = 3, r_2 = 5, \lambda = 1$:

$$p^* = \frac{1(3) + 2(5)}{1^2 + 2^2 + 1} = \frac{13}{6} \approx 2.1667$$

Verified via automated `pytest` unit test to within $10^{-10}$.

---

## 2. Toy Matrix Convergence & Monotonicity

Because each half-sweep solves a convex Ridge subproblem exactly, $J(P, Q)$ is mathematically guaranteed to be **non-increasing** after every viewer and film update.

![Phase 2 Convergence](phase2_convergence.png)

---

## 3. MovieLens 100K Evaluation (`u1.base` / `u1.test`)

- **Leak-free Pipeline:** `u1.base` (80,000 ratings) is split deterministically into 85% train / 15% validation. ID mappings and film means are fit strictly on the training split; `u1.test` (20,000 ratings) is held out for final evaluation.
- **Cold-Start Fallbacks:** Unseen viewers fall back to the film's training mean $\bar{r}_i$; unseen films fall back to the global training mean $\mu$.

### Validation Grid Search ($d \in \{2, 5, 10\}$, $\lambda \in \{0.01, \dots, 20\}$)

![Phase 4 Grid Search](phase4_grid_search.png)

### Final Test RMSE Comparison (Overall & Frequency-Stratified)

| Model | $d$ | Best $\lambda$ | Val RMSE | Test RMSE (All) | Test RMSE (Few, <20) | Test RMSE (Many, ≥20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Film-Mean Baseline** | — | — | 1.0203 | 1.0343 | 1.2320 | 1.0127 |
| **Ridge ALS (Best)** | **2** | **1.00** | **0.9291** | **0.9481** | **1.0905** | **0.9329** |
| Ridge ALS | 5 | 5.00 | 0.9597 | 0.9761 | 1.2439 | 0.9457 |
| Ridge ALS | 10 | 5.00 | 0.9866 | 1.0016 | 1.2626 | 0.9721 |

**Key Takeaway:** Compact latent dimension $d = 2$ with $\lambda = 1.0$ beats the Film-Mean Baseline across all buckets (cutting overall Test RMSE by **8.3%**, from `1.0343` to `0.9481`). Increasing $d$ to 5 or 10 overfits sparsely rated films (`Test (Few)` worsens to `1.2439` and `1.2626`, underperforming the simple film average).

---

## 4. Phase 5 Analysis: Single-Rating Film Behavior

Suppose film $i$ has only **one** training rating $r_{ui}$ from viewer $u$. Its Ridge normal equation is:

$$(p_u p_u^\top + \lambda I_d) q_i = r_{ui} p_u$$

- **Strict Positive Definiteness:** For any nonzero vector $v \in \mathbb{R}^d$, $v^\top (p_u p_u^\top + \lambda I_d) v = (p_u^\top v)^2 + \lambda \|v\|_2^2 > 0$ whenever $\lambda > 0$. Thus the matrix is always invertible and yields a unique solution even with 1 observation.
- **Closed-Form Direction:** Because $q_i^{\ast}$ must lie along $p_u$, substituting $q_i^{\ast} = c \, p_u$ gives:

$$q_i^{\ast} = \frac{r_{ui}}{\|p_u\|_2^2 + \lambda} \, p_u$$

- **Why Sparse Films Struggle at High $d$:** The learned vector $q_i^{\ast}$ has **zero component** in the $(d - 1)$-dimensional subspace orthogonal to $p_u$. For any other test viewer $v$ whose vector $p_v$ is nearly orthogonal to $p_u$ ($p_v^\top p_u \approx 0$), ALS predicts $p_v^\top q_i^{\ast} \approx 0$, causing large prediction errors on infrequent films as $d$ grows.


---

## 5. How to Reproduce

```bash
conda create -n movie-als python=3.11 -y
conda activate movie-als
pip install -r requirements.txt

# Download MovieLens 100K splits and movie titles into data/
mkdir -p data
curl -L -o data/ml-100k.zip https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip -j data/ml-100k.zip "ml-100k/u1.base" "ml-100k/u1.test" "ml-100k/u.item" -d data/

# Run unit tests (1D hand-check, monotonicity & single-rating)
python -m pytest -v

# Generate Phase 2 convergence plot
python -m src.plot_phase2

# Run Phase 4 grid search and MovieLens 100K evaluation
python -m src.evaluate

# Run the live interactive recommendation demo
python -m src.demo
```
