# Matrix Factorisation: Film Recommendation via Ridge ALS

A clean, from-scratch NumPy implementation of **Ridge-Regularised Alternating Least Squares (ALS)** for collaborative filtering, verified analytically on 1D and toy problems and evaluated end-to-end on **MovieLens 100K (`u1.base` / `u1.test`)**.

---

## Project Structure

```text
├── .github/workflows/
│   └── tests.yml               # Automated pytest CI workflow
├── src/
│   ├── __init__.py             # Package metadata
│   ├── als.py                  # Phase 1 & 2: Dense & sparse Ridge ALS solvers + objective checks
│   ├── data.py                 # Phase 3: MovieLens loader, leak-free split, baseline & fallbacks
│   ├── phase1_hand_check.py    # Phase 1: 1D analytical check (p* = 13/6) for dense & sparse solvers
│   ├── plot_phase2.py          # Phase 2: Toy-matrix monotonicity & matrix reconstruction plot
│   ├── evaluate.py             # Phase 4: Validation grid search & frequency-stratified u1.test eval
│   ├── phase5_analysis.py      # Phase 5: Single-rating film PD proof, closed form & orthogonality plot
│   ├── demo.py                 # Interactive / CLI Top-10 movie recommender using u.item titles
│   └── check_viewer.py         # Compare one viewer's predictions with their real u1.test ratings
├── tests/
│   ├── test_als.py             # Unit tests for Phases 1, 2 & 5 (1D, monotonicity, equivalence, PD)
│   └── test_data.py            # Unit tests for Phases 3 & 4 (splits, indexing, baseline, fallbacks)
├── phase2_convergence.png      # Phase 2 deliverable plot
├── phase4_grid_search.png      # Phase 4 validation curve & stratified test RMSE comparison
├── phase5_single_rating.png    # Phase 5 ridge shrinkage & orthogonal-viewer plot
└── requirements.txt
```

---

## End-to-End Code Flow

```mermaid
flowchart TD
    P1["Phase 1: src/phase1_hand_check.py<br/>1D analytical check (p* = 13/6) on dense & sparse updates"]
    P2["Phase 2: src/plot_phase2.py<br/>4x5 toy matrix -> fit_als_dense & fit_als_sparse<br/>Verify half-sweep monotonicity -> phase2_convergence.png"]
    P3A["Phase 3: src/data.py<br/>Load u1.base (80,000 ratings)<br/>Deterministic 85% / 15% split (train_df / val_df)"]
    P3B["Leak-free build_index_maps(train_df)<br/>encode_interactions (unseen -> -1) & pregroup_ratings"]
    P3C["Fit FilmMeanBaseline + count_observations<br/>Verify cold-start fallbacks (u1.test untouched)"]
    P4A["Phase 4: src/evaluate.py<br/>Grid search d in {2, 5, 10} x lambda on val_df<br/>Select best lambda* per d by Validation RMSE"]
    P4B["Retrain Baseline & selected ALS models on 100% of u1.base<br/>Evaluate ONCE on u1.test (All / Few <20 / Many >=20)<br/>Save phase4_grid_search.png"]
    P5["Phase 5: src/phase5_analysis.py & src/demo.py<br/>Single-rating PD & orthogonality analysis -> phase5_single_rating.png<br/>Top-10 recommender demo using u.item"]

    P1 --> P2 --> P3A --> P3B --> P3C --> P4A --> P4B --> P5
```

---

## 1. Phase 1: Mathematical Formulation & 1D Analytical Check

We minimise the regularised squared error strictly over observed viewer–film pairs $\Omega$ with penalty $\lambda > 0$:

$$J(P, Q) = \sum_{(u, i) \in \Omega} (r_{ui} - p_u^\top q_i)^2 + \lambda \left(\sum_u \|p_u\|_2^2 + \sum_i \|q_i\|_2^2\right)$$

Although $J(P, Q)$ is not jointly convex because of the $p_u^\top q_i$ product, freezing one factor matrix decouples the objective into independent, strictly convex $d \times d$ ridge problems:

- **Viewer update (fix $Q$):** $\left(\sum_{i \in \Omega_u} q_i q_i^\top + \lambda I_d\right) p_u = \sum_{i \in \Omega_u} r_{ui} q_i$
- **Film update (fix $P$):** $\left(\sum_{u \in \Omega_i} p_u p_u^\top + \lambda I_d\right) q_i = \sum_{u \in \Omega_i} r_{ui} p_u$

Because $\lambda > 0$, each system matrix is positive semidefinite plus $\lambda I_d$, hence strictly positive definite and uniquely solvable via `np.linalg.solve`.

**1D Hand-Check (`src/phase1_hand_check.py` & `tests/test_als.py`):**  
Given $q_1 = 1, q_2 = 2, r_1 = 3, r_2 = 5, \lambda = 1$, minimising $(3 - p)^2 + (5 - 2p)^2 + p^2 = 6p^2 - 26p + 34$ yields:

$$p^{\ast} = \frac{1(3) + 2(5)}{1^2 + 2^2 + 1} = \frac{13}{6} \approx 2.1667$$

Compared to the unregularised estimate $13/5 = 2.6$, ridge shrinks $p^{\ast}$ toward $0$. Both `update_viewers` (dense) and `update_viewers_sparse` match $13/6$ to machine precision (`abs err = 0.00e+00`).

---

## 2. Phase 2: Toy Matrix Convergence & Monotonicity

Because each half-sweep solves every viewer or film subproblem globally, the objective satisfies:

$$J(P^{(t+1)}, Q^{(t)}) \le J(P^{(t)}, Q^{(t)}) \quad \text{and} \quad J(P^{(t+1)}, Q^{(t+1)}) \le J(P^{(t+1)}, Q^{(t)})$$

On a $4 \times 5$ incomplete ratings matrix ($d = 2, \lambda = 0.5, 15$ sweeps), `fit_als_dense` and `fit_als_sparse` agree to `< 1e-10` and monotonically decrease $J(P, Q)$ from `167.34` to `21.08`, with reconstructed ratings staying realistically within `[0.77, 4.97]`.

![Phase 2 Convergence](phase2_convergence.png)

---

## 3. Phase 3: MovieLens 100K Data Pipeline & Cold-Start Fallbacks

- **Strict Split Discipline:** `u1.base` (80,000 ratings) is split deterministically (`seed=42`) into 85% train (68,000) and 15% validation (12,000). ID maps, observation counts, and film means are fit strictly on the training split; `u1.test` (20,000 ratings) stays completely untouched during Phase 3 and hyperparameter tuning.
- **Film-Mean Baseline:** Predicts each film's training mean $\bar{r}_i$, falling back to the global training mean $\mu$ for unseen films (`Val RMSE = 1.0203`).
- **Explicit ALS Cold-Start / Untrained-Factor Fallback Rules (`predict_als_with_fallbacks`):**
  1. Both viewer and film trained (`count > 0`): dot product $p_u^\top q_i$ (with optional `[1, 5]` clipping).
  2. Viewer untrained, film trained: film training mean $\bar{r}_i$.
  3. Film untrained (regardless of viewer): global training mean $\mu$.

---

## 4. Phase 4: Validation Grid Search & Final Test Evaluation

Hyperparameters $d \in \{2, 5, 10\}$ and $\lambda \in \{0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0\}$ were tuned on the 15% validation split (25 sweeps per fit, monotonicity verified at every half-sweep). After selecting the best $\lambda^{\ast}$ per $d$, the Film-Mean Baseline and each selected Ridge ALS model were **retrained on 100% of `u1.base` (80,000 ratings)** and evaluated once on `u1.test` (20,000 ratings; 0 unseen viewers, 32 unseen film ratings; `Few < 20` = 1,471 ratings, `Many >= 20` = 18,529 ratings).

![Phase 4 Grid Search and Stratified Test RMSE](phase4_grid_search.png)

| Model | $d$ | Best $\lambda$ | Val RMSE | Test RMSE (All) | Test RMSE (Few, <20) | Test RMSE (Many, ≥20) | Test RMSE Clipped `[1, 5]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Film-Mean Baseline** | — | — | 1.0203 | 1.0334 | 1.2708 | 1.0122 | 1.0334 |
| **Ridge ALS (Best)** | **2** | **1.00** | **0.9281** | **0.9360** | **1.0936** | **0.9223** | **0.9348** |
| Ridge ALS | 5 | 5.00 | 0.9576 | 0.9521 | 1.2261 | 0.9269 | 0.9475 |
| Ridge ALS | 10 | 5.00 | 0.9865 | 0.9767 | 1.2387 | 0.9529 | 0.9688 |

**Key Takeaways:**
- Compact latent dimension $d = 2$ with $\lambda = 1.00$ wins on validation (`0.9281`) and reduces overall unclipped Test RMSE by **9.4%** (`1.0334` to `0.9360`, or `0.9348` when clipped to `[1, 5]`), beating the baseline on both infrequent and frequent films. Results are highly stable across random seeds (`0.9359 ± 0.0003` over seeds `0..4`) and within `0.0006` of 80-sweep convergence.
- Notice that the `< 20` vs. `>= 20` split aligns closely with the median film training count in `u1.base` (`22` ratings). Larger dimensions ($d = 5, 10$) require stronger regularisation ($\lambda = 5.00$) and degrade on sparse films (`Few < 20` worsens from `1.0936` to `1.2261` and `1.2387`), while remaining strong on well-rated films (`Many >= 20`).

---

## 5. Phase 5: Dimension Benefit by Frequency & Single-Rating Film Behaviour

### 5.1 Which Films Benefit from Increasing $d$?

Breaking `u1.test` into finer training-frequency tiers shows why higher $d$ helps data-rich films while hurting rare ones:

| Film Training Count in `u1.base` | Test Pairs | Film-Mean Baseline | Ridge ALS ($d=2, \lambda=1$) | Ridge ALS ($d=5, \lambda=5$) | Ridge ALS ($d=10, \lambda=5$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Very Rare (`< 5`)** | 285 | 1.5093 | **1.3005** | 1.6709 | 1.6810 |
| **Infrequent (`5–19`)** | 1,186 | 1.2065 | **1.0378** | 1.0926 | 1.1064 |
| **Moderate (`20–99`)** | 7,494 | 1.0494 | **0.9449** | 0.9631 | 0.9864 |
| **Popular (`>= 100`)** | 11,035 | 0.9861 | 0.9067 | **0.9014** | 0.9294 |

Popular films (`>= 100` ratings, over half of `u1.test`) have enough observations to pin down extra latent taste axes, so increasing $d$ from `2` to `5` **reduces** their Test RMSE (`0.9067` $\to$ `0.9014`). Very rare films (`< 5` ratings) lack data to constrain extra dimensions, so $d = 5$ and $d = 10$ overfit and underperform even the film-mean baseline (`1.6709` vs. `1.5093`).

### 5.2 Single-Rating Film Analysis

For a film $i$ with only **one** training rating $r_{ui}$ from viewer $u$, the film normal equation is:

$$(p_u p_u^\top + \lambda I_d) q_i = r_{ui} p_u$$

- **Strict Positive Definiteness & Uniqueness:** For any nonzero $x \in \mathbb{R}^d$, $x^\top (p_u p_u^\top + \lambda I_d) x = (p_u^\top x)^2 + \lambda \|x\|_2^2 \ge \lambda \|x\|_2^2 > 0$. Its eigenvalues are $\|p_u\|_2^2 + \lambda$ along $p_u$ and $\lambda$ in all $d - 1$ orthogonal directions, so the matrix is always invertible and $q_i^{\ast}$ is unique:

$$q_i^{\ast} = \frac{r_{ui}}{\|p_u\|_2^2 + \lambda} \, p_u$$

- **Why Future Ratings Are Hard to Predict:** $q_i^{\ast}$ has zero component in the $(d - 1)$-dimensional subspace orthogonal to $p_u$. Any new viewer $v \perp p_u$ receives prediction $v^\top q_i^{\ast} = 0$ stars regardless of their true taste, and even viewer $u$ is shrunk below $r_{ui}$. As $d$ grows, more latent directions remain unconstrained by a lone rating.

![Phase 5 Single-Rating Analysis](phase5_single_rating.png)

---

## 6. How to Reproduce

```bash
conda create -n movie-als python=3.11 -y
conda activate movie-als
pip install -r requirements.txt

# Extract MovieLens 100K splits and movie titles into data/
mkdir -p data
curl -L -o data/ml-100k.zip https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip -o -j data/ml-100k.zip "ml-100k/u1.base" "ml-100k/u1.test" "ml-100k/u.item" -d data/

# Run full unit test suite (17 tests across Phases 1–5)
python -m pytest -v

# Phase 1: 1D analytical hand-check
python -m src.phase1_hand_check

# Phase 2: Toy matrix convergence & monotonicity plot
python -m src.plot_phase2

# Phase 3: MovieLens 100K pipeline & baseline verification (u1.test untouched)
python -m src.data

# Phase 4: Validation grid search, u1.base retraining & final u1.test evaluation
python -m src.evaluate

# Phase 5: Single-rating film PD & orthogonality analysis
python -m src.phase5_analysis

# Live Top-10 movie recommender demo (CLI or interactive)
python -m src.demo --viewer-id 1
python -m src.demo

# Check one viewer's predictions against their real held-out ratings (viewers 1-462)
python -m src.check_viewer --viewer-id 1
```
