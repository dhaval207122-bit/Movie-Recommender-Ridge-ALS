# Recommending Films by Solving Ridge Problems

**Project 12 · Matrix Factorisation via Alternating Least Squares (MovieLens 100K)**

Most viewers rate only a small fraction of available films, leaving an incomplete ratings table where standard SVD cannot be applied directly. We give each viewer $u$ a taste vector $p_u \in \mathbb{R}^d$ and each film $i$ an attribute vector $q_i \in \mathbb{R}^d$, using their inner product $p_u^\top q_i$ to predict ratings. Fitting those vectors strictly over the observed ratings with a ridge penalty turns matrix factorisation into an alternating sequence of small, exact ridge regression problems.

---

## Phase 1: Mathematical Formulation & 1D Hand Check

Let $\Omega$ denote the set of observed viewer–film pairs $(u, i)$. For latent dimension $d \ge 1$ and regularisation penalty $\lambda > 0$, we minimise the global objective:

$$
J(P, Q) = \sum_{(u, i) \in \Omega} \left(r_{ui} - p_u^\top q_i\right)^2 + \lambda \left(\sum_{u} \|p_u\|_2^2 + \sum_{i} \|q_i\|_2^2\right)
$$

Because $p_u^\top q_i$ multiplies two unknowns, $J(P, Q)$ is not jointly convex in $P$ and $Q$. However, holding one set of vectors fixed decouples the objective into independent, strictly convex $d \times d$ ridge problems:

- **Viewer update (fixing all film vectors $Q$):**

$$
\left(\sum_{i \in \Omega_u} q_i q_i^\top + \lambda I_d\right) p_u = \sum_{i \in \Omega_u} r_{ui} q_i
$$

- **Film update (fixing all viewer vectors $P$):**

$$
\left(\sum_{u \in \Omega_i} p_u p_u^\top + \lambda I_d\right) q_i = \sum_{u \in \Omega_i} r_{ui} p_u
$$

Adding $\lambda I_d$ with $\lambda > 0$ shifts every eigenvalue strictly above zero, making each linear system positive definite and uniquely solvable in closed form without a learning rate.

### 1D Warm-Up Verification

In one dimension ($d = 1$), suppose two films have fixed factors $1$ and $2$, a viewer gave them ratings $3$ and $5$, and $\lambda = 1$. Expanding the viewer's objective gives:

$$
J_u(p) = (3 - p)^2 + (5 - 2p)^2 + p^2 = 6p^2 - 26p + 34
$$

Setting the derivative $12p - 26 = 0$ (with second derivative $12 > 0$) yields the exact viewer update:

$$
p^{\ast} = \frac{1(3) + 2(5)}{1^2 + 2^2 + 1} = \frac{13}{6} \approx 2.1667
$$

Without regularisation ($\lambda = 0$), the solution would be $13/5 = 2.6$, illustrating how the ridge penalty gently shrinks estimates toward zero. Both the dense and sparse updates in our solver match $13/6$ to machine precision.

---

## Phase 2: Toy Ratings Table & Objective Monotonicity

Before scaling to MovieLens, we test the alternating updates on a small $4 \times 5$ incomplete ratings table containing five missing entries, initialising $P$ and $Q$ to small random values to break symmetry.

Because the viewer half-sweep replaces every viewer vector with the exact global minimiser of its ridge subproblem (while the previous vector remains a valid candidate), the total objective cannot increase. The same holds symmetrically on the film half-sweep:

$$
J(P^{(t+1)}, Q^{(t)}) \le J(P^{(t)}, Q^{(t)}) \quad \text{and} \quad J(P^{(t+1)}, Q^{(t+1)}) \le J(P^{(t+1)}, Q^{(t)})
$$

Across 15 sweeps (30 half-sweeps) with $d = 2$ and $\lambda = 0.5$, the objective drops monotonically at every step from **167.34** down to **21.08**, reconstructing the observed ratings closely and imputing realistic predictions between **0.77** and **4.97** stars for the missing pairs.

![Phase 2 Toy Matrix Convergence and Imputation](figures/phase2_convergence.png)

---

## Phase 3: MovieLens 100K Data Split, Baseline & Cold-Start Rules

We use the standard **u1.base** (80,000 ratings) and **u1.test** (20,000 ratings) split of MovieLens 100K:

1. **Validation split:** **u1.base** is divided deterministically into **85% training** (68,000 ratings) and **15% validation** (12,000 ratings). All ID mappings and film averages are computed strictly from the training portion, while **u1.test** is held out untouched until final evaluation.
2. **Film-Mean Baseline:** Predicts each film's training mean, falling back to the overall training mean (3.53 stars) for unseen films. Since this baseline ignores viewer identity, outperforming it confirms that the model captures genuine personal taste.
3. **Cold-Start Fallbacks for Untrained Factors:** Whenever a test pair involves a viewer or film with no training observations, we apply explicit fallback rules rather than predicting zero:

| Test Pair Scenario | Prediction Rule | Reason |
| :--- | :--- | :--- |
| **Both viewer and film trained** | Inner product $p_u^\top q_i$ | Both latent vectors are estimated from training data |
| **Unseen viewer, seen film** | Film's training mean | Film quality is known, while viewer taste is unknown |
| **Unseen film (for any viewer)** | Overall training mean | No observations exist to estimate $q_i$ or a film mean |

---

## Phase 4: Selecting Dimension & Penalty, and Test Evaluation

We evaluated dimensions $d \in \{2, 5, 10\}$ across regularisation penalties $\lambda \in \{0.01, 0.1, 0.5, 1, 2, 5, 10, 20\}$ on the validation split. After selecting the best penalty on validation, we retrained the baseline and chosen models on all 80,000 ratings of **u1.base** and measured Root Mean Squared Error (RMSE) **once** on **u1.test**.

Test errors are reported both overall and split between films with **few training ratings** (fewer than 20 ratings in **u1.base**; 1,471 test pairs) and films with **many training ratings** (20 or more ratings, near the dataset median of 22; 18,529 test pairs).

![Phase 4 Validation Curves and Stratified Test Error](figures/phase4_grid_search.png)

| Model | Dimension (d) | Selected Penalty (λ) | Validation RMSE | Test RMSE (All) | Test RMSE (Few, < 20) | Test RMSE (Many, ≥ 20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Film-Mean Baseline** | — | — | 1.0203 | 1.0334 | 1.2708 | 1.0122 |
| **Ridge ALS (Selected)** | **2** | **1.00** | **0.9281** | **0.9360** | **1.0936** | **0.9223** |
| Ridge ALS | 5 | 5.00 | 0.9576 | 0.9521 | 1.2261 | 0.9269 |
| Ridge ALS | 10 | 5.00 | 0.9865 | 0.9767 | 1.2387 | 0.9529 |

*(Clipping predictions to the 1–5 star range reduces the selected $d = 2$ Test RMSE slightly further to **0.9348**, and repeating training across different random seeds gives a stable **0.9359 ± 0.0003**.)*

### Key Findings

- **Personalisation beats popularity:** The validation-selected model ($d = 2, \lambda = 1.00$) lowers overall Test RMSE by **9.4%** compared with the Film-Mean Baseline (from 1.0334 down to 0.9360 stars), winning on both infrequent and frequent films.
- **Role of the ridge penalty:** Small $\lambda$ overfits sparse viewers and films, whereas overly large $\lambda$ ($\lambda = 20$) shrinks uncentred factors toward zero and pushes error back above the baseline.
- **Dimension vs. data density:** Increasing $d$ to 5 or 10 requires stronger regularisation ($\lambda = 5.00$) and degrades accuracy on rarely rated films (1.2261 and 1.2387 vs. 1.0936 at $d = 2$).

---

## Phase 5: Optional Investigation

### 1. Which Films Benefit from Increasing $d$?

Breaking **u1.test** into four finer training-frequency tiers highlights the contrast between data-rich and data-poor films:

| Film Training Count | Test Ratings | Film-Mean Baseline | Ridge ALS (d = 2, λ = 1) | Ridge ALS (d = 5, λ = 5) | Ridge ALS (d = 10, λ = 5) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Very Rare (< 5 ratings)** | 285 | 1.5093 | **1.3005** | 1.6709 | 1.6810 |
| **Infrequent (5–19 ratings)** | 1,186 | 1.2065 | **1.0378** | 1.0926 | 1.1064 |
| **Moderate (20–99 ratings)** | 7,494 | 1.0494 | **0.9449** | 0.9631 | 0.9864 |
| **Popular (≥ 100 ratings)** | 11,035 | 0.9861 | 0.9067 | **0.9014** | 0.9294 |

Popular films ($\ge 100$ ratings, covering more than half of **u1.test**) have enough observations to estimate richer preference structure, so moving from $d = 2$ to $d = 5$ **improves** their Test RMSE from **0.9067** to **0.9014**. Very rare films ($< 5$ ratings) lack data to pin down extra axes, causing $d = 5$ and $d = 10$ to overfit (1.6709 and 1.6810) and perform worse than the simple film average (1.5093).

### 2. Behaviour of a Film with Just One Rating

Suppose film $i$ received a single training rating $r_{ui}$ from viewer $u$ with vector $p_u \in \mathbb{R}^d$. Its ridge update solves:

$$
\left(p_u p_u^\top + \lambda I_d\right) q_i = r_{ui} p_u
$$

- **Unique closed-form vector:** For any nonzero $x \in \mathbb{R}^d$, $x^\top (p_u p_u^\top + \lambda I_d) x = (p_u^\top x)^2 + \lambda \|x\|_2^2 \ge \lambda \|x\|_2^2 > 0$ whenever $\lambda > 0$. Because its eigenvalues are $\|p_u\|_2^2 + \lambda$ along $p_u$ and $\lambda$ in all $d - 1$ orthogonal directions, the matrix is strictly positive definite and uniquely determines $q_i^{\ast}$ in a single update:

$$
q_i^{\ast} = \frac{r_{ui}}{\|p_u\|_2^2 + \lambda} \, p_u
$$

- **Why future ratings remain hard to predict:** That lone rating constrains $q_i^{\ast}$ only along the direction of $p_u$; across the remaining $d - 1$ perpendicular directions, the ridge penalty pulls $q_i^{\ast}$ to zero. Any future viewer $v$ whose taste vector is orthogonal to $p_u$ ($v^\top p_u = 0$) receives a predicted rating of $v^\top q_i^{\ast} = 0$ stars regardless of their true preference, and higher dimensions leave more directions unconstrained.

![Phase 5 Single-Rating Shrinkage and Orthogonal Viewer Prediction](figures/phase5_single_rating.png)

---

## Running the Project

After installing `requirements.txt` and placing the MovieLens 100K files (`u1.base`, `u1.test`, `u.item`) in `data/`:

```bash
python -m pytest -v
python -m src.evaluate
python -m src.demo --viewer-id 1
```
