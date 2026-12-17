# A Sovereign Four-Dimensional Physical Operator for Autonomous Neural Dynamics: Energy Stability, Gauge Covariance, and Falsification on Real Transformer Trajectories

**Emirhan Yıldırım** — Invariant Computing Lab  
December 2026

## Abstract

An autonomous learned operator should be able to iterate its own state without external norm repair. We construct a finite three-spatial-plus-time universe with a positive finite Weil metric, an orthogonal connection on a four-component fiber, and a skew nonlinear edge law. A two-stage Cayley midpoint update turns this law into an algebraically energy-bounded learned modal operator. We investigate real internal trajectories of the open OLMoE mixture-of-experts transformer, using a sealed 8192-dimensional core and 64 dynamical modes. The extended experiment trains eight operators on eight consecutive layer transitions and tests four unseen deeper transitions. All five structure-preserving operators retain every test trajectory in both FP32 and FP64 over 1000 autonomous steps. The canonical maximum final energy ratio is 0.125843; the matched unconstrained MLP and PCA-MLP lose all finite-energy trajectories by that horizon. The spectral-normalized residual MLP retains 93.066% with extreme energy growth. The compiled connection reduces unseen-depth geometric action by 44.318%. A physical-tensor-only variant achieves comparable in-range modal prediction and lower depth-OOD error with 62.97-fold fewer trainable scalars than the complete canonical operator. The experiments distinguish the contributions of the integrator, connection and fixed nonlinear tensor by matched and ablated controls. The construction, negative controls and immutable numerical ledgers are released together.

ORCID: [0009-0002-5884-3660](https://orcid.org/0009-0002-5884-3660)

# Introduction and prior theoretical foundation

Residual neural maps are ordinarily optimized for finite-depth prediction. Their autonomous continuation, beyond the depth seen in training, is not automatically controlled by that objective. Here the governing dynamical law itself is the learned map: no teacher residual is added during autonomous evolution, and no post-step state normalization repairs the trajectory. We call this a *sovereign* operator in the specific sense that its modal state is evolved entirely by its own transition law. It is fitted to internal states of a frozen transformer, not to token logits.

The conceptual foundation is the author’s NATURA line of formal verification, in which syntax, rules and acceptance ledgers are explicit, and the NI theoretical/decision-architecture line, in which transformations are governed by internal structure. These antecedents motivate the separation of a mathematical construction from its empirical tests. The present paper is an independent study of finite dynamical operators; it does not rely on external claims of completeness or previously asserted continuum results. The accompanying code includes the finite Weil reconstruction associated with that research line (Yıldırım 2026). In geometric integration, preservation of quadratic invariants is a classical design principle (Hairer, Lubich, and Wanner 2006); our experiment combines that principle with a fixed, gauge-covariant nonlinear field construction and a real transformer trajectory task. Orthogonal Procrustes fitting (Sch"onemann 1966), low-rank spectral approximation (Eckart and Young 1936) and spectral normalization (Miyato et al. 2018) are explicit comparators rather than excluded alternatives.

Four falsifiable micro-hypotheses organize the study:

- **H1 (structure):** a positive metric, orthogonal transport and skew edge interaction give a positive, energy-controlled finite construction; controlled violations invalidate specified identities or bounds. A deliberately stronger finite-horizon growth criterion is tested, not assumed.
- **H2 (geometry):** a connection learned only on training trajectories reduces geometric action on held-out tokens and unseen deeper transitions; modal energy capture is compared to both flat transport and train-only optimal through-origin PCA.
- **H3 (autonomous evolution):** Cayley operators maintain finite, nonincreasing modal energy over the prescribed long horizon, including relative to a spectral-normalized residual competitor. PCA-Cayley tests whether the dynamic guarantee is independent of the chosen physical basis.
- **H4 (parameter efficiency and covariance):** a fixed physical tensor with a learned scalar and linear skew/damping terms may substitute for a large learned skew tensor, while jointly transporting the field and chart preserves the local gauge transformation law.

# Formal construction of the universe core

## M2: finite positive Weil metric

Let the spatial domain be a rectangular three-dimensional nearest-neighbor lattice with Dirichlet exterior, and let every site carry a real four-component fiber. Time is the evolution parameter; the term four-dimensional refers to the three spatial axes and time, with an independent four-component internal fiber. On the finite spline basis, set

$$h_\delta(u)=w e^{i\omega u}b_7((u-\delta)/w),\quad \delta=(i-j)s.$$

Here $b_7$ is the centered compactly supported degree-seven cardinal B-spline implemented in `core/original/`. Write $P_\delta$ for the sum of its two pole moments, $\Gamma_\delta$ for the archimedean integral with its exact tail term, and $\Lambda$ for the prime-power von Mangoldt coefficients. The finite Hermitian form is

$$K_{ij}=P_\delta-\sum_{p^k}\frac{\log p}{\sqrt{p^k}}[h_\delta(\log p^k)+h_\delta(-\log p^k)]+\Gamma_\delta.$$

Only prime powers within the compact support contribute. The evaluator compares independently computed decimal precisions before conversion to real FP64. Define $M=\operatorname{Re}(K)/(\operatorname{tr}(\operatorname{Re}K)/r)$, where $r$ is the fiber dimension. The metric is replicated on lattice sites in the reference gauge. No diagonal loading, positive-eigenvalue clipping or post-hoc modification is used. This finite construction fixes the actual Gram form employed in the simulations.

## V43: orthogonal transport and coercivity

For each positively oriented edge $i\to j$, let $A_{ij}\in O(r)$ and define the reverse link as $A_{ji}=A_{ij}^{T}$. For training observations $(p,q)$ embedded in the physical lattice, accumulate the edge cross-covariance over both directed layer-pair observations; the link is its polar factor. This minimizes the finite training least-squares mismatch

$$Q(A)=\tfrac12\sum_{(p,q),\,i\to j}\big(\|p_i-A_{ij}q_j\|^2+\|q_i-A_{ij}p_j\|^2\big).$$

The code evaluates this quantity through cross-covariance traces. Holonomy is the ordered product of four oriented links around an elementary plaquette. The Dirichlet connection operator and coupled positive generator are

$$(H_A z)_i=6z_i-\sum_{j\sim i}A_{ij}z_j,\qquad L=S H_A S+\gamma M,\qquad S=M^{1/2}.$$

The quadratic form of $H_A$ is the sum of squared edge differences and boundary contributions. Orthogonality yields $\|z_i-A_{ij}z_j\|\ge |\|z_i\|-\|z_j\||$. Comparing with the scalar Dirichlet lattice gap gives

$$L\succeq \lambda_{\rm lower}I,\qquad \lambda_{\rm lower}=\lambda_{\min}(M)\left[\gamma+\sum_{a=1}^3(2-2\cos(\pi/(n_a+1)))\right].$$

Under a local orthogonal gauge $G_i$, the field, links, metric, section and physical frame are jointly transported: $z_i'=G_i z_i$, $A_{ij}'=G_iA_{ij}G_j^T$, $M_i'=G_i M_i G_i^T$. This gives $L'=GLG^T$. The negative control deliberately scales the links away from orthogonality. Since reverse links are still transposes, self-adjointness remains intact; coercivity of the claimed bound need not remain intact. A Rayleigh quotient below the theoretical bound is sufficient to falsify it, without requiring an exact extremal eigensolve.

## M4: a skew finite nonlinear law

Let $s_i$ be the transported unit section and $c_i(a)=s_i^Ta_i$. On oriented edges the interaction uses the coefficient $\kappa(c_i(a)+c_j(a))/2$ multiplied by the signed link. The sign reverses on the reverse edge; the link becomes its transpose. Consequently the resulting operator $K(a)$ satisfies $K(a)^T=-K(a)$. With an invertible polynomial smoother $J=(I-\delta L)^8$ (the implementation chooses $\delta$ below the inverse spectral upper bound), define

$$\mathcal B(a,b)=J K(Ja)Jb.$$

Since $J$ is self-adjoint, $\langle c,\mathcal B(a,b)\rangle=-\langle b,\mathcal B(a,c)\rangle$. In particular $\langle x,\mathcal B(x,x)\rangle=0$. The field equation $\dot x=-\nu Lx-\mathcal B(x,x)$ thus has the continuous finite-system energy identity $d\|x\|^2/(2dt)=-\nu\langle x,Lx\rangle$.

Let $E$ be the first hidden-width columns of the sealed eigenframe, and $\Phi$ the low modes of the freshly compiled physical generator. A hidden row $h$ maps to modal coordinates by $hC$, where $C=E^T\Phi$. The chart may be a contraction because the selected physical modes can extend outside the span of $E$. In contrast, the PCA chart is an orthonormal through-origin basis in hidden space. The extracted tensor is $B_{abc}=\langle\phi_c,\mathcal B(\phi_a,\phi_b)\rangle$, skew in its final two indices. Numerical extraction checks this identity before taking the antisymmetric part to eliminate roundoff.

## The two-stage Cayley midpoint map

For modal row $x$, define $M_B(z)_{bc}=\sum_a z_a B_{abc}$. The learned tensor is $B=\alpha_B B_0+W_{\mathrm{skew}}$, with $\alpha_B=\mathrm{softplus}(a)$ and $W_{abc}=-W_{acb}$. Let $R^T=-R$, $D=\operatorname{diag}(\mathrm{softplus}(\gamma)\odot\lambda)\succeq0$ and $h>0$ be a learned step, parameterized by a sigmoid. In row convention, $A(z)=M_B(z)-R+D$. Predictor and corrector solve linear systems:

$$m_1(I+\tfrac h2 A(x))=x,\qquad m(I+\tfrac h2 A(m_1))=x,\qquad x^+=2m-x.$$

The symmetric part of the solve matrix is $I+hD/2\succ0$, which guarantees invertibility in exact arithmetic. Since $m=(x^++x)/2$ and $x^+-x=-hmA(m_1)$, multiplication by $m^T$ gives

$$\tfrac12(\|x^+\|^2-\|x\|^2)=-h\,mDm^T\le0.$$

This is the discrete energy law, independent of the magnitude of $x$ or the skew part of $A$. It gives conservation for zero damping and dissipation for nonnegative damping; no output normalization or projection to an energy sphere is needed. Floating-point errors are assessed by the numerical gates. This construction is a linearly implicit predictor-corrector Cayley map, rather than an iterative solve of the fully nonlinear implicit midpoint equation. For a smooth finite vector field the predictor approximates the midpoint to first order in the half-step, giving a second-order local-consistency construction for the frozen-skew corrector. The exact energy law itself does not require a time-accuracy claim.

# Experimental design and falsification protocol

The frozen base model is `allenai/OLMoE-1B-7B-0125` (Muennighoff et al. 2024) and the corpus is `Salesforce/wikitext`, WikiText-2 raw (Merity et al. 2017). The checkpoint has 6.9 billion total parameters; no base-model parameter is optimized. The code reads internal BF16 hidden states, promotes them to FP64 for geometry, and fits the modal operators separately. Model and dataset revisions and exact token-byte digests are provided in the ledger. The training/validation/test sizes are 8192, 2048, and 4096 tokens. Context windows contain 128 target tokens plus one preceding token or EOS. Empty text rows are excluded; tokenization and the fixed EOS policy are hashed before capture. The layer pre-hooks capture the input states of decoder layers H\[2..14\] in the extended experiment, and H\[4..8\] in the shorter experiment. Forward execution terminates at the final requested pre-hook, before logits. The new connection and the PCA basis are fit on H\[2..10\] training tokens only; H\[10..14\] test transitions are never used in fitting or validation selection.

The historical core was built as a 8192-dimensional finite field, saved with its FP64 eigenframe. The sealed artifact is not recomputed during either A100 experiment. Compiled and flat connections do require their own newly computed spectra, which are separately audited; this is not a recomputation of the sealed reference. The learned evolution acts on 64 modes, not all physical degrees of freedom. Its state is scaled by a single RMS estimated only from each chart’s training trajectories. The nonlinear tensor is correspondingly scaled to the modal units. For the initial coupling the train-only RMS of successive layer differences is compared to the RMS of the fixed tensor contraction. The scalar is initialized small enough to avoid a stiff initial step.

The preliminary V1.1 run used explicit RK4 and exposed long-horizon integration drift and loss instability. The refined protocol replaced it with the two-stage Cayley map for the intact law, scaled negative tensor perturbations by the physical tensor norm, introduced a positive train-calibrated coupling and used validation checkpoint selection. V1.2.2 tests the four-transition task; V1.3 expands the protocol to the full eight-transition task with a held-out four-transition depth segment. Their receipts are kept separately, including every failed gate.

## Falsification gates

A0 audits spectrum/coercivity, FP64 skew energy residual and gauge errors, then runs inviscid and viscous integrations on 16 real projected test states for 2000 steps at both specified step sizes. The inviscid drift threshold is $10^{-11}$; the pointwise energy and gauge thresholds are $10^{-13}$ and $10^{-12}$ respectively. Viscous maximum positive energy increment over initial energy must remain below $10^{-12}$. A1 flips the sign of the minimum metric eigenvalue and requires a negative quadratic form, failed Cholesky and constructor rejection. A2 tests nonorthogonal perturbations with per-edge Frobenius amplitudes 0.05 and 0.25 and scaling 1.25; each round-trip error must exceed 0.05 and the scaled-link Ritz witness must fall below the theoretical bound. A3 adds aligned or seeded symmetric perturbations of norm 5% or 20% of the original tensor. Every case must break the energy identity and show either diagnostic failure or maximum energy ratio greater than 1.20. The aligned 20% case must additionally produce diagnostic failure in Cayley and independent nonfinite RK4 evolution. The main Cayley horizon is 2,000 steps at 0.05; the aligned RK4 cross-check uses 0.005 for large tensor norm (above 10), otherwise 0.05. The additional fine Cayley run uses 0.005. A loss of positive symmetric part is recorded as a diagnostic stop, not an observation of an infinite state. RK4 distinguishes observed IEEE infinity from NaN after crossing the energy threshold. This hierarchy preserves the meaning of each failure.

## Learned operators and comparators

The full canonical and flat models learn the skew tensor increment, skew linear rotation, positive mode-wise damping, step and scalar coupling. For mode count $n$, the full trainable count is $n^2(n-1)/2+n(n-1)/2+n+2$. The PCA-Cayley and W-only variants remove the scalar and set the fixed tensor to zero. B0-only holds the skew tensor increment at zero and learns only scalar, rotation, damping and step. The matched residual MLP uses affine-SiLU-affine layers with a deterministic partial final connectivity pattern to obtain the exact count without inert padding. Its spectral-normalized version constrains the realized linear weights by power-iteration normalization (Miyato et al. 2018). PCA-MLP uses the same unconstrained residual network on the optimal through-origin train covariance basis. In all cases the complete state update, not a side residual from the frozen model, is iterated.

All eight models use 500 AdamW steps (Loshchilov and Hutter 2019) with a batch of 128 trajectories and identical randomly sampled layer starts and token indices. The loss is the mean of one-step and four-step recursive MSE. The common learning-rate schedule uses a 20-step linear warm-up to 0.001 followed by cosine decay to 0.00005; gradients are norm-clipped at 1.0, but **states are never clipped**. The spectral-normalized competitor alone uses weight decay 0.01, while the others use zero. The selected checkpoint minimizes four-step validation MSE over all valid starting depths at evaluation intervals of 25 steps (and the initial step). Exact trainable counts are reported, including the one-scalar exception for PCA-Cayley; the main matched gate checks the declared counts, not equality of FLOPs or parameter storage. All held-out accuracy measurements aggregate every valid starting depth for each horizon. The rollout starts at H\[2\] on all test tokens; it is autonomous, not an attempt to match a teacher beyond the observed horizon. FP64 evaluation is a precision-promoted copy of the selected FP32 checkpoint, not independently trained FP64 weights.

Relative L2 is the Frobenius norm of prediction error divided by the target norm, and cosine is the global flattened cosine. Captured energy is the sum of squared projected coordinates divided by ambient energy across the specified states. Long-horizon energy is measured relative to each starting state. Finite fraction is the fraction with finite computed squared energy throughout the trajectory; it need not imply a component is infinite when energy overflow occurs. Medians are over finite survivors. Gauge OOD compares physical output before and after local orthogonal transport: the four physical charts are transported, while Euclidean comparator charts are deliberately held fixed. This tests that specific structural distinction.

# Results

**Table 1. Finite-core audit on the two real A100 experiments.** The repeated intact-system checks and negative controls use the same source locks. Values below are rounded only for presentation; the numerical ledger records exact JSON values.

| Measure                                  | V1.2.2       | V1.3         |
|------------------------------------------|--------------|--------------|
| Finite Weil minimum eigenvalue           | 0.386859496  | 0.386859496  |
| Weil condition number                    | 3.768068     | 3.768068     |
| 45/55 decimal precision agreement        | 6.59098e-44  | 6.59098e-44  |
| Sealed metric discrepancy                | 0            | 0            |
| Compiled minimum eigenvalue              | 1.3239831    | 1.3808915    |
| Analytic lower bound                     | 1.2335875    | 1.2335875    |
| FP64 tensor energy error                 | 1.4339e-18   | 9.8510e-19   |
| Tensor gauge error                       | 6.7277e-16   | 6.9324e-16   |
| Chart gauge error                        | 2.5139e-15   | 2.4816e-15   |
| Inviscid max drift, $h=0.05$             | 4.8850e-14   | 2.2427e-14   |
| Inviscid max drift, $h=0.005$            | 2.2427e-14   | 2.3093e-14   |
| Viscous max positive increment, $h=0.05$ | 0            | 0            |
| Negative metric energy                   | -0.386859496 | -0.386859496 |
| Scaled-link Ritz witness                 | 0.75387682   | 0.82321586   |
| Aligned 20% RK4 first nonfinite step     | 212          | 367          |
| Random 5% maximum energy ratio           | 1.20561688   | 1.16081671   |
| A3 outcome                               | PASS         | FAIL         |
| Main acceptance gates                    | 10/10        | 9/10         |

Both runs completed on NVIDIA A100-SXM4-80GB, with recorded elapsed times 137.053 s and 352.649 s, respectively. The short experiment passes all ten primary gates. In the extended experiment, the intact energy law, positive metric, scaled-link counterexample, geometry, declared parameter counts, autonomous stability and gauge checks pass; the stronger A3 all-perturbation growth criterion fails. The aligned negative controls continue to show dramatic finite-step divergence.

**Table 1b. A2 round-trip transport errors.**

| Nonorthogonal perturbation | V1.2.2     | V1.3       |
|----------------------------|------------|------------|
| eps_0.05                   | 0.08108563 | 0.08119047 |
| eps_0.25                   | 0.4374625  | 0.4379867  |
| scale_1.25                 | 0.5625     | 0.5625     |

**Table 1c. Extended A3 negative controls.** Diagnostic stop is distinct from IEEE nonfiniteness.

| Perturbation | Energy identity error | Maximum energy ratio | Diagnostic stop |
|--------------|-----------------------|----------------------|-----------------|
| aligned 0.05 | 4.99376e-02           | 37640.36             | true            |
| aligned 0.2  | 1.96116e-01           | 8157.264             | true            |
| random 0.05  | 2.65115e-04           | 1.160817             | false           |
| random 0.2   | 1.04117e-03           | 1101906              | true            |

The aligned 20% independent RK4 run reaches a nonfinite energy/state at step 367; its last finite maximum energy ratio is 3.3155e+297. The corresponding fine-step Cayley run stops at step 364 after exceeding the diagnostic threshold. The random 5% case is reported without modification.

**Table 2a. Captured ambient energy by chart.** All percentages use the original ambient states as denominator.

| Chart      | Train   | Validation | Test    | Depth OOD |
|------------|---------|------------|---------|-----------|
| Canonical  | 57.544% | 59.642%    | 58.225% | 50.457%   |
| Flat       | 0.379%  | 0.293%     | 0.366%  | 0.674%    |
| PCA-Cayley | 92.338% | 92.957%    | 91.599% | 80.214%   |

**Table 2b. Connection action on observed and unseen depth.**

| Split      | Identity Q  | Compiled Q  | Reduction |
|------------|-------------|-------------|-----------|
| Train      | 1067094.871 | 537801.454  | 49.601%   |
| Validation | 354276.658  | 173953.103  | 50.899%   |
| Test       | 540766.495  | 269411.130  | 50.180%   |
| Depth OOD  | 2481242.287 | 1381603.605 | 44.318%   |

The connection retains a strong action reduction on unseen depth, without access to the deeper transitions during fitting. Its low physical modes capture substantially more hidden-state energy than flat transport. Through-origin PCA captures the greatest energy; it directly optimizes this criterion, whereas the physical chart is determined by the coupled generator.

**Table 3a. Long-horizon behavior at 1,000 steps.** Each precision cell is finite fraction / maximum final energy ratio. Gauge error is measured on the selected model in FP64.

| Model        | DOF    | FP32                 | FP64                 | Gauge error |
|--------------|--------|----------------------|----------------------|-------------|
| Canonical    | 131106 | 100.000% / 0.125853  | 100.000% / 0.125843  | 9.4523e-16  |
| Flat         | 131106 | 100.000% / 0.0538134 | 100.000% / 0.0538096 | 1.7142e-15  |
| PCA-Cayley   | 131105 | 100.000% / 0.211929  | 100.000% / 0.211956  | 8.5654e-01  |
| MLP          | 131106 | 0.000% / INF         | 0.000% / INF         | 9.7589e-01  |
| Spectral MLP | 131106 | 91.162% / INF        | 93.066% / INF        | 9.4103e-01  |
| PCA-MLP      | 131106 | 0.000% / INF         | 0.000% / INF         | 8.7142e-01  |
| B0-only      | 2082   | 100.000% / 0.119028  | 100.000% / 0.119023  | 9.5320e-16  |
| W-only       | 131105 | 100.000% / 0.131297  | 100.000% / 0.131285  | 9.4374e-16  |

For every structure-preserving operator, the all-step maximum ratio (including the initial state) is 1.0 for the canonical FP64 path, and all-step checks pass across both precisions and all five variants. Standard residual networks can attain competitive finite-depth errors while generating uncontrolled autonomous trajectories. For the spectral-normalized residual model, the final FP64 median energy among survivors reaches 3.8348e+39. Spectral normalization of component weights does not by itself make a residual update a nonexpansive map; the experiment exposes that difference.

**Table 3b. In-range modal accuracy.** Each cell is relative L2 (percent) / global cosine.

| Model        | One step          | Four steps        | Eight steps       |
|--------------|-------------------|-------------------|-------------------|
| Canonical    | 28.673% / 0.96948 | 51.803% / 0.90184 | 99.794% / 0.07442 |
| Flat         | 55.027% / 0.83499 | 84.362% / 0.53703 | 95.600% / 0.29339 |
| PCA-Cayley   | 29.356% / 0.96632 | 54.186% / 0.87755 | 99.808% / 0.08436 |
| MLP          | 24.516% / 0.97149 | 39.714% / 0.91776 | 87.122% / 0.49229 |
| Spectral MLP | 25.025% / 0.97011 | 41.368% / 0.91044 | 97.378% / 0.34293 |
| PCA-MLP      | 24.877% / 0.97080 | 38.898% / 0.92138 | 88.959% / 0.49307 |
| B0-only      | 28.663% / 0.96952 | 51.783% / 0.90200 | 99.797% / 0.07375 |
| W-only       | 28.669% / 0.96950 | 51.796% / 0.90189 | 99.795% / 0.07423 |

**Table 3c. Zero-shot depth-OOD modal accuracy (L10–L14).**

| Model        | One step          | Four steps        |
|--------------|-------------------|-------------------|
| Canonical    | 18.993% / 0.98573 | 58.947% / 0.86246 |
| Flat         | 59.777% / 0.80442 | 92.813% / 0.38652 |
| PCA-Cayley   | 18.446% / 0.98754 | 48.419% / 0.97452 |
| MLP          | 15.959% / 0.98886 | 38.000% / 0.96460 |
| Spectral MLP | 15.303% / 0.98932 | 32.337% / 0.98748 |
| PCA-MLP      | 15.517% / 0.98808 | 38.105% / 0.93332 |
| B0-only      | 17.456% / 0.98885 | 45.559% / 0.98729 |
| W-only       | 17.867% / 0.98804 | 47.559% / 0.97069 |

The extended protocol is more demanding than the short experiment. In the short experiment the canonical four-step relative error is 15.707%; the extended shared map must account for a broader range of transition behavior and does not preserve short-horizon accuracy at that level. The unconstrained and spectral-normalized models have better short-horizon errors on several comparisons. The stability result does not imply accurate teacher extrapolation.

**Table 4. Physical ablation on the canonical chart.** The counts are trainable scalars, not total serialized parameters. Accuracy cells are L2 / cosine.

| Model     | DOF    | Best step | In-range 4        | OOD 4             |
|-----------|--------|-----------|-------------------|-------------------|
| Canonical | 131106 | 475       | 51.803% / 0.90184 | 58.947% / 0.86246 |
| B0-only   | 2082   | 500       | 51.783% / 0.90200 | 45.559% / 0.98729 |
| W-only    | 131105 | 500       | 51.796% / 0.90189 | 47.559% / 0.97069 |

B0-only achieves comparable in-range accuracy and lower depth-OOD error than the complete canonical model with 62.97 times fewer trainable scalars. W-only is likewise competitive. The matched canonical and W-only results are close, and both remain contractive. This observation is particularly useful for deciding which learned components merit a larger experiment: the large free skew tensor is not required to attain the measured accuracy on this task. It does not establish that the fixed physical tensor, as distinct from the shared linear rotation and damping, is indispensable.

# Discussion: separating dynamics from geometry

The exact energy relation is a property of the dynamical map. It follows from skew structure, positive damping and the Cayley solve and therefore applies to the PCA-Cayley control as well as the physical operators. This is a useful positive control: stable dynamics can be separated from the choice of representation, rather than attributed to a lattice label. In the canonical operator the same construction participates in a physical gauge law; the compiled connection determines which directions are made available to the modal dynamics. The observed action reductions measure geometric consistency across real state pairs, not a guarantee of superior signal reconstruction. PCA supplies a stringent benchmark for energy capture and wins that criterion.

The physical tensor provides a predetermined, nonzero skew interaction rather than a freely fitted cubic array. B0-only is a compact learned dynamical system whose small adjustable part is sufficient to approach the complete operator’s finite-depth accuracy. The OOD comparison suggests a promising economy of trainable flexibility. Because W-only and the fixed-tensor variant share an expressive skew linear rotation, the next decisive control is a pure rotation-plus-damping operator with no quadratic term at all. That control, and an intervention that turns the fixed tensor off in a trained checkpoint without retraining, would distinguish nonlinear contribution from a primarily linear dynamical fit.

Long-horizon energy control is meaningful independently of short-horizon error: an autonomous system can be well-conditioned under repeated application even if its prediction target is only observed at finite depth. Conversely, a finite-depth predictor may be excellent at the training objective and unstable in free iteration. Here the strongly constrained law provides a constructive solution to the former problem. Applications requiring faithful noncontractive trajectories will need extensions that distinguish physical dissipation from legitimate growth in the represented target states.

# Scope, falsification honesty, and future directions

The unit of evidence is the finite lattice and its projected modal realization. Neither the finite Weil Gram positivity test nor the observed nonlinear negative-control divergence proves a continuum Millennium problem. In A2, the scaled links violate the stated coercive lower bound while the measured Ritz value stays positive; self-adjointness persists by construction. In A3, the aligned and stronger randomized violations generate the specified failures, but one seeded 5% randomized case in the extended run does not reach the predeclared growth threshold. Energy-identity violation is not a theorem that every direction grows within a fixed horizon. The receipt retains the failed gate and the overall negative scientific-pass flag; no threshold or seed is changed to obtain a passing result.

The two GPU receipts concern a single frozen base model, a specified corpus and a single training realization per configuration. Short-horizon accuracy gates are not part of the ten main structural/rollout gates and the individual accuracy flags remain false. The model is not inserted into the full decoder to reproduce logits or perplexity; it evolves a learned modal trajectory derived from actual hidden states. Modal accuracy across different charts must be interpreted alongside captured ambient energy; the coordinates and RMS scales differ. The gauge test contrasts jointly transported physical frames with intentionally frozen Euclidean projections, not all possible equivariant Euclidean architectures. The PCA-Cayley model confirms that the discrete energy law is not unique to V43. Nor is the spectral-normalized MLP an exhaustive baseline of stable residual architectures: contractive whole-map, monotone or orthogonal-network controls remain relevant.

Future work should pre-register a distributional perturbation design, include the pure-linear and same-checkpoint nonlinear ablations, add an ambient reconstruction/teacher-forcing evaluation and quantify representation trade-offs under alternative bases. Multiple seeds, uncertainty estimates at the context-window level, independent frozen model families and wider modal ranks would test the portability of the results. The release contains the complete reported numbers so that these questions can be pursued without rewriting the historical claims.

# Reproducibility, open-source artifacts, and cryptographic ledger

The accompanying software (Yıldırım 2026) preserves the historical source archives and unchanged JSON receipts; a new small CPU build exercises the same finite construction without model data. `python build_universe_from_scratch.py --dim 256` creates a new state from the finite Weil formula, seeded connection fitting, full eigensystem, projected nonlinear tensor and Cayley test. For the full lattice use `--dim 8192 --device cuda` on suitable hardware. A fresh state is an independent numerical realization, not an assertion that floating-point eigensolvers regenerate the historical bytes across hardware. For strict byte-locked replay, supply the original full state with the specified size and hash. The original state and selected model checkpoints are not included in this archive; their recorded paths, sizes and digests identify the historical artifacts. The independent runner can regenerate fitted operators from the new state and the pinned external checkpoint and dataset. This release does not require access to the original Modal account.

`python verify_release.py` verifies the release manifest, four immutable source/fixture locks, unchanged historical archive manifests and the machine-generated manuscript values. The source includes the original local fixture, all historical validation receipts, the V1.2.2 and V1.3 experiment packages, and an independent replay wrapper. The newly generated CPU build receipt and rerun controls are clearly distinguished from the historical GPU receipts. The historical Modal launcher is preserved for provenance; the public local runner does not deploy paid services. The full-scale reconstruction and real-data rerun are supported by code but are not newly executed as part of the CPU-only release packaging.

The full model revisions, exact token hashes and model shard identities appear in `experiments/SOURCE_LOCKS.json`. Historical production checked cached blob identities and lengths, not a fresh complete byte rehash of all model shards. The sealed core and locked sources were fully rehashed. Cryptographic integrity records establish what bytes were packaged; they do not substitute for independent numerical replication. The publication tables are generated directly from the unchanged receipt fields, with explicit rounding and derived-ratio formulas. No local synthetic result is reported as a real-model result.

**Historical seal ledger**

- Sealed state: `b5c347e4f814077918f5c65467327fbd5e755c55b1adafc4a058474f5c692e65` (538379104 bytes).
- `universe_4d_pure_core.py`: `384b78ff3a1e8afbcf19f8fb0d0441db4203f078306ec56370f2da689f18623d`.
- `original/Natura_M2_Weil_45dps_Reconstruction.py`: `9519c3e8c9527653295e8dc0d1a6915d90285d38435f49fd973908896b8ce58c`.
- `step2_v31_audit.py`: `3404d165fd22c8f464ebb4cdd9a89436f33532fc585cd03b01e6f0871106da8b`.

The code is licensed under Apache-2.0 and the manuscript under CC BY 4.0. OLMoE and WikiText retain their respective external licenses. The repository destination is Invariant Computing Lab; archive DOI and repository citation will be attached once the public records exist.

# References

<div id="refs" class="references csl-bib-body hanging-indent" entry-spacing="0">

<div id="ref-eckart1936" class="csl-entry">

Eckart, Carl, and Gale Young. 1936. “The Approximation of One Matrix by Another of Lower Rank.” *Psychometrika* 1: 211–18. <https://doi.org/10.1007/BF02288367>.

</div>

<div id="ref-hairer2006" class="csl-entry">

Hairer, Ernst, Christian Lubich, and Gerhard Wanner. 2006. *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations*. 2nd ed. Springer. <https://doi.org/10.1007/3-540-30666-8>.

</div>

<div id="ref-loshchilov2019" class="csl-entry">

Loshchilov, Ilya, and Frank Hutter. 2019. “Decoupled Weight Decay Regularization.” *International Conference on Learning Representations*. <https://arxiv.org/abs/1711.05101>.

</div>

<div id="ref-merity2017" class="csl-entry">

Merity, Stephen, Caiming Xiong, James Bradbury, and Richard Socher. 2017. “Pointer Sentinel Mixture Models.” In *International Conference on Learning Representations*. <https://arxiv.org/abs/1609.07843>.

</div>

<div id="ref-miyato2018" class="csl-entry">

Miyato, Takeru, Toshiki Kataoka, Masanori Koyama, and Yuichi Yoshida. 2018. “Spectral Normalization for Generative Adversarial Networks.” In *International Conference on Learning Representations*. <https://arxiv.org/abs/1802.05957>.

</div>

<div id="ref-muennighoff2024" class="csl-entry">

Muennighoff, Niklas et al. 2024. “OLMoE: Open Mixture-of-Experts Language Models.” *arXiv Preprint arXiv:2409.02060*. <https://arxiv.org/abs/2409.02060>.

</div>

<div id="ref-schonemann1966" class="csl-entry">

Sch"onemann, Peter H. 1966. “A Generalized Solution of the Orthogonal Procrustes Problem.” *Psychometrika* 31: 1–10. <https://doi.org/10.1007/BF02289451>.

</div>

<div id="ref-yildirim2026source" class="csl-entry">

Yıldırım, Emirhan. 2026. “NI 4D Universe Sovereign: Source Code, Cryptographic Ledger and Experiment Receipts.”

</div>

</div>
