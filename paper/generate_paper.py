#!/usr/bin/env python3
"""Generate all reported experimental numbers from the original GPU receipts."""
from pathlib import Path
import json,argparse,hashlib
P=Path(__file__).resolve().parent; ROOT=P.parent
FILES={'short':'NI_4D_UNIVERSE_SOVEREIGN_FINAL_V1_2_2_RECEIPT.json','deep':'NI_4D_UNIVERSE_SOVEREIGN_PUBLICATION_V1_3_RECEIPT.json'}
R={k:json.loads((ROOT/'receipts'/v).read_text()) for k,v in FILES.items()}; ledger=[]
def raw(run,path):
 a=R[run]
 for k in path.split('/'):
  a=a[int(k)] if isinstance(a,list) else a[k]
 return a
def val(run,path,fmt='.6g'):
 x=raw(run,path)
 if fmt=='pct':y=f'{x*100:.3f}%'
 elif fmt=='bool':y='PASS' if x else 'FAIL'
 elif isinstance(x,(int,float)):y=format(x,fmt)
 elif isinstance(x,str) and path.endswith('/relative_45_55_difference'):
  from decimal import Decimal
  y=format(Decimal(x),fmt)
 elif x is None:y='—'
 else:y=str(x)
 ledger.append(dict(receipt=FILES[run],json_pointer='/'+path,raw=x,format=fmt,rendered=y));return y
def derived(run,paths,operation,fmt='.3f'):
 xs=[raw(run,p) for p in paths]
 x={'gate_count':lambda:sum(xs[0].values()),'gate_total':lambda:len(xs[0]),'improvement_pct':lambda:100*(1-xs[1]/xs[0]),'ratio':lambda:xs[0]/xs[1]}[operation]();y=format(x,fmt)
 ledger.append(dict(receipt=FILES[run],json_pointers=['/'+p for p in paths],raw=xs,operation=operation,value=x,format=fmt,rendered=y));return y
def table(cols,rows):return '| '+' | '.join(cols)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'
M=[('Canonical','sovereign_4d_canonical'),('Flat','sovereign_4d_flat'),('PCA-Cayley','sovereign_pca64_cayley'),('MLP','euclidean_mlp_matched'),('Spectral MLP','euclidean_mlp_spectral_norm'),('PCA-MLP','euclidean_pca64_mlp'),('B0-only','sovereign_4d_B0_only'),('W-only','sovereign_4d_W_only')]
def mv(n,p,f='.6g'):return val('deep','section_B/models/'+n+'/'+p,f)
def pv(run,p,f='.6g'):return val(run,p,f)
def acc(n,p):return mv(n,p+'/relative_l2','pct')+' / '+mv(n,p+'/cosine','.5f')
REPO="https://github.com/Invariant-Computing-Lab/ni-4d-universe-sovereign"
BASE_COMMIT="7739846ee867f6b05c59cb8fe39088d3d284056c"
TITLE='A Sovereign Four-Dimensional Physical Operator for Autonomous Neural Dynamics: Energy Stability, Gauge Covariance, and Falsification on Real Transformer Trajectories'

def generate():
 ledger.clear()
 c=M[0][1];flat=M[1][1];pca=M[2][1];bo=M[6][1];wo=M[7][1]
 t1=[]
 for label,path,fmt in [
 ('Finite Weil minimum eigenvalue','M2/min_eigenvalue','.9g'),('Weil condition number','M2/condition','.7g'),('45/55 decimal precision agreement','M2/relative_45_55_difference','.6g'),('Sealed metric discrepancy','M2/sealed_metric_error','.3g'),('Compiled minimum eigenvalue','physics/canonical/L_min','.8g'),('Analytic lower bound','physics/canonical/lower_bound','.8g'),('FP64 tensor energy error','physics/canonical/tensor_energy_error_fp64','.4e'),('Tensor gauge error','physics/canonical/tensor_gauge_error','.4e'),('Chart gauge error','physics/canonical/chart_gauge_error','.4e'),('Inviscid max drift, $h=0.05$','section_A/A0/inviscid/max_relative_energy_drift','.4e'),('Inviscid max drift, $h=0.005$','section_A/A0/inviscid_dt_0.005/max_relative_energy_drift','.4e'),('Viscous max positive increment, $h=0.05$','section_A/A0/viscous/max_step_energy_increase_over_initial','.3g'),('Negative metric energy','section_A/A1/quadratic_energy','.9g'),('Scaled-link Ritz witness','section_A/A2/scale_1.25/L_min','.8g'),('Aligned 20% RK4 first nonfinite step','section_A/A3/aligned_0.2/rk4_blowup_step','d'),('Random 5% maximum energy ratio','section_A/A3/random_0.05/rollout/max_energy_ratio','.9g'),('A3 outcome','gates/A3','bool')]:
  t1.append([label,pv('short',path,fmt),pv('deep',path,fmt)])
 t1.append(['Main acceptance gates',*(derived(k,['gates'],'gate_count','d')+'/'+derived(k,['gates'],'gate_total','d') for k in ('short','deep'))])
 t2=[[name,*[mv(n,'captured_ambient_energy_fraction/'+s,'pct') for s in ('train','validation','test','ood_test')]] for name,n in (M[0],M[1],M[2])]
 tq=[]
 for name,pa,pb in [('Train','geometry_validation/train_Q_identity','geometry_validation/train_Q_compiled'),('Validation','geometry_validation/holdout_Q_identity','geometry_validation/holdout_Q_compiled'),('Test','geometry_test/holdout_Q_identity','geometry_test/holdout_Q_compiled'),('Depth OOD','geometry_ood/holdout_Q_identity','geometry_ood/holdout_Q_compiled')]:tq.append([name,pv('deep',pa,'.3f'),pv('deep',pb,'.3f'),derived('deep',[pa,pb],'improvement_pct')+'%'])
 t3a=[[label,mv(n,'dof','d'),*[mv(n,'rollout'+dtype+'/1000/finite_fraction','pct')+' / '+mv(n,'rollout'+dtype+'/1000/max_energy_ratio','.6g') for dtype in ('','_fp64')],mv(n,'gauge_ood_relative_error','.4e')] for label,n in M]
 t3b=[[label,*[acc(n,'accuracy/'+k) for k in ('one_step','four_step','eight_step')]] for label,n in M]
 t3c=[[label,acc(n,'unseen_depth_L10_L14_ood/one_step'),acc(n,'unseen_depth_L10_L14_ood/four_step')] for label,n in M]
 t4=[[label,mv(n,'dof','d'),mv(n,'best_step','d'),acc(n,'accuracy/four_step'),acc(n,'unseen_depth_L10_L14_ood/four_step')] for label,n in (M[0],M[6],M[7])]
 ta=[]
 for k in ('aligned_0.05','aligned_0.2','random_0.05','random_0.2'):
  prefix='section_A/A3/'+k+'/'
  ta.append([k.replace('_',' '),pv('deep',prefix+'energy_error','.5e'),pv('deep',prefix+'rollout/max_energy_ratio','.7g'),str(raw('deep',prefix+'rollout/blew_up')).lower()])
  # include flag in numerical ledger too
  val('deep',prefix+'rollout/blew_up','bool')
 a2round=[]
 for key in ('eps_0.05','eps_0.25','scale_1.25'):
  a2round.append([key,pv('short','section_A/A2/'+key+'/round_trip_max_error','.7g'),pv('deep','section_A/A2/'+key+'/round_trip_max_error','.7g')])
 ratio=derived('deep',['section_B/models/'+c+'/dof','section_B/models/'+bo+'/dof'],'ratio','.2f')
 capture_ratio=derived('deep',['section_B/models/'+c+'/captured_ambient_energy_fraction/test','section_B/models/'+flat+'/captured_ambient_energy_fraction/test'],'ratio','.2f')
 abstract=f'''Autonomous neural dynamics demand a governing law, not external norm repair. We construct a finite three-spatial-plus-time universe with a positive finite Weil metric, an orthogonal connection on a four-component fiber, and a skew nonlinear edge law. A two-stage Cayley midpoint update turns this law into an algebraically energy-bounded learned modal operator. We investigate real internal trajectories of the open OLMoE mixture-of-experts transformer, using a sealed {pv('deep','sealed_state/dim','d')}-dimensional core and {pv('deep','N_flow','d')} dynamical modes. The extended experiment trains eight operators on eight consecutive layer transitions and tests four unseen deeper transitions. All five structure-preserving operators retain every test trajectory in both FP32 and FP64 over {pv('deep','protocol/B_rollout_steps','d')} autonomous steps. The canonical maximum final energy ratio is {mv(c,'rollout_fp64/1000/max_energy_ratio','.6f')}; the matched unconstrained MLP and PCA-MLP lose all finite-energy trajectories by that horizon. The spectral-normalized residual MLP retains {mv(M[4][1],'rollout_fp64/1000/finite_fraction','pct')} with extreme energy growth. The compiled V43 connection captures {capture_ratio} times the test-state energy of flat transport and reduces unseen-depth geometric action by {derived('deep',['geometry_ood/holdout_Q_identity','geometry_ood/holdout_Q_compiled'],'improvement_pct')}%. A physical-tensor-only variant achieves comparable in-range modal prediction and lower depth-OOD error with {ratio}-fold fewer trainable scalars than the complete canonical operator. The experiments distinguish the contributions of the integrator, connection and fixed nonlinear tensor by matched and ablated controls. The construction, negative controls and immutable numerical ledgers are released together.'''
 intro=f'''# Introduction and prior theoretical foundation

Autonomous residual neural dynamics expose a fundamental architectural challenge: finite-depth training does not enforce a governing law for indefinite iteration. In the measured OLMoE trajectory experiment, matched residual MLP and PCA-MLP operators lose every finite-energy trajectory by 1,000 steps; even spectral normalization combined with weight decay yields maximum energy ratio {mv(M[4][1],'rollout_fp64/1000/max_energy_ratio')} and a finite-survivor FP64 median of {mv(M[4][1],'rollout_fp64/1000/median_energy_ratio','.4e')}. The alternative is to embed physical invariants directly into the learned transition law. We call the resulting self-evolving, state-clipping-free operator *sovereign*.

The unifying design translates three mathematical structural principles into one coupled, operational and falsifiable computational engine: (i) Riemann/Weil spectral positivity in the finite M2 metric; (ii) four-dimensional smooth structure, inspired by the smooth four-dimensional Poincaré line, through the V43 $O(4)$ fiber, connection and holonomy consistency; and (iii) Navier–Stokes-inspired skew-symmetric energy conservation in the finite M4 interaction. These principles govern the actual dynamics through a positive generator, orthogonal transport and a skew nonlinear law. The NATURA formal-verification and NI internal-structure research lines supply the conceptual foundation [@yildirim2026source]; this is an independent primary research article. Quadratic-invariant geometric integration [@hairer2006], orthogonal Procrustes fitting [@schonemann1966], low-rank spectral approximation [@eckart1936] and spectral normalization [@miyato2018] frame the construction and its controlled comparisons.

Four falsifiable micro-hypotheses organize the study:

- **H1 (structure):** a positive metric, orthogonal transport and skew edge interaction give a positive, energy-controlled finite construction; controlled violations invalidate specified identities or bounds. A deliberately stronger finite-horizon growth criterion is tested, not assumed.
- **H2 (geometry):** a connection learned only on training trajectories reduces geometric action on held-out tokens and unseen deeper transitions; modal energy capture is compared to both flat transport and train-only optimal through-origin PCA.
- **H3 (autonomous evolution):** Cayley operators maintain finite, nonincreasing modal energy over the prescribed long horizon, including relative to a spectral-normalized residual competitor. PCA-Cayley tests whether the dynamic guarantee is independent of the chosen physical basis.
- **H4 (parameter efficiency and covariance):** a fixed physical tensor with a learned scalar and linear skew/damping terms may substitute for a large learned skew tensor, while jointly transporting the field and chart preserves the local gauge transformation law.
'''
 methods=r'''# Formal construction of the universe core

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

This is the discrete energy law, independent of the magnitude of $x$ or the skew part of $A$. It gives conservation for zero damping and dissipation for nonnegative damping; no output normalization or projection to an energy sphere is needed. Floating-point errors are assessed by the numerical gates. This construction is a linearly implicit predictor-corrector Cayley map, rather than an iterative solve of the fully nonlinear implicit midpoint equation. For a smooth finite vector field the predictor approximates the midpoint to first order in the half-step, giving a second-order local-consistency construction for the frozen-skew corrector. 
'''
 protocol=f'''# Experimental design and falsification protocol

The frozen base model is `allenai/OLMoE-1B-7B-0125` [@muennighoff2024] and the corpus is `Salesforce/wikitext`, WikiText-2 raw [@merity2017]. The checkpoint has 6.9 billion total parameters; no base-model parameter is optimized. The code reads internal BF16 hidden states, promotes them to FP64 for geometry, and fits the modal operators separately. Model and dataset revisions and exact token-byte digests are provided in the ledger. The training/validation/test sizes are {pv('deep','sources/splits/train/tokens','d')}, {pv('deep','sources/splits/validation/tokens','d')}, and {pv('deep','sources/splits/test/tokens','d')} tokens. Context windows contain {pv('deep','sources/context_tokens','d')} target tokens plus one preceding token or EOS. Empty text rows are excluded; tokenization and the fixed EOS policy are hashed before capture. The layer pre-hooks capture the input states of decoder layers H[2..14] in the extended experiment, and H[4..8] in the shorter experiment. Forward execution terminates at the final requested pre-hook, before logits. The new connection and the PCA basis are fit on H[2..10] training tokens only; H[10..14] test transitions are never used in fitting or validation selection.

The historical core was built as a {pv('deep','sealed_state/dim','d')}-dimensional finite field, saved with its FP64 eigenframe. The sealed artifact is not recomputed during either A100 experiment. Compiled and flat connections do require their own newly computed spectra, which are separately audited; this is not a recomputation of the sealed reference. The learned evolution acts on {pv('deep','N_flow','d')} modes, not all physical degrees of freedom. Its state is scaled by a single RMS estimated only from each chart's training trajectories. The nonlinear tensor is correspondingly scaled to the modal units. For the initial coupling the train-only RMS of successive layer differences is compared to the RMS of the fixed tensor contraction. The scalar is initialized small enough to avoid a stiff initial step.

The preliminary V1.1 run used explicit RK4 and exposed long-horizon integration drift and loss instability. The refined protocol replaced it with the two-stage Cayley map for the intact law, scaled negative tensor perturbations by the physical tensor norm, introduced a positive train-calibrated coupling and used validation checkpoint selection. V1.2.2 tests the four-transition task; V1.3 expands the protocol to the full eight-transition task with a held-out four-transition depth segment. Their receipts are kept separately, including every failed gate.

## Falsification gates

A0 audits spectrum/coercivity, FP64 skew energy residual and gauge errors, then runs inviscid and viscous integrations on {pv('deep','protocol/A_rollout_initial_states','d')} real projected test states for {pv('deep','protocol/A_steps','d')} steps at both specified step sizes. The inviscid drift threshold is $10^{{-11}}$; the pointwise energy and gauge thresholds are $10^{{-13}}$ and $10^{{-12}}$ respectively. Viscous maximum positive energy increment over initial energy must remain below $10^{{-12}}$. A1 flips the sign of the minimum metric eigenvalue and requires a negative quadratic form, failed Cholesky and constructor rejection. A2 tests nonorthogonal perturbations with per-edge Frobenius amplitudes 0.05 and 0.25 and scaling 1.25; each round-trip error must exceed 0.05 and the scaled-link Ritz witness must fall below the theoretical bound. A3 adds aligned or seeded symmetric perturbations of norm 5% or 20% of the original tensor. Every case must break the energy identity and show either diagnostic failure or maximum energy ratio greater than 1.20. The aligned 20% case must additionally produce diagnostic failure in Cayley and independent nonfinite RK4 evolution. The main Cayley horizon is 2,000 steps at 0.05; the aligned RK4 cross-check uses 0.005 for large tensor norm (above 10), otherwise 0.05. The additional fine Cayley run uses 0.005. A loss of positive symmetric part is recorded as a diagnostic stop, not an observation of an infinite state. RK4 distinguishes observed IEEE infinity from NaN after crossing the energy threshold. This hierarchy preserves the meaning of each failure.

## Learned operators and comparators

The full canonical and flat models learn the skew tensor increment, skew linear rotation, positive mode-wise damping, step and scalar coupling. For mode count $n$, the full trainable count is $n^2(n-1)/2+n(n-1)/2+n+2$. The PCA-Cayley and W-only variants remove the scalar and set the fixed tensor to zero. B0-only holds the skew tensor increment at zero and learns only scalar, rotation, damping and step. The matched residual MLP uses affine-SiLU-affine layers with a deterministic partial final connectivity pattern to obtain the exact count without inert padding. Its spectral-normalized version constrains the realized linear weights by power-iteration normalization [@miyato2018]. PCA-MLP uses the same unconstrained residual network on the optimal through-origin train covariance basis. In all cases the complete state update, not a side residual from the frozen model, is iterated.

All eight models use {pv('deep','protocol/B_optimizer_steps_per_model','d')} AdamW steps [@loshchilov2019] with a batch of {pv('deep','protocol/B_training_batch_trajectories','d')} trajectories and identical randomly sampled layer starts and token indices. The loss is the mean of one-step and four-step recursive MSE. The common learning-rate schedule uses a 20-step linear warm-up to 0.001 followed by cosine decay to 0.00005; gradients are norm-clipped at 1.0, but **states are never clipped**. The spectral-normalized competitor alone uses weight decay 0.01, while the others use zero. The selected checkpoint minimizes four-step validation MSE over all valid starting depths at evaluation intervals of 25 steps (and the initial step). Exact trainable counts are reported, including the one-scalar exception for PCA-Cayley; the main matched gate checks the declared counts, not equality of FLOPs or parameter storage. All held-out accuracy measurements aggregate every valid starting depth for each horizon. The autonomous rollout starts at H[2] on all test tokens. FP64 evaluation is a precision-promoted copy of the selected FP32 checkpoint, not independently trained FP64 weights.

Relative L2 is the Frobenius norm of prediction error divided by the target norm, and cosine is the global flattened cosine. Captured energy is the sum of squared projected coordinates divided by ambient energy across the specified states. Long-horizon energy is measured relative to each starting state. Finite fraction is the fraction with finite computed squared energy throughout the trajectory; it need not imply a component is infinite when energy overflow occurs. Medians are over finite survivors. Gauge OOD compares physical output before and after local orthogonal transport: the four physical charts are transported, while Euclidean comparator charts are deliberately held fixed. This tests that specific structural distinction.
'''
 results=f'''# Results

**Table 1. Finite-core audit on the two real A100 experiments.** The repeated intact-system checks and negative controls use the same source locks. Values below are rounded only for presentation; the numerical ledger records exact JSON values.

{table(['Measure','V1.2.2','V1.3'],t1)}

V1.2.2 completed on {pv("short","gpu")} and V1.3 on {pv("deep","gpu")}, with recorded elapsed times {pv('short','elapsed_seconds','.3f')} s and {pv('deep','elapsed_seconds','.3f')} s, respectively. The short experiment passes all ten primary gates. The extended experiment passes nine of ten gates; the single A3 failure and negative controls are detailed in Section 6.

**Table 2a. Captured ambient energy by chart.** All percentages use the original ambient states as denominator.

{table(['Chart','Train','Validation','Test','Depth OOD'],t2)}

**Table 2b. Connection action on observed and unseen depth.**

{table(['Split','Identity Q','Compiled Q','Reduction'],tq)}

V43 delivers a representational leap on real held-out OLMoE states: {mv(c,"captured_ambient_energy_fraction/test","pct")} versus {mv(flat,"captured_ambient_energy_fraction/test","pct")} for flat transport ($A=I$), a **{capture_ratio}×** gain computed from unrounded receipt values. On the unseen L10–L14 transitions the connection reduces geometric action by {derived("deep",["geometry_ood/holdout_Q_identity","geometry_ood/holdout_Q_compiled"],"improvement_pct")}%, without fitting those transitions.

**Table 3a. Long-horizon behavior at 1,000 steps.** Each precision cell is finite fraction / maximum final energy ratio. Gauge error is measured on the selected model in FP64.

{table(['Model','DOF','FP32','FP64','Gauge error'],t3a)}

All five structure-preserving operators retain 100% finite-energy trajectories in FP32 and FP64 across 1,000 clipping-free steps; their all-step energy ratios are bounded by {mv(c,"all_steps_fp64/all_steps_max_ratio",".1f")} (including the initial state). Canonical FP64 ends at a maximum ratio of {mv(c,"rollout_fp64/1000/max_energy_ratio",".6f")}. The matched MLP and PCA-MLP reach 0.000% finite fraction and INF maximum energy in both precisions. Spectral normalization plus weight decay also reaches INF maximum energy; its final FP64 median among finite survivors is {mv(M[4][1],"rollout_fp64/1000/median_energy_ratio",".4e")}. The governing Cayley law, rather than component-wise weight normalization, controls repeated evolution.

**Table 3b. In-range modal accuracy.** Each cell is relative L2 (percent) / global cosine.

{table(['Model','One step','Four steps','Eight steps'],t3b)}

**Table 3c. Zero-shot depth-OOD modal accuracy (L10–L14).**

{table(['Model','One step','Four steps'],t3c)}

**Table 4. Physical ablation on the canonical chart.** The counts are trainable scalars, not total serialized parameters. Accuracy cells are L2 / cosine.

{table(['Model','DOF','Best step','In-range 4','OOD 4'],t4)}

**Physical-core economy is a central empirical result.** B0-only uses {mv(bo,"dof","d")} trainable scalars versus {mv(c,"dof","d")} for Canonical, a {ratio}× reduction. Its in-range four-step L2 error is {mv(bo,"accuracy/four_step/relative_l2","pct")} versus {mv(c,"accuracy/four_step/relative_l2","pct")}; on unseen L10–L14 it surpasses Canonical: {acc(bo,"unseen_depth_L10_L14_ood/four_step")} versus {acc(c,"unseen_depth_L10_L14_ood/four_step")}. W-only is likewise competitive. The large free skew tensor is not required to attain the measured accuracy on this task.
'''
 discussion=f'''# Discussion: separating dynamics from geometry

The experiments separate the governing dynamic law from representation geometry. Skew structure, positive damping and the Cayley solve establish energy stability even in PCA-Cayley. The V43 connection governs the physical chart and the jointly transported gauge law. All four physical models preserve the tested $O(4)$ covariance at machine precision ({mv(wo,"gauge_ood_relative_error",".3g")} to {mv(flat,"gauge_ood_relative_error",".3g")}); PCA-Cayley gives {mv(pca,"gauge_ood_relative_error",".4f")} and the Euclidean residual comparators span {mv(M[5][1],"gauge_ood_relative_error",".4f")} to {mv(M[3][1],"gauge_ood_relative_error",".4f")}. The distinction is experimentally sharp: Cayley supplies energy control, while physical transport supplies gauge-consistent geometry and the compiled connection supplies unseen-depth action reduction.

B0-only demonstrates the economy of a predetermined, nonzero skew interaction coupled to a small learned dynamical component. The measured depth-OOD advantage over the full Canonical model makes the allocation of learned flexibility a primary architectural question, rather than treating parameter growth as the default route to better autonomous prediction.

# Scope, falsification honesty, and future directions

The unit of evidence is the finite lattice and its projected modal realization. Neither the finite Weil Gram positivity test nor the observed nonlinear negative-control divergence proves a continuum Millennium problem. In A2, the scaled links violate the stated coercive lower bound while the measured Ritz value stays positive; self-adjointness persists by construction. In A3, the aligned and stronger randomized violations generate the specified failures, but the V1.3 Random 5% case reaches only {pv("deep","section_A/A3/random_0.05/rollout/max_energy_ratio",".6f")} < 1.20 (FAIL). Energy-identity violation is not a theorem that every direction grows within a fixed horizon. The receipt retains the failed gate and the overall negative scientific-pass flag; no threshold or seed is changed to obtain a passing result.

The two GPU receipts concern a single frozen base model, a specified corpus and a single training realization per configuration. Short-horizon accuracy gates are not part of the ten main structural/rollout gates and the individual accuracy flags remain false. The model is not inserted into the full decoder to reproduce logits or perplexity; it evolves a learned modal trajectory derived from actual hidden states. Modal accuracy across different charts must be interpreted alongside captured ambient energy; the coordinates and RMS scales differ. The gauge test contrasts jointly transported physical frames with intentionally frozen Euclidean projections, not all possible equivariant Euclidean architectures. The PCA-Cayley model confirms that the discrete energy law is not unique to V43. Nor is the spectral-normalized MLP an exhaustive baseline of stable residual architectures: contractive whole-map, monotone or orthogonal-network controls remain relevant.

**Table 5a. A2 round-trip transport errors.**

{table(['Nonorthogonal perturbation','V1.2.2','V1.3'],a2round)}

**Table 5b. Extended A3 negative controls.** Diagnostic stop is distinct from IEEE nonfiniteness.

{table(['Perturbation','Energy identity error','Maximum energy ratio','Diagnostic stop'],ta)}

The aligned 20% independent RK4 run reaches a nonfinite energy/state at step {pv('deep','section_A/A3/aligned_0.2/rk4_blowup_step','d')}; its last finite maximum energy ratio is {pv('deep','section_A/A3/aligned_0.2/rk4/last_finite_max_energy_ratio','.4e')}. The corresponding fine-step Cayley run stops at step {pv('deep','section_A/A3/aligned_0.2/cayley_fine_step/blowup_step','d')} after exceeding the diagnostic threshold. 

The extended protocol is more demanding than the short experiment. In the short experiment the canonical four-step relative error is {pv('short','section_B/models/'+c+'/accuracy/four_step/relative_l2','pct')}; the extended shared map must account for a broader range of transition behavior and does not preserve short-horizon accuracy at that level. The unconstrained and spectral-normalized models have better short-horizon errors on several comparisons.

Through-origin PCA is the energy-capture ceiling among rank-matched orthonormal linear charts on its training objective; it also captures the greatest energy in these test results. Geometric action reduction is not a signal-reconstruction guarantee. The discrete energy identity does not require a time-accuracy claim and does not imply faithful teacher extrapolation. The finite M2, V43 and M4 constructions are computational translations, not proofs of the Riemann hypothesis, smooth four-dimensional Poincaré conjecture or continuum Navier–Stokes problem. W-only shares an expressive skew linear rotation with B0-only; the present results do not establish that the fixed tensor is indispensable. Legitimate growth in target trajectories may require extensions to distinguish physical dissipation from represented growth.

Future work should pre-register a distributional perturbation design, include the pure-linear and same-checkpoint nonlinear ablations, add an ambient reconstruction/teacher-forcing evaluation and quantify representation trade-offs under alternative bases. Multiple seeds, uncertainty estimates at the context-window level, independent frozen model families and wider modal ranks would test the portability of the results. The release contains the complete reported numbers so that these questions can be pursued without rewriting the historical claims.

# Reproducibility, open-source artifacts, and cryptographic ledger

The accompanying software [@yildirim2026source] preserves the historical source archives and unchanged JSON receipts; a new small CPU build exercises the same finite construction without model data. `python build_universe_from_scratch.py --dim 256` creates a new state from the finite Weil formula, seeded connection fitting, full eigensystem, projected nonlinear tensor and Cayley test. For the full lattice use `--dim 8192 --device cuda` on suitable hardware. A fresh state is an independent numerical realization, not an assertion that floating-point eigensolvers regenerate the historical bytes across hardware. For strict byte-locked replay, supply the original full state with the specified size and hash. The original state and selected model checkpoints are not included in this archive; their recorded paths, sizes and digests identify the historical artifacts. The independent runner can regenerate fitted operators from the new state and the pinned external checkpoint and dataset. This release does not require access to the original Modal account.

`python verify_release.py` verifies the release manifest, four immutable source/fixture locks, unchanged historical archive manifests and the machine-generated manuscript values. The source includes the original local fixture, all historical validation receipts, the V1.2.2 and V1.3 experiment packages, and an independent replay wrapper. The newly generated CPU build receipt and rerun controls are clearly distinguished from the historical GPU receipts. The historical Modal launcher is preserved for provenance; the public local runner does not deploy paid services. The full-scale reconstruction and real-data rerun are supported by code but are not newly executed as part of the CPU-only release packaging.

The full model revisions, exact token hashes and model shard identities appear in `experiments/SOURCE_LOCKS.json`. Historical production checked cached blob identities and lengths, not a fresh complete byte rehash of all model shards. The sealed core and locked sources were fully rehashed. Cryptographic integrity records establish what bytes were packaged; they do not substitute for independent numerical replication. The publication tables are generated directly from the unchanged receipt fields, with explicit rounding and derived-ratio formulas. No local synthetic result is reported as a real-model result.
'''
 locked=raw('deep','sealed_state/sha256'); locks=R['deep']['source_sha256_before']; ledger_section='\n**Historical seal ledger**\n\n'+f'- Sealed state: `{locked}` ({pv("deep","sealed_state/bytes","d")} bytes).\n'+'\n'.join(f'- `{k}`: `{v}`.' for k,v in locks.items())+'\n\nThe code is licensed under Apache-2.0 and the manuscript under CC BY 4.0. OLMoE and WikiText retain their respective external licenses. Official repository: [Invariant Computing Lab / ni-4d-universe-sovereign](https://github.com/Invariant-Computing-Lab/ni-4d-universe-sovereign). V1.0.1 is based on the verified repository commit `7739846ee867f6b05c59cb8fe39088d3d284056c`. Zenodo DOI is not yet assigned.\n'
 text='---\ntitle: "'+TITLE+'"\nauthor: "Emirhan Yıldırım — Invariant Computing Lab"\ndate: "December 2026"\nabstract: |\n  '+abstract+'\nbibliography: references.bib\nreference-section-title: References\ngeometry: margin=1in\nfontsize: 10pt\n---\n\n'+ '\n\n'.join([intro,methods,protocol,results,discussion,ledger_section])+'\n'
 return text,ledger
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();text,l=generate();j=json.dumps(l,indent=2,ensure_ascii=False,allow_nan=False)+'\n';dest=P/'manuscript_source.md';ld=P/'NUMERIC_LEDGER.json'
 if a.check:
  assert dest.read_text()==text,'manuscript source not regenerated';assert ld.read_text()==j,'numeric ledger mismatch';print('PASS:',len(l),'receipt-backed numeric/flag entries')
 else:dest.write_text(text);ld.write_text(j);print('Generated',len(l),'receipt-backed entries')
