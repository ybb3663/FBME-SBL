# FBME-SBL

Fourier-structured sparse Bayesian learning (SBL) in PyTorch, including the locked ICASSP 2027 configurations (`FBME-Fast` and `FBME-Stable`), post-submission single-CUDA-Graph extensions (`FBME-Fast+` and `FBME-Stable+`), benchmark summary CSV files (`tables/`), and independent implementations of reference SBL solvers. Full ICASSP 2027 rebuttal responses and per-condition tables are provided in [REBUTTAL_RESULTS.md](REBUTTAL_RESULTS.md).

## Method comparison under shared inputs

In our benchmarks, every solver receives the same complex partial-Fourier observation tensor `y = F_Omega(x) + n` (`complex64`, matched seeds and amplitude scaling). All methods estimate noise power blindly from `y`, except `CoFEM` and `GGAMP-SBL`, whose published updates take the true noise variance `sigma^2 = E[|n|^2]` from the caller. Under these shared inputs, FBME-SBL differs from prior accelerated SBL methods in three respects.

First, partial-Fourier columns have strong Dirichlet sidelobe coherence, so scalar-variance message passing (`UAMP-SBL`, `GGAMP-SBL`, and `Triton UAMP+`) leaves coupled scatterers unresolved. After a short fixed-step Triton unitary approximate message passing (UAMP) pass screens an active support `S` of size `K`, FBME forms the exact `K x K` posterior covariance `Sigma_S = (Gamma_S^-1 + sigma^-2 A_S^H A_S)^-1` by batched Cholesky factorization. At `64^2` and 10 dB signal-to-noise ratio (SNR), this reduces normalized mean-square error (NMSE) from 0.0165 (`UAMP-SBL`) to 3.149e-03 (`FBME-Stable`), and in per-bin 1-D blind estimation from 0.063275 to 0.002120 (`FBME-Stable+_1D`).

Second, full-grid expectation-maximization (EM) methods (`Dense SBL` and `Textbook EM`) fit measurement noise into 400-460 nuisance grid atoms (`beta / sigma^2 ~ 1e-5`, NMSE 0.098-0.106 at `64^2`, 10 dB) and exceed 10 GB of graphics processing unit (GPU) memory at `256^2-512^2`. FBME instead updates `sigma^2` on the zero-tail `K`-atom model (`beta / sigma^2 = 0.991`) in `O(K^3)` work and swaps missed atoms using exact covariance-adjusted Type-II log-evidence changes. Support exchange raises true-target recall from 58-72% after screening to at least 99.7% at `256^2-512^2`, while keeping latency 55-1375x below `CoFEM`, `GGAMP-SBL`, and `Dense SBL`.

Third, FBME replaces host-synchronized convergence checks with fixed budgets and device-resident `torch.where` Type-II evidence gates. In identical eager PyTorch execution, `FBME-Stable` runs 1.5-2.3x faster than `UAMP-SBL` with lower NMSE ([Table 1BFD1-1](REBUTTAL_RESULTS.md#1bfd-1-and-bf46-3)). Because control flow is static, the entire solver captures into one CUDA Graph, yielding an additional 11-25x execution speedup and 0.50-2.87 ms total GPU P50 latency.

## Summary of benchmark results

The locked submission wrappers in `torch_sbl_fastest_stable` and the baseline implementations in `literature_reproduction` are unchanged from the initial release. Experimental scope definitions and condition-level tables are in [REBUTTAL_RESULTS.md](REBUTTAL_RESULTS.md) and `tables/*.csv`.

### Two-dimensional ground-truth reconstruction

We evaluated image reconstruction error `NMSE = ||x_hat - x||_2^2 / ||x||_2^2` over 50 test seeds (1000..1049) per setting on two benchmarks: (1) synthetic 2-D grids from `32^2` to `512^2` (sparse, S/M=0.032%-8.20%, S/N=0.008%-2.05%; 15 settings, 21 targets, M/N=25.0%, 5-20 dB), with the `16^2` grid (non-sparse, S/M=32.8%, S/N=8.20%; M=64, S=21) reported separately in [Table 1BFD4-1](REBUTTAL_RESULTS.md#1bfd-4) as a beyond-phase-transition control; and (2) 2-D inverse synthetic aperture radar (ISAR) point-scatterer target models (sparse, S/M=0.27%-4.30%, S/N=0.067%-1.07%; `Ship`, `Fighter`, and `B727` with 11-46 scatterers across `64^2` and `128^2`, 5-20 dB, 18 settings, [Table BF465-2](REBUTTAL_RESULTS.md#bf46-5)).

| Solver | Noise input | 32^2-512^2 NMSE (15-cond GMean) | 32^2-512^2 wins | 32^2-512^2 P50 (ms) | 2-D ISAR NMSE (18-cond GMean) | 2-D ISAR wins (completed) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| FBME-Stable (frozen ICASSP) | Blind | 7.964e-04 | 15/15 | 1.22-2.55 | 7.974e-03 | 15/18 (12/12 Ship/Fighter) |
| FBME-Fast (frozen ICASSP) | Blind | 2.121e-02 | - | 0.81-1.46 | 4.720e-02 | - |
| FBME-Stable+_2D (post-submission) | Blind | 3.645e-04 | 15/15 | 2.30-4.18 | 2.180e-03 | 16/18 (12/12 Ship/Fighter) |
| FBME-Fast+_2D (post-submission) | Blind | 8.166e-04 | - | 0.71-1.38 | 3.342e-02 | - |
| UAMP-SBL (Luo et al. 2021) | Blind | 1.378e-02 | 0/15 | 46.22-66.07 | 3.201e-02 | 0/18 |
| CoFEM (Lin et al. 2022) | Oracle sigma^2 | 4.801e-02 (14/15 fin.) | 0/15 | 154.54-1045.11 | 2.422e-02 (15/18 full 50/50) | 1/18 |
| Dense SBL (MacKay EM) | Blind | 6.409e-02 (9/15, OOM >=256^2) | 0/15 | 76.88-1894.74 | 5.949e-02 | 2/18 (B727, 20 dB) |
| Triton UAMP+ (30-step eng.) | Blind | 12.81 (diverges 512^2) | 0/15 | 35.26-43.74 | 8.682e-02 | 0/18 |
| GGAMP-SBL (Al-Shoukairi 2018) | Oracle sigma^2 | 4.732e-01 | 0/15 | 495.29-561.61 | 3.913e-01 | 0/18 |
| 2D-AFCIFSBL (Wang et al. 2024) | Blind | 8.693e-01 | 0/15 | 6.73-10.76 | 7.765e-01 | 0/18 |

Across both 2-D ground-truth benchmarks, `FBME-Stable` and `FBME-Stable+_2D` achieve the lowest geometric-mean NMSE while running one to three orders of magnitude faster than iterative SBL baselines.

### Measured stationary Boeing-727 ISAR (SBRA504)

We tested stationary motion-compensated Boeing-727 `SBRA504` data across 24 settings (0-20 dB, 5 noise seeds 2027..2031) under two protocols: 2-D stepped-frequency by slow-time phase history `RawData` (sparse, top-K energy E_topK=89.2%-91.1%, K/M=2.34%-12.5%, K/N=0.59%-3.12%; 12 settings) and the main-paper Fig. 2 cross-range protocol across `B = 128` range bins (sparse, E_top64=75.7%, 71.1% empty bins; 12 settings). Because measured aircraft echoes have no ground-truth reflectivity `x`, we report standard ISAR focusing metrics, namely image entropy `H` (lower is sharper) and image contrast `C` (higher indicates stronger scatterer separation), together with adjacent-aperture extrapolation error `E_ext = ||F_Omega_adj(x_hat) - Y_clean,Omega_adj||_2^2 / ||Y_clean,Omega_adj||_2^2` on the unobserved 1.5x frequency/pulse ring (`Range-Doppler` = 1.0000). Aspect- and frequency-dependent aircraft scattering, continuous off-grid offsets, diffuse airframe returns, and 0-20 dB noise produce a physical lower bound near 0.27-0.54 on `E_ext` across all tested estimators; pairing `H` with `E_ext` verifies that sharp focusing comes from phase-coherent scatterers ([REBUTTAL_RESULTS.md#bf46-5](REBUTTAL_RESULTS.md#bf46-5)).

| Method | 2-D RawData H (mean) | 2-D RawData C (mean) | 2-D RawData E_ext (GMean) | 2-D RawData P50 (ms) | Fig. 2 10-20 dB wins | Fig. 2 H (mean) | Fig. 2 E_ext (GMean) | Fig. 2 Batch-128 P50 (ms) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| FBME-Fast (frozen) | 3.514 | 22.52 | 0.5376 | 0.94-1.64 | - | 5.202 | 0.4466 | 0.79-0.84 |
| FBME-Stable (frozen) | 3.517 | 24.29 | 0.6143 | 1.54-2.87 | 6/6 | 5.221 | 0.4453 | 1.39-1.44* |
| CoFEM (oracle sigma^2) | 3.957 | 24.11 | 0.5413 | 641.61-2644.21 | 0/6 (leads 0-5 dB) | 4.890 | 0.4185 | 1348.70-2191.95 |
| Triton UAMP+ | 4.600 | 16.83 | 0.6277 | 43.97-46.30 | 0/6 | 5.524 | 0.4959 | 43.87-50.72 |
| UAMP-SBL | 4.276 | 27.84 | 0.7288 | 58.30-59.31 | 0/6 | 4.763 | 0.5409 | 84.40-93.64 |
| Dense SBL (MacKay) | 4.302 | 20.14 | 0.8051 | 94.08-12886.48 | 0/6 | 5.503 | 0.7014 | 156.87-193.29 |
| GGAMP-SBL (oracle sigma^2) | 6.315 | 8.05 | 0.9861 | 469.05-574.67 | 0/6 | 6.207 | 0.6338 | 548.70-562.26 |
| 2D-AFCIFSBL | 6.418 | 7.61 | 1.0000 | 7.10-9.79 | 0/6 | 7.133 | 1.0000 | 6.17-10.04 |
| Range-Doppler (IFFT) | 6.350 | 7.80 | 1.0000 | 0.01-0.03 | 0/6 | 7.133 | 1.0000 | 0.01-0.06 |

On 2-D phase-history reconstructions, `FBME-Fast` and `FBME-Stable` give the lowest image entropy (3.514 and 3.517) and `FBME-Fast` gives the lowest extrapolation error (0.5376) in 0.94-2.87 ms; on the Fig. 2 cross-range benchmark, `FBME-Stable` leads all seven baselines across all six 10-20 dB settings, whereas oracle-noise `CoFEM` leads at 0-5 dB.

*In this pure-PyTorch release (`torch.linalg.cholesky_ex`), Batch-128 P50 latency is 0.79-0.84 ms for `FBME-Fast` and 1.39-1.44 ms for `FBME-Stable`; the 0.50-0.58 ms figure in `BF46-5` was timed with the fused shared-memory active-set Cholesky kernel on the identical `FBME-Stable` updates (`E_ext` = 0.4453, `H` = 5.221).

### Batched one-dimensional range-Doppler regimes (FBME-SBL+)

In 1-D slow-time Doppler imaging across `B = 128` range bins (`P` in {32, 64, 128} of 256 pulses, 0-20 dB), 1-D ground-truth scenes (sparse, S/M=0.067%-0.71%, S/N=0.034%-0.089%, 93.0%-94.5% empty bins; `Ship` and `Fighter`, 24 conditions) and measured Fig. 2 `SBRA504` scenes (sparse, E_top64=75.7%, 71.1% empty bins) contain mostly noise-only range bins alongside sparse target bins. To separate core SBL inference from cross-bin noise pooling, `tables/controlled_1d_noise_regimes.csv` compares both matched blind-noise regimes alongside oracle-noise baselines ([Table PLUS-2](REBUTTAL_RESULTS.md#post-submission-extensions-fbme-sbl)).

In Regime I (`batch_shared_noise=False`), every method estimates noise independently per range bin, and `FBME-Stable+_1D` reaches 0.002120 True-NMSE (29.8x below `UAMP-SBL` at 0.063275 and 56.6x below `Dense SBL` at 0.119974) in 2.35-2.38 ms. In Regime II, `UAMP-SBL` (Luo et al. 2021 Eq. 56 shared `beta`), `Dense SBL` (joint Type-II maximum likelihood [ML] shared `sigma^2`), and `Triton UAMP+` (shared EM `sigma^2`) are given the same frame-shared thermal-noise model as `FBME-SBL+`. Frame-wide noise sharing leaves `UAMP-SBL` at 0.063133 (`E_ext` = 0.5424 on `SBRA504`) and `Dense SBL` at 0.120335 (`E_ext` = 0.6972), whereas `FBME-Stable+_1D` (`batch_shared_noise=True`) reaches 0.005647 True-NMSE and 0.3967 `E_ext` on `SBRA504` (vs. 0.4185 for oracle-noise `CoFEM`, at 539-891x lower latency).

| Noise regime | Method | 1-D GT True-NMSE (24-cond GMean) | 1-D GT empty-bin energy (median) | Fig. 2 SBRA504 H (mean) | Fig. 2 SBRA504 E_ext (GMean) | Batch-128 P50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Regime I: per-bin blind | FBME-Stable+_1D (batch_shared_noise=False) | 0.002120 | 0.000000 | 3.690 | 0.4520 | 2.35-2.38 |
| Regime I: per-bin blind | FBME-Fast+_1D (batch_shared_noise=False) | 0.006154 | 0.000000 | 3.586 | 0.4709 | 0.96-1.04 |
| Regime I: per-bin blind | UAMP-SBL (indep., Luo 2021 Alg. 2) | 0.063275 | 0.034562 | 4.763 | 0.5409 | 84.40-93.64 |
| Regime I: per-bin blind | Dense SBL (indep., MacKay) | 0.119974 | 0.161710 | 5.503 | 0.7014 | 156.87-193.29 |
| Regime II: frame-shared blind | FBME-Stable+_1D (batch_shared_noise=True) | 0.005647 | 0.000000 | 3.953 | 0.3967 | 2.46-2.50 |
| Regime II: frame-shared blind | FBME-Fast+_1D (batch_shared_noise=True) | 0.014486 | 0.000000 | 3.697 | 0.4292 | 1.09-1.16 |
| Regime II: frame-shared blind | UAMP-SBL (shared, Luo 2021 Eq. 56) | 0.063133 | 0.039189 | 4.766 | 0.5424 | 53.04-55.26 |
| Regime II: frame-shared blind | Dense SBL (shared Type-II ML) | 0.120335 | 0.147042 | 5.514 | 0.6972 | 99.24-138.32 |
| Regime III: frame-shared oracle | CoFEM (batched, true sigma^2) | 0.065006 | 0.026332 | 4.890 | 0.4185 | 1348.70-2191.95 |

Under both per-bin and frame-shared blind noise estimation, `FBME-Stable+_1D` lowers 1-D ground-truth NMSE by more than an order of magnitude relative to `UAMP-SBL` and `Dense SBL` at 2.35-2.50 ms per 128-bin frame.

```python
import torch
from torch_sbl import make_fbme_fast_plus_sbl_plan, make_fbme_plus_sbl_plan

# Post-submission FBME-SBL+ single-CUDA-Graph plans (2-D and 1-D)
data_2d = torch.randn((32, 32), device="cuda", dtype=torch.complex64)
fast_plus_2d = make_fbme_fast_plus_sbl_plan(data_2d, (64, 64), polish_size=32)
stable_plus_2d = make_fbme_plus_sbl_plan(data_2d, (64, 64), polish_size=32)
x_fast_plus = fast_plus_2d.replay(data_2d, synchronize=True).x.clone()
x_stable_plus = stable_plus_2d.replay(data_2d, synchronize=True).x.clone()

# Batched 1-D across B=128 range bins (pass {"batch_shared_noise": False} for Regime I)
data_1d = torch.randn((128, 64), device="cuda", dtype=torch.complex64)
stable_plus_1d = make_fbme_plus_sbl_plan(data_1d, (256,), polish_size=16)
x_1d = stable_plus_1d.replay(data_1d, synchronize=True).x.clone()
```

## ICASSP 2027 rebuttal index

| Review item | Summary of supplementary experiments (frozen submission solver unless noted) | Tables | CSV files |
| --- | --- | --- | --- |
| BE38 | Notation summary (`Omega, S, C, Sigma, TopK`); MacKay `Dense SBL` (1500 steps: 0.106) and `Textbook EM` (1000 steps: 0.099) overfit noise (`beta/sigma^2 ~ 1e-5`, 400-460 atoms), whereas `FBME-Stable` keeps `beta/sigma^2 = 0.991` and NMSE within 1.1-1.6x of the true-support least-squares (LS) oracle (10-20 dB) | [BE38](REBUTTAL_RESULTS.md#be38) | `tables/dense_and_textbook_em.csv` |
| 1BFD-1 / BF46-3 | In identical eager PyTorch, `FBME-Stable` is 1.5-2.3x faster and more accurate than `UAMP-SBL`; Triton fusion and single-graph capture contribute 11-25x of the 19-67x total speedup; graph-captured `Triton UAMP+` (1.0 ms) gives 13.3x higher NMSE at `64^2` and diverges at `512^2` | [1BFD-1 / BF46-3](REBUTTAL_RESULTS.md#1bfd-1-and-bf46-3) | `tables/eager_vs_graph.csv` |
| 1BFD-2 / BF46-1 | Capacity guideline `K ~ 1.5x` expected targets; `FBME-Stable` leads across 10-48 targets (5-20 dB) and M/N = 0.14-0.56; support exchange raises `256^2-512^2` screening recall from 58-72% to >=99.7% | [1BFD-2 / BF46-1](REBUTTAL_RESULTS.md#1bfd-2-and-bf46-1) | `tables/target_count_and_K.csv`, `tables/measurement_ratio.csv` |
| 1BFD-3 | Equal-`T_e` exchange ablation (`T_e = 3`: 4.5e-3 -> 3.1e-3 at 10 dB, 4.7e-4 -> 2.2e-4 at 20 dB), gate acceptance (100% at `T_e = 3`, 10% at `T_e = 6`), and Eq. (15) residuals (`R_beta = 6.7e-3`, detected-atom `R_gamma = 3.2e-3`) | [1BFD-3](REBUTTAL_RESULTS.md#1bfd-3) | `tables/exchange_ablation.csv` |
| 1BFD-4 | `16^2-512^2` grid (5/10/20 dB): `FBME-Stable` (1.2-2.6 ms) is 55-1375x faster than `CoFEM/GGAMP/Dense SBL`, 19-45x faster than `UAMP-SBL`, and 4-7x faster than `AFCIFSBL`, winning all 15/15 `32^2-512^2` settings (sparse, S/M=0.032%-8.20%, S/N=0.008%-2.05%, GMean NMSE >=9x lower) while `16^2` (non-sparse, S/M=32.8%, S/N=8.20%) exceeds sparsity | [1BFD-4](REBUTTAL_RESULTS.md#1bfd-4) | `tables/main_grid_16_512.csv` |
| BF46-2 | Iteration-budget sweeps (10-1500 steps): no baseline reaches <1.6e-2 NMSE at any tested budget (best: `CoFEM` 0.0162 at 507 ms), while `FBME-Stable` reaches 2.8-3.7e-3 in 1.1-2.1 ms | [BF46-2](REBUTTAL_RESULTS.md#bf46-2) | `tables/budget_sweeps.csv` |
| BF46-4 | Single-parameter sensitivity across `L` (0-24), `damping` (0.02-0.2), `T_u` scale `c` (0.4-3.2), `nu` (0.1-2), and float32 gate margin (0-256 changes NMSE <1%); `T_e = 3` lowers `R_beta` by 19-27x vs. `T_e = 2` | [BF46-4](REBUTTAL_RESULTS.md#bf46-4) | `tables/parameter_sensitivity.csv`, `tables/gate_margin.csv` |
| BF46-5 | Measured Boeing-727 `SBRA504` (24 settings vs. all 7 baselines: lowest 2-D entropy 3.51/3.52, `FBME-Fast` lowest 2-D `E_ext` 0.538 at 417-1613x over `CoFEM`, `FBME-Stable` 6/6 wins at 10-20 dB Fig. 2) and 2-D ISAR targets (`Ship/Fighter/B727`, 15/18 wins) | [BF46-5](REBUTTAL_RESULTS.md#bf46-5) | `tables/measured_2d_sbra504_rawdata.csv`, `tables/measured_fig2_sbra504_all_baselines.csv`, `tables/isar_ground_truth_all3_targets.csv` |
| FBME-SBL+ | Post-submission single-graph 2-D and 1-D extensions (`Fast+` and `Stable+`), including matched Regime I / II / III 1-D noise comparisons | [FBME-SBL+](REBUTTAL_RESULTS.md#post-submission-extensions-fbme-sbl) | `tables/fbme_plus_2d_clean_main_grid.csv`, `tables/controlled_1d_noise_regimes.csv`, `tables/radar_1d_ground_truth_24cond.csv` |

## Available methods

| Method | Entry point | Execution requirements |
|---|---|---|
| FBME-Fast | `torch_sbl_fastest_stable.make_fastest_plan` | CUDA, complex64, Triton, fixed-shape CUDA Graph |
| FBME-Stable | `torch_sbl_fastest_stable.make_stable_plan` | CUDA, complex64, Triton, fixed-shape CUDA Graph |
| FBME-Fast+ (post-submission) | `torch_sbl.make_fbme_fast_plus_sbl_plan` | CUDA, complex64, Triton, fixed-shape 2-D or 1-D CUDA Graph |
| FBME-Stable+ / FBME-SBL+ (post-submission) | `torch_sbl.make_fbme_plus_sbl_plan` | CUDA, complex64, Triton, fixed-shape 2-D or 1-D CUDA Graph |
| General FBME solver | `torch_sbl.sbl_2d` / `fast_sbl` | Computation and execution configured through `SBLConfig` |
| Dense EM-SBL | `literature_reproduction.dense_em_sbl` | PyTorch on the input tensor's CPU or CUDA device |
| UAMP-SBL (paper updates) | `literature_reproduction.paper_uamp_sbl` | CUDA; a single scene |
| UAMP (engineering variant) | `literature_reproduction.uamp_sbl` | `backend="torch"` or `"triton"`; the latter requires CUDA and Triton |
| CoFEM (complex Fourier adaptation) | `literature_reproduction.complex_fourier_cofem` | CUDA; a noise variance supplied by the caller |
| GGAMP-SBL (complex adaptation) | `literature_reproduction.ggamp_sbl` | PyTorch; a noise variance supplied by the caller |
| 2D-AFCIFSBL (partial Fourier adaptation) | `literature_reproduction.afcifsbl_2d` | PyTorch; a single two-dimensional scene |

Dense EM uses the same implementation on CPU and GPU. Likewise, the Torch and Triton paths of the engineering UAMP variant are execution options, not separate methods from the literature. This repository does not contain an independent FFD-SBL implementation. See [Sources and citations](SOURCES.md) for differences between these implementations and the cited methods.

## Installation

Python 3.10 or later is required. Dependency ranges follow the project's PyTorch 2.6 and Triton 3.2 environment. Linux or WSL2 is recommended for CUDA execution. First install PyTorch 2.6.0 with a build compatible with your driver, following the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/). Fast and Stable require a CUDA-enabled build.

Clone the repository:

```bash
git clone https://github.com/ybb3663/FBME-SBL.git
cd FBME-SBL
```

From the repository root, install the package:

```bash
python -m pip install .
```

For Fast, Stable, or the Triton UAMP variant, install the optional Triton dependency:

```bash
python -m pip install ".[triton]"
```

On native Windows, this optional dependency uses `triton-windows`. Providing that installation option does not mean that all native Windows driver combinations have been validated. CPU-only systems can use methods such as Dense EM, but cannot run Fast or Stable. The algorithm packages do not require NumPy, SciPy, or dataset packages to import.

The following command checks installation and package exports without running a solver:

```bash
python -c "import torch_sbl, torch_sbl_fastest_stable, literature_reproduction; print(torch_sbl.__version__)"
```

## Input model

- For a single two-dimensional scene, `data` is a complex observation tensor of shape `[M1, M2]`. The reconstruction grid is specified by `grid_shape=(N1, N2)`, with `0 < Mi <= Ni`.
- The default model uses a **prefix observation block of the unnormalized two-dimensional DFT**: `data = fft2(x)[:M1, :M2] + noise`. DFT ordering, amplitude scaling, and phase conventions must agree. A grayscale image, magnitude image, or arbitrary raw radar file is not a direct substitute for these complex observations.
- `complex64` represents each complex value using two float32 components; it does not specify the grid size. Fast and Stable require complex64. Other interfaces may support different types; see their source code.
- The general `sbl_2d` interface supports batched input and some mask configurations. Batching and mask support differ across the literature implementations, so their interfaces are not interchangeable in every configuration.
- For CoFEM and GGAMP, `noise_variance` is the complex noise power `E[|noise|^2]`, in the same amplitude scale as the observations. The caller must supply or estimate it; do not pass an SNR value in decibels directly.

## FBME-Fast and FBME-Stable

The following functions accept observations prepared by the caller. They do not load or generate data.

```python
import torch
from torch_sbl_fastest_stable import make_fastest_plan, make_stable_plan


def build_fbme_plans(data: torch.Tensor, grid_shape: tuple[int, int]):
    if not data.is_cuda or data.dtype != torch.complex64:
        raise ValueError("data must be a CUDA complex64 tensor")
    fast_plan = make_fastest_plan(data, grid_shape, polish_size=32)
    stable_plan = make_stable_plan(data, grid_shape, polish_size=32)
    return fast_plan, stable_plan


def reconstruct_pair(fast_plan, stable_plan, data):
    # Each replay returns graph-owned storage. Clone outputs to retain them.
    fast_x = fast_plan.replay(data).x.clone()
    stable_x = stable_plan.replay(data).x.clone()
    return fast_x, stable_x
```

Plan construction includes warm-up and CUDA Graph capture. To reuse a plan, keep the input shape, dtype, device, and reconstruction grid unchanged. By default, `replay()` submits work asynchronously; use `synchronize=True` when an explicit wait is needed. Do not share one plan between concurrent calls. The plan also owns the returned posterior state; copy the fields you need to retain before the next call.

The default configurations differ as follows:

| Configuration | Active-set capacity (`polish_size`) | Active-set evaluations | Residual candidate exchanges | Fixed-budget diagnostics |
|---|---:|---:|---:|---|
| FBME-Fast | 32 | 2 | 0 | Disabled |
| FBME-Stable | 32 | 3 | 12 | Enabled |

The caller can set `polish_size`; its default remains 32. This is the active-set capacity, not the true number of targets, and increasing it does not necessarily improve accuracy. Fast and Stable are fixed-budget configurations. Their names do not guarantee reconstruction quality, convergence, or global optimality for arbitrary input. `SBLResult` provides the reconstruction, posterior information, and applicable diagnostics; see the source for the exact fields.

## Calling the literature implementations

The following example also expects existing CUDA complex64 observations for a single scene and a noise variance supplied by the caller. Each method retains its own parameters and update budget.

```python
from literature_reproduction import (
    dense_em_sbl, paper_uamp_sbl, uamp_sbl,
    complex_fourier_cofem, ggamp_sbl, afcifsbl_2d,
)


def reconstruct_with_method(name, data, grid_shape, noise_variance):
    if name == "dense":
        return dense_em_sbl(data, grid_shape)
    if name == "uamp_paper":
        return paper_uamp_sbl(data, grid_shape)
    if name == "uamp_triton":
        return uamp_sbl(data, grid_shape, backend="triton")
    if name == "cofem":
        return complex_fourier_cofem(
            data, grid_shape, noise_variance=noise_variance
        )
    if name == "ggamp":
        return ggamp_sbl(
            data, grid_shape, noise_variance=noise_variance, mean_remove=False
        )
    if name == "afcifsbl":
        return afcifsbl_2d(data, grid_shape)
    raise ValueError(f"Unknown method: {name}")
```

Each result object's `.x` field contains the reconstruction. The two-dimensional single-scene calls above return `[N1, N2]`. GGAMP retains a batch dimension when the batch size is greater than one and removes it when the batch size is one. Its noise-variance argument accepts only a scalar or a single-element tensor. Posterior field names and shapes are not necessarily identical across methods. GGAMP does not implement `mean_remove=True`; use `False`. Its default `noise_scale=3.0` internally scales the supplied variance; see [Sources and citations](SOURCES.md).

## Typical RTX 4090 example

The [typical RTX 4090 example](RTX4090_EXAMPLE.md) is available as a [downloadable archive](rtx4090_typical_example.zip). It contains saved results and a plotting workflow for regenerating the GPU rows of Table 2 and Fig. 3. The archived setting uses seed 200, a 10 dB SNR, a 40 x 32 reconstruction grid, and 20 x 16 observations.

This example regenerates reported results from saved records; it does not rerun the original solver comparison or establish independent reproduction of its timings. The original RTX 4090 runner and input arrays are not included in the available archive. See the [example guide](RTX4090_EXAMPLE.md) for extraction instructions; the archive contains a detailed README, protocol, and provenance record. Its plotting requirements are separate from the solver installation above.

## Repository layout

```text
torch_sbl/                  # Core solvers, Fourier operators, Triton, CUDA Graph
torch_sbl_fastest_stable/   # Locked ICASSP 2027 FBME-Fast and FBME-Stable configuration wrappers
tables/                     # CSV tables for the ICASSP 2027 rebuttal and FBME-SBL+
literature_reproduction/    # Independent literature implementations
README.md                   # Method overview, benchmark summary, and usage guide
REBUTTAL_RESULTS.md         # ICASSP 2027 rebuttal responses and per-condition tables
RTX4090_EXAMPLE.md          # Guide to the archived RTX 4090 example
rtx4090_typical_example.zip # Archived Table 2 GPU rows / Fig. 3 materials
rtx4090_typical_example_SHA256.txt # Archive integrity checksum
pyproject.toml              # Package installation and dependencies
SOURCES.md                  # Method provenance and citations
NOTICE.md                   # Licensing status and third-party dependencies
.gitignore
```

This directory is prepared for publication as a GitHub repository. No MIT, Apache, or other open-source license has been granted by this release. The rights holder must determine the licensing terms; see [Licensing notice](NOTICE.md).
