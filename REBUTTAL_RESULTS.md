# ICASSP 2027 rebuttal results (Paper 16339)

This document contains the verbatim ICASSP 2027 rebuttal responses and condition-level benchmark tables for Paper 16339. For a method overview and API usage examples, see [README.md](README.md); summary CSV files are stored in `tables/`.

## Experimental scope and shared conditions

Sections [BE38](#be38) through [BF46-5](#bf46-5) report post-submission experiments run with the locked ICASSP 2027 submission configurations (`torch_sbl_fastest_stable.make_fastest_plan` and `make_stable_plan`), which are unchanged from the initial repository release. Unless a table specifies otherwise, each entry reports the 50-seed median (seeds 1000..1049) on a 64x64 grid (N = 4096, M = 1024) with S = 21 point targets at 10 dB signal-to-noise ratio (SNR). Post-submission single-CUDA-Graph extensions (`FBME-Fast+` and `FBME-Stable+`, exposed in `torch_sbl`) are reported separately in [Post-submission extensions (FBME-SBL+)](#post-submission-extensions-fbme-sbl).

Within each benchmark setting, we supplied every solver with the same complex partial-Fourier observation tensor `y`, reconstruction grid `grid_shape`, and random seed. All solvers estimated noise power blindly from `y`, except `CoFEM` (Lin et al., IEEE TSP 2022) and `GGAMP-SBL` (Al-Shoukairi et al., IEEE TSP 2018), whose published algorithms require caller-supplied noise variance and therefore received the true noise power `sigma^2 = E[|n|^2]`. For batched 1-D range-Doppler benchmarks across B = 128 range bins, Table PLUS-2 (`tables/controlled_1d_noise_regimes.csv`) evaluates both per-bin independent blind noise estimation (Regime I) and frame-shared blind thermal-noise estimation (Regime II, where `UAMP-SBL`, `Dense SBL`, and `Triton UAMP+` use the same frame-wide shared noise model as `FBME-SBL+`).

Ground-truth synthetic and point-scatterer target benchmarks report normalized mean-square error (NMSE), defined as `NMSE = ||x_hat - x||_2^2 / ||x||_2^2`. Because measured stationary Boeing-727 inverse synthetic aperture radar (ISAR) data (`SBRA504`, 0-20 dB, 5 noise seeds 2027..2031) have no ground-truth reflectivity `x`, we evaluated standard ISAR focusing metrics, namely image entropy `H(x_hat) = -sum_n p_n ln p_n` with `p_n = |x_hat_n|^2 / sum_k |x_hat_k|^2` (lower is sharper) and image contrast `C(x_hat) = std(|x_hat|^2) / mean(|x_hat|^2)` (higher indicates stronger scatterer separation), paired with adjacent-aperture extrapolation error `E_ext = ||F_Omega_adj(x_hat) - Y_clean,Omega_adj||_2^2 / ||Y_clean,Omega_adj||_2^2` on the unobserved 1.5x frequency or pulse aperture (`Range-Doppler` = 1.0000). Aspect- and frequency-dependent aircraft scattering, continuous off-grid range-Doppler offsets, diffuse airframe returns, and 0-20 dB noise create a physical lower bound near 0.27-0.54 on `E_ext` across all tested estimators; pairing `H` with `E_ext` confirms that sharp focusing comes from phase-coherent scatterer recovery. Motion-compensated `SBRA504` concentrates aircraft energy sparsely (sparse, 2-D top-K energy E_topK=89.2%-91.1%, K/M=2.34%-12.5%, K/N=0.59%-3.12%; Fig. 2 E_top64=75.7%, 71.1% empty range bins), whereas uncompensated maneuvering `MIG-25` is defocused by rotational range-Doppler migration (non-sparse, E_top32=15.3%; archival entropy and contrast records are retained in `tables/measured_entropy_contrast.csv`).

Each condition in the tables below lists its measurement-domain and image-domain sparsity ratios (`S/M` and `S/N`, or active-capacity ratio `K/S`). In Table 1BFD4-1, the 16^2 grid (non-sparse, S/M=32.8%, S/N=8.20%; M = 64, N = 256, S = 21, adjacent-atom coherence 2/pi ~ 0.637) lies above the compressed-sensing (CS) recovery phase transition (NMSE 0.406-0.992 across all solvers at 5-10 dB) and marks the lower grid boundary below the 32^2-512^2 operating range (sparse, S/M=0.032%-8.20%, S/N=0.008%-2.05%). In Table 1BFD2-1, settings with K < Targets (K = 16 for 21, 32, or 48 targets, and K = 32 for 48 targets) test the deterministic K-term truncation bound `NMSE >= 1 - E_topK` motivating the `K ~ 1.5x` capacity guideline. For `2D-AFCIFSBL` (Wang et al., Remote Sensing 2024), which jointly estimates phase errors and reflectivity on random stepped-frequency waveforms via a Lipschitz diagonal bound `T = 2PQ + 1e-5`, applying that bound to phase-calibrated prefix-DFT blocks over-regularizes the posterior toward the scaled matched filter; see [SOURCES.md](SOURCES.md).

## BE38

> BE38. (1) \Omega indexes A's measured rows, S active columns; C (Eq. 3) is y's MxM covariance, \Sigma (Eq. 4) x's posterior covariance; TopK (Eq. 6) keeps K largest UAMP second moments |\mu^u|^2+v^u. We will restructure Secs. 2-3. (2) "Dense EM" (MacKay, 1500 steps) gives 0.106; textbook EM (\gamma+noise, 1000 steps) 0.099. Both overfit noise (\beta/\sigma^2~1e-5, 400-460 atoms); FBME keeps \beta/\sigma^2=0.99 and NMSE within 1.1-1.6x of true-support oracle (10-20 dB).

Table BE38-1. Dense SBL (MacKay), Textbook EM (gamma and noise), and FBME at 64x64 (sparse, S/M=2.05%, S/N=0.51%) (`tables/dense_and_textbook_em.csv`).

| Method | SNR (dB) | Budget | Finite | NMSE | beta/sigma^2 | Sig. Atoms | J_full | P50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense SBL (MacKay) | 10 | 30 | 50/50 | 0.0976 | 3.05e-05 | 448.5 | 621.1 | 126.18 |
| Dense SBL (MacKay) | 10 | 60 | 50/50 | 0.1016 | 2.98e-05 | 451.0 | 590.1 | - |
| Dense SBL (MacKay) | 10 | 100 | 50/50 | 0.1029 | 2.96e-05 | 452.5 | 575.6 | 380.05 |
| Dense SBL (MacKay) | 10 | 200 | 50/50 | 0.1038 | 2.95e-05 | 456.5 | 565.4 | - |
| Dense SBL (MacKay) | 10 | 400 | 50/50 | 0.1043 | 2.91e-05 | 458.5 | 557.7 | 1551.09 |
| Dense SBL (MacKay) | 10 | 800 | 50/50 | 0.1048 | 2.89e-05 | 458.5 | 555.5 | - |
| Dense SBL (MacKay) | 10 | 1500 | 50/50 | 0.1057 | 2.95e-05 | 457.0 | 555.6 | 5981.63 |
| FBME-Stable (T_e=3) | 10 | 3 | 50/50 | 3.149e-03 | 0.991 | 23.5 | 2005.8 | - |
| FBME-Fast (T_e=2) | 10 | 2 | 50/50 | 5.284e-03 | 1.156 | 32.0 | 2037.2 | - |
| Textbook EM (gamma+noise) | 5 | 30 | 50/50 | 0.2144 | 0.018 | 638.5 | 2133.4 | 285.06 |
| Textbook EM (gamma+noise) | 5 | 100 | 50/50 | 0.3003 | 1.43e-03 | 641.0 | 1510.3 | 935.28 |
| Textbook EM (gamma+noise) | 5 | 300 | 50/50 | 0.3162 | 5.76e-05 | 648.0 | 1127.9 | 3010.87 |
| Textbook EM (gamma+noise) | 5 | 1000 | 49/50 | 0.3175 | 1.43e-05 | 644.0 | 1022.9 | 10193.49 |
| Textbook EM (gamma+noise) | 10 | 30 | 50/50 | 0.0609 | 0.033 | 331.0 | 1095.2 | 291.16 |
| Textbook EM (gamma+noise) | 10 | 100 | 50/50 | 0.0933 | 1.76e-03 | 420.0 | 386.4 | 934.82 |
| Textbook EM (gamma+noise) | 10 | 300 | 50/50 | 0.0989 | 1.25e-04 | 424.0 | -28.5 | 2976.19 |
| Textbook EM (gamma+noise) | 10 | 1000 | 47/50 | 0.0986 | 4.42e-05 | 415.0 | -104.5 | 10079.77 |
| Textbook EM (gamma+noise) | 20 | 30 | 50/50 | 4.274e-03 | 0.098 | 21.0 | -880.8 | 288.32 |
| Textbook EM (gamma+noise) | 20 | 100 | 50/50 | 9.139e-03 | 2.81e-03 | 25.0 | -1874.3 | 942.10 |
| Textbook EM (gamma+noise) | 20 | 300 | 44/50 | 9.869e-03 | 6.14e-04 | 25.0 | -2235.7 | 2979.83 |
| Textbook EM (gamma+noise) | 20 | 1000 | 38/50 | 9.909e-03 | 4.65e-04 | 24.0 | -2265.2 | 10074.92 |

Table BE38-2. FBME-Stable and true-support least-squares (LS) oracle at 64x64 (sparse, S/M=2.05%, S/N=0.51%), 21 targets (`tables/dense_and_textbook_em.csv`).

| Condition | Oracle LS NMSE | FBME-Stable NMSE | FBME / Oracle |
| --- | ---: | ---: | ---: |
| 64x64, 5 dB (sparse, S/M=2.05%, S/N=0.51%) | 6.414e-03 | 0.0203 | 3.17x |
| 64x64, 10 dB (sparse, S/M=2.05%, S/N=0.51%) | 2.028e-03 | 3.149e-03 | 1.55x |
| 64x64, 20 dB (sparse, S/M=2.05%, S/N=0.51%) | 2.028e-04 | 2.227e-04 | 1.10x |

## 1BFD-1 and BF46-3

> 1BFD-1/BF46-3. In identical eager PyTorch, FBME-Stable is 1.5-2.3x faster and more accurate than UAMP-SBL. No prior SBL solver runs exact Bayesian updates in one GPU graph; fixed budgets and branch-free gates enable it (with fusion: 11-25x of 19-67x). Graph-captured Triton UAMP+ (different variances, initialization, damping, noise update): 1.0 ms, 13x higher NMSE.

Table 1BFD1-1. Same-algorithm execution ablation across 16^2-512^2 (`tables/eager_vs_graph.csv`).

| Grid | SNR (dB) | FBME NMSE | UAMP NMSE | FBME Eager (ms) | FBME Fused (ms) | FBME Graph (ms) | UAMP Eager (ms) | UAMP/Eager | Eager/Graph | UAMP/Stable | UAMP/Fast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 5 | 0.7955 | 0.8238 | 28.51 | 25.81 | 1.33 | 51.20 | 1.80x | 21.49x | 38.58x | 66.76x |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 10 | 0.4466 | 0.5303 | 28.87 | 24.35 | 1.33 | 49.80 | 1.73x | 21.75x | 37.53x | 64.67x |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 20 | 0.2569 | 0.3800 | 26.89 | 25.19 | 1.16 | 45.89 | 1.71x | 23.27x | 39.71x | 59.60x |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 5 | 0.0880 | 0.1785 | 26.86 | 24.84 | 1.39 | 46.70 | 1.74x | 19.28x | 33.52x | 57.66x |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 10 | 0.0218 | 0.0389 | 27.54 | 24.61 | 1.39 | 50.45 | 1.83x | 19.77x | 36.23x | 62.28x |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 20 | 1.048e-03 | 3.619e-03 | 27.18 | 30.87 | 1.22 | 54.57 | 2.01x | 22.23x | 44.63x | 67.28x |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 5 | 0.0203 | 0.0794 | 27.78 | 24.83 | 1.42 | 48.29 | 1.74x | 19.62x | 34.11x | 58.15x |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 10 | 3.149e-03 | 0.0165 | 31.46 | 26.81 | 1.26 | 55.34 | 1.76x | 24.92x | 43.83x | 66.39x |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 20 | 2.227e-04 | 1.329e-03 | 27.00 | 24.23 | 1.41 | 46.22 | 1.71x | 19.14x | 32.76x | 55.45x |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 5 | 6.303e-03 | 0.0551 | 28.97 | 23.87 | 1.57 | 49.48 | 1.71x | 18.50x | 31.60x | 53.81x |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 10 | 1.873e-03 | 0.0155 | 31.19 | 30.78 | 1.45 | 55.40 | 1.78x | 21.52x | 38.22x | 60.44x |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 20 | 4.892e-05 | 1.485e-03 | 27.31 | 23.66 | 1.38 | 49.86 | 1.83x | 19.82x | 36.19x | 54.34x |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 5 | 9.978e-04 | 0.0530 | 28.37 | 26.00 | 1.58 | 55.18 | 1.94x | 17.95x | 34.91x | 52.60x |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 10 | 3.453e-04 | 0.0163 | 32.27 | 28.35 | 1.79 | 53.28 | 1.65x | 18.03x | 29.77x | 50.81x |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 20 | 3.989e-05 | 1.636e-03 | 28.59 | 29.88 | 1.80 | 66.07 | 2.31x | 15.93x | 36.81x | 63.01x |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 5 | 2.087e-04 | 0.0537 | 31.35 | 25.37 | 2.53 | 48.08 | 1.53x | 12.37x | 18.97x | 33.00x |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 10 | 7.304e-05 | 0.0169 | 28.09 | 24.45 | 2.54 | 49.54 | 1.76x | 11.04x | 19.48x | 33.97x |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 20 | 9.477e-06 | 1.714e-03 | 30.20 | 26.07 | 2.55 | 51.35 | 1.70x | 11.86x | 20.16x | 35.27x |

Table 1BFD1-2. Graph-captured Triton UAMP+ comparison (`tables/eager_vs_graph.csv`).

| Protocol | Condition | FBME-Stable NMSE | FBME-Stable P50 (ms) | Triton UAMP+ Graph NMSE | Triton UAMP+ Graph P50 (ms) | NMSE Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5-seed protocol (A_opt5b) | 64^2, 10 dB (sparse, S/M=2.05%, S/N=0.51%) | - | - | - | 1.01 | - |
| Warm GPU 200-sample interleaved | 64^2, 10 dB (sparse, S/M=2.05%, S/N=0.51%) | 3.149e-03 | 1.25 | 0.0419 | 0.89 | 13.31x |
| Warm GPU 200-sample interleaved | 128^2, 10 dB (sparse, S/M=0.51%, S/N=0.13%) | 1.873e-03 | 1.39 | 0.0428 | 1.02 | 22.84x |
| Warm GPU 200-sample interleaved | 256^2, 10 dB (sparse, S/M=0.13%, S/N=0.032%) | 3.453e-04 | 1.59 | 0.1715 | 1.11 | 496.57x |
| Warm GPU 200-sample interleaved | 512^2, 10 dB (sparse, S/M=0.032%, S/N=0.008%) | 7.304e-05 | 2.55 | 6.435e+10 | 2.30 | 8.81e+14x |

## 1BFD-2 and BF46-1

> 1BFD-2/BF46-1. Choose K~1.5x expected targets. With K>=targets, FBME-Stable is most accurate and fastest for 10-48 targets (5-20 dB) and M/N=0.14-0.56. Exchange lifts screening recall from 58-72% to >=99.7% (256^2-512^2).

Table 1BFD2-1. Active-set capacity K sweep for FBME-Stable at 64x64, 10 dB (`tables/target_count_and_K.csv`; rows with K < Targets test the K-term truncation bound NMSE >= 1 - E_topK).

| Targets | K | NMSE | F1 | P50 (ms) | Recall (Screen) | Recall (Exch.) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 (sparse, S/M=0.98%, S/N=0.24%) | 16 (capacity-ok, K/S=160.0%) | 1.961e-03 | 0.9960 | 1.35 | 99.80% | 99.80% |
| 10 (sparse, S/M=0.98%, S/N=0.24%) | 32 (capacity-ok, K/S=320.0%) | 4.610e-03 | 0.9960 | 1.34 | 99.80% | 99.80% |
| 10 (sparse, S/M=0.98%, S/N=0.24%) | 48 (capacity-ok, K/S=480.0%) | 6.334e-03 | 0.9960 | 2.00 | 99.80% | 99.80% |
| 10 (sparse, S/M=0.98%, S/N=0.24%) | 64 (capacity-ok, K/S=640.0%) | 8.175e-03 | 0.9960 | 1.57 | 100.00% | 100.00% |
| 21 (sparse, S/M=2.05%, S/N=0.51%) | 16 (under-capacity, K/S=76.2%) | 0.1698 | 0.8492 | 1.42 | 76.19% | 74.29% |
| 21 (sparse, S/M=2.05%, S/N=0.51%) | 32 (capacity-ok, K/S=152.4%) | 3.149e-03 | 0.9950 | 1.50 | 99.62% | 99.90% |
| 21 (sparse, S/M=2.05%, S/N=0.51%) | 48 (capacity-ok, K/S=228.6%) | 6.764e-03 | 0.9968 | 1.61 | 99.81% | 100.00% |
| 21 (sparse, S/M=2.05%, S/N=0.51%) | 64 (capacity-ok, K/S=304.8%) | 8.802e-03 | 0.9991 | 1.58 | 99.90% | 100.00% |
| 32 (sparse, S/M=3.12%, S/N=0.78%) | 16 (under-capacity, K/S=50.0%) | 0.4051 | 0.6619 | 1.38 | 50.00% | 49.62% |
| 32 (sparse, S/M=3.12%, S/N=0.78%) | 32 (capacity-ok, K/S=100.0%) | 3.633e-03 | 0.9881 | 1.42 | 98.81% | 98.88% |
| 32 (sparse, S/M=3.12%, S/N=0.78%) | 48 (capacity-ok, K/S=150.0%) | 7.777e-03 | 0.9942 | 1.63 | 99.62% | 99.88% |
| 32 (sparse, S/M=3.12%, S/N=0.78%) | 64 (capacity-ok, K/S=200.0%) | 0.0109 | 0.9942 | 1.85 | 99.62% | 99.88% |
| 48 (sparse, S/M=4.69%, S/N=1.17%) | 16 (under-capacity, K/S=33.3%) | 0.5966 | 0.4814 | 1.74 | 33.33% | 32.00% |
| 48 (sparse, S/M=4.69%, S/N=1.17%) | 32 (under-capacity, K/S=66.7%) | 0.2684 | 0.7915 | 1.48 | 66.42% | 65.92% |
| 48 (sparse, S/M=4.69%, S/N=1.17%) | 48 (capacity-ok, K/S=100.0%) | 5.537e-03 | 0.9840 | 1.69 | 96.96% | 98.04% |
| 48 (sparse, S/M=4.69%, S/N=1.17%) | 64 (capacity-ok, K/S=133.3%) | 0.0107 | 0.9911 | 1.92 | 99.04% | 99.54% |

Table 1BFD2-2. Target-count sweep (10-48 targets, 5-20 dB) against all baselines; full 78-row table in `tables/target_count_and_K.csv`.

| Targets | SNR (dB) | K | FBME-Stable NMSE | FBME-Stable P50 (ms) | Best Completed Baseline (NMSE) | Fastest Baseline (P50) |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 10 (sparse, S/M=0.98%, S/N=0.24%) | 5 | 32 | 0.0237 | 1.42 | CoFEM (0.0455) | AFCIFSBL (7.24 ms) |
| 10 (sparse, S/M=0.98%, S/N=0.24%) | 10 | 32 | 4.610e-03 | 1.65 | UAMP-SBL (0.0145) | AFCIFSBL (7.21 ms) |
| 10 (sparse, S/M=0.98%, S/N=0.24%) | 20 | 32 | 3.479e-04 | 1.43 | UAMP-SBL (1.322e-03) | AFCIFSBL (7.11 ms) |
| 32 (sparse, S/M=3.12%, S/N=0.78%) | 5 | 32 | 0.0127 | 1.80 | CoFEM (0.0577) | AFCIFSBL (8.11 ms) |
| 32 (sparse, S/M=3.12%, S/N=0.78%) | 10 | 32 | 3.633e-03 | 1.28 | CoFEM (0.0179) | AFCIFSBL (6.89 ms) |
| 32 (sparse, S/M=3.12%, S/N=0.78%) | 20 | 32 | 3.609e-04 | 1.24 | UAMP-SBL (1.515e-03) | AFCIFSBL (6.93 ms) |
| 48 (sparse, S/M=4.69%, S/N=1.17%) | 5 | 48 | 0.0347 | 2.19 | CoFEM (0.0674) | AFCIFSBL (7.53 ms) |
| 48 (sparse, S/M=4.69%, S/N=1.17%) | 10 | 48 | 5.537e-03 | 1.65 | UAMP-SBL (0.0266) | AFCIFSBL (7.67 ms) |
| 48 (sparse, S/M=4.69%, S/N=1.17%) | 20 | 48 | 5.529e-04 | 2.11 | UAMP-SBL (2.049e-03) | AFCIFSBL (9.28 ms) |

Table 1BFD2-3. Screening and post-exchange true-target recall for FBME-Stable at 128^2-512^2 (`tables/target_count_and_K.csv`).

| Grid | SNR (dB) | Recall (Screen) | Recall (Exch.) | NMSE | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 5 | 99.81% | 99.81% | 6.303e-03 | 0.9957 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 10 | 99.81% | 99.90% | 1.873e-03 | 0.9957 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 20 | 99.71% | 99.90% | 4.892e-05 | 0.9977 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 5 | 57.90% | 99.71% | 9.977e-04 | 0.9985 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 10 | 59.33% | 99.81% | 3.453e-04 | 0.9985 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 20 | 59.90% | 99.81% | 3.989e-05 | 0.9985 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 5 | 70.48% | 100.00% | 2.087e-04 | 1.0000 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 10 | 71.14% | 100.00% | 7.304e-05 | 1.0000 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 20 | 71.62% | 100.00% | 9.477e-06 | 1.0000 |

Table 1BFD2-4. Measurement-ratio sweep (M/N = 0.1406 and 0.5625; full 48-row table in `tables/measurement_ratio.csv`).

| Family | M1xM2 | M/N | SNR (dB) | FBME-Stable NMSE | FBME-Stable P50 (ms) | Best Completed Baseline (NMSE) | Fastest Baseline (P50) | Oracle LS NMSE |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| C1 | 24x24 (sparse, S/M=3.65%, S/N=0.51%) | 0.1406 | 5 | 0.0450 | 1.33 | Triton UAMP+ (0.1172) | AFCIFSBL (7.54 ms) | 0.0119 |
| C1 | 24x24 (sparse, S/M=3.65%, S/N=0.51%) | 0.1406 | 10 | 0.0132 | 1.50 | Triton UAMP+ (0.0510) | AFCIFSBL (6.97 ms) | 3.759e-03 |
| C1 | 24x24 (sparse, S/M=3.65%, S/N=0.51%) | 0.1406 | 20 | 1.864e-03 | 1.73 | Dense SBL (MacKay) (6.856e-03) | AFCIFSBL (7.01 ms) | 3.759e-04 |
| C2 | 48x48 (sparse, S/M=0.91%, S/N=0.51%) | 0.5625 | 5 | 0.0101 | 1.41 | CoFEM (0.0747) | AFCIFSBL (9.06 ms) | 2.760e-03 |
| C2 | 48x48 (sparse, S/M=0.91%, S/N=0.51%) | 0.5625 | 10 | 3.034e-03 | 1.75 | CoFEM (0.0235) | AFCIFSBL (9.47 ms) | 8.728e-04 |
| C2 | 48x48 (sparse, S/M=0.91%, S/N=0.51%) | 0.5625 | 20 | 8.715e-05 | 1.23 | UAMP-SBL (4.626e-03) | AFCIFSBL (9.72 ms) | 8.728e-05 |

## 1BFD-3

> 1BFD-3. At equal T_e, exchange lowers NMSE at 10/20 dB (T_e=3: 4.5e-3->3.1e-3, 4.7e-4->2.2e-4), not 5 dB. Gate acceptance: 100% at T_e=3, 10% at T_e=6. Eq. (15): R_\beta=6.7e-3, R_\gamma=0.56 (3.2e-3 on detected atoms).

Table 1BFD3-1. Equal-T_e support-exchange ablation, gate acceptance rates, and Eq. (15) endpoint residuals at 64x64 (sparse, S/M=2.05%, S/N=0.51%) (`tables/exchange_ablation.csv`).

| SNR (dB) | T_e | L | NMSE | F1 | P50 (ms) | R_beta | R_gamma (all) | R_gamma (det.) | J_full | Gate Accept (t1..t5) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | 2 | 0 | 0.0160 | 0.9935 | 0.79 | 0.0382 | 0.5665 | 0.1165 | 3173.04 | 100% (exch: -) |
| 5 | 2 | 12 | 0.0193 | 0.9962 | 0.99 | 0.0768 | 0.3952 | 0.2633 | 3140.77 | 100% (exch: 100%) |
| 5 | 3 | 0 | 0.0143 | 0.9935 | 1.07 | 1.390e-03 | 0.3676 | 0.0333 | 3170.62 | 100%/100% (exch: -) |
| 5 | 3 | 12 | 0.0203 | 0.9953 | 1.25 | 2.843e-03 | 0.1888 | 7.646e-03 | 3135.71 | 100%/100% (exch: 100%) |
| 5 | 4 | 0 | 0.0134 | 0.9940 | 1.32 | 7.870e-05 | 0.2704 | 0.0180 | 3170.14 | 100%/100%/100% (exch: -) |
| 5 | 4 | 12 | 0.0205 | 0.9958 | 1.50 | 1.766e-04 | 0.1205 | 8.516e-04 | 3135.59 | 100%/100%/94% (exch: 100%) |
| 5 | 6 | 0 | 0.0126 | 0.9940 | 2.02 | 5.304e-05 | 0.1759 | 7.805e-03 | 3169.80 | 100%/100%/100%/100%/100% (exch: -) |
| 5 | 6 | 12 | 0.0201 | 0.9958 | 2.20 | 1.486e-04 | 0.1205 | 8.516e-04 | 3135.59 | 100%/100%/94%/16%/10% (exch: 100%) |
| 10 | 2 | 0 | 5.284e-03 | 0.9927 | 0.80 | 0.1369 | 0.7575 | 0.1299 | 2037.16 | 100% (exch: -) |
| 10 | 2 | 12 | 2.760e-03 | 0.9945 | 0.99 | 0.1456 | 0.5439 | 0.1915 | 2022.07 | 100% (exch: 100%) |
| 10 | 3 | 0 | 4.479e-03 | 0.9923 | 1.07 | 5.399e-03 | 0.4670 | 0.0276 | 2021.95 | 100%/100% (exch: -) |
| 10 | 3 | 12 | 3.149e-03 | 0.9950 | 1.24 | 6.666e-03 | 0.5619 | 3.219e-03 | 2005.76 | 100%/100% (exch: 100%) |
| 10 | 4 | 0 | 4.090e-03 | 0.9919 | 1.32 | 3.259e-04 | 0.3248 | 0.0162 | 2020.38 | 100%/100%/100% (exch: -) |
| 10 | 4 | 12 | 3.504e-03 | 0.9950 | 1.50 | 2.119e-03 | 0.5033 | 1.742e-03 | 2003.39 | 100%/100%/96% (exch: 100%) |
| 10 | 6 | 0 | 3.755e-03 | 0.9919 | 1.82 | 4.023e-05 | 0.2028 | 6.226e-03 | 2019.08 | 100%/100%/100%/100%/100% (exch: -) |
| 10 | 6 | 12 | 3.706e-03 | 0.9945 | 2.02 | 3.086e-04 | 0.2494 | 8.719e-04 | 2001.94 | 100%/100%/96%/90%/84% (exch: 100%) |
| 20 | 2 | 0 | 5.803e-04 | 0.9938 | 0.80 | 0.6128 | 0.9317 | 0.1439 | 112.08 | 100% (exch: -) |
| 20 | 2 | 12 | 2.221e-04 | 0.9942 | 1.00 | 0.6187 | 0.1520 | 0.1520 | 85.96 | 100% (exch: 100%) |
| 20 | 3 | 0 | 4.680e-04 | 0.9938 | 1.07 | 0.0494 | 0.7003 | 9.309e-03 | -280.86 | 100%/100% (exch: -) |
| 20 | 3 | 12 | 2.227e-04 | 0.9956 | 1.24 | 0.0333 | 7.934e-04 | 7.934e-04 | -287.37 | 100%/100% (exch: 100%) |
| 20 | 4 | 0 | 3.837e-04 | 0.9938 | 1.32 | 2.392e-03 | 0.4582 | 8.619e-03 | -286.50 | 100%/100%/100% (exch: -) |
| 20 | 4 | 12 | 2.227e-04 | 0.9956 | 1.48 | 7.079e-04 | 1.244e-05 | 1.244e-05 | -287.98 | 100%/100%/100% (exch: 100%) |
| 20 | 6 | 0 | 3.290e-04 | 0.9938 | 1.81 | 1.330e-04 | 0.2601 | 2.487e-03 | -288.06 | 100%/100%/100%/100%/100% (exch: -) |
| 20 | 6 | 12 | 2.204e-04 | 0.9956 | 2.00 | 6.516e-04 | 1.123e-05 | 1.125e-05 | -287.98 | 100%/100%/100%/48%/26% (exch: 100%) |

## 1BFD-4

> 1BFD-4. Across 16^2-512^2, FBME-Stable (1.2-2.6 ms) is 55-1375x faster than CoFEM, GGAMP and dense SBL, 19-45x than UAMP-SBL and 4-7x than AFCIFSBL; geometric-mean NMSE is >=9x below every baseline, winning all 15 32^2-512^2 settings; 16^2 (21 targets, 64 measurements) exceeds sparsity. Incomplete: dense SBL 256^2/512^2 (>10 GB), CoFEM 256^2/5 dB (non-finite).

Table 1BFD4-1. Median image reconstruction NMSE across 16^2-512^2 (21 targets, 50 seeds; `tables/main_grid_16_512.csv`; 16^2 has M = 64, S = 21, S/M = 0.328 above the CS recovery phase transition).

| Grid | SNR (dB) | FBME-Stable | FBME-Fast | UAMP-SBL | Triton UAMP+ | CoFEM | Dense SBL | GGAMP | AFCIFSBL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 5 | 0.7955 | 0.7027 | 0.8238 | 0.7559 | 0.6444 | 0.9919 | 0.7080 | 0.8276 |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 10 | 0.4466 | 0.4755 | 0.5303 | 0.4355 | 0.4057 | 0.5345 | 0.6241 | 0.7727 |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 20 | 0.2569 | 0.3557 | 0.3800 | 0.2558 | 0.1049 | 0.0561 | 0.5790 | 0.7500 |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 5 | 0.0880 | 0.0951 | 0.1785 | 0.2119 | 0.1146 | 0.4356 | 0.5803 | 0.8292 |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 10 | 0.0218 | 0.0261 | 0.0389 | 0.0537 | 0.0292 | 0.1341 | 0.5043 | 0.7750 |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 20 | 1.048e-03 | 3.016e-03 | 3.619e-03 | 3.766e-03 | 0.0111 | 0.0108 | 0.4759 | 0.7531 |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 5 | 0.0203 | 0.0160 | 0.0794 | 0.1592 | 0.0509 | 0.3140 | 0.5137 | 0.8275 |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 10 | 3.149e-03 | 5.284e-03 | 0.0165 | 0.0419 | 0.0162 | 0.0976 | 0.4576 | 0.7745 |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 20 | 2.227e-04 | 5.803e-04 | 1.329e-03 | 2.554e-03 | 2.660e-03 | 7.690e-03 | 0.4341 | 0.7516 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 5 | 6.303e-03 | 3.778e-03 | 0.0551 | 0.1549 | 0.0465 | 0.2818 | 0.5081 | 0.8300 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 10 | 1.873e-03 | 1.434e-03 | 0.0155 | 0.0428 | 0.0308 | 0.0833 | 0.4516 | 0.7763 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 20 | 4.892e-05 | 1.955e-04 | 1.485e-03 | 5.603e-03 | 4.728e-03 | 5.251e-03 | 0.4277 | 0.7538 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 5 | 9.977e-04 | 0.3238 | 0.0530 | 0.2442 | non-finite | OOM (>10 GB) | 0.5069 | 0.9051 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 10 | 3.453e-04 | 0.3023 | 0.0163 | 0.1715 | 0.0217 | OOM (>10 GB) | 0.4532 | 0.8507 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 20 | 3.989e-05 | 0.2951 | 1.636e-03 | 0.1643 | 0.7496 | OOM (>10 GB) | 0.4312 | 0.8289 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 5 | 2.087e-04 | 0.1978 | 0.0537 | 5.233e+10 | 0.0705 | OOM (>10 GB) | 0.5038 | 1.2366 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 10 | 7.304e-05 | 0.1925 | 0.0169 | 6.435e+10 | 0.7276 | OOM (>10 GB) | 0.4492 | 1.1839 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 20 | 9.476e-06 | 0.1847 | 1.714e-03 | 6.519e+10 | 0.7517 | OOM (>10 GB) | 0.4267 | 1.1569 |
| Geom. mean vs Stable | completed | 1.00x | 15.64x (18/18) | 11.12x (18/18) | 3186.6x (18/18) | 27.61x (17/18) | 9.18x (12/18) | 216.98x (18/18) | 373.02x (18/18) |

Table 1BFD4-2. CUDA P50 latency (ms) across 16^2-512^2 (`tables/main_grid_16_512.csv`).

| Grid | SNR (dB) | FBME-Stable | FBME-Fast | UAMP-SBL | Triton UAMP+ | CoFEM | Dense SBL | GGAMP | AFCIFSBL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 5 | 1.33 | 0.77 | 51.20 | 36.23 | 377.60 | 82.52 | 550.49 | 7.13 |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 10 | 1.33 | 0.77 | 49.80 | 35.99 | 451.88 | 81.06 | 522.91 | 7.43 |
| 16^2 (non-sparse, S/M=32.8%, S/N=8.20%) | 20 | 1.16 | 0.77 | 45.89 | 36.18 | 785.10 | 81.92 | 587.94 | 6.78 |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 5 | 1.39 | 0.81 | 46.70 | 38.04 | 399.07 | 76.88 | 525.50 | 7.47 |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 10 | 1.39 | 0.81 | 50.45 | 42.26 | 455.97 | 80.99 | 505.28 | 7.49 |
| 32^2 (sparse, S/M=8.20%, S/N=2.05%) | 20 | 1.22 | 0.81 | 54.57 | 35.94 | 609.78 | 98.93 | 554.09 | 6.86 |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 5 | 1.42 | 0.83 | 48.29 | 36.90 | 353.72 | 109.53 | 549.11 | 7.30 |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 10 | 1.26 | 0.83 | 55.34 | 39.98 | 507.12 | 109.41 | 530.76 | 7.52 |
| 64^2 (sparse, S/M=2.05%, S/N=0.51%) | 20 | 1.41 | 0.83 | 46.22 | 35.26 | 1045.11 | 121.23 | 517.70 | 6.73 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 5 | 1.57 | 0.92 | 49.48 | 36.20 | 336.30 | 1862.10 | 501.02 | 9.31 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 10 | 1.45 | 0.92 | 55.40 | 36.65 | 428.88 | 1880.87 | 524.93 | 10.10 |
| 128^2 (sparse, S/M=0.51%, S/N=0.13%) | 20 | 1.38 | 0.92 | 49.86 | 36.71 | 588.26 | 1894.74 | 498.51 | 9.29 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 5 | 1.58 | 1.05 | 55.18 | 43.29 | non-finite | OOM (>10 GB) | 526.44 | 9.81 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 10 | 1.79 | 1.05 | 53.28 | 42.17 | 485.41 | OOM (>10 GB) | 561.61 | 10.76 |
| 256^2 (sparse, S/M=0.13%, S/N=0.032%) | 20 | 1.80 | 1.05 | 66.07 | 43.74 | 154.54 | OOM (>10 GB) | 526.30 | 9.84 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 5 | 2.53 | 1.46 | 48.08 | 42.54 | 962.13 | OOM (>10 GB) | 513.16 | 10.23 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 10 | 2.54 | 1.46 | 49.54 | 39.77 | 399.30 | OOM (>10 GB) | 542.78 | 10.64 |
| 512^2 (sparse, S/M=0.032%, S/N=0.008%) | 20 | 2.55 | 1.46 | 51.35 | 41.94 | 364.12 | OOM (>10 GB) | 495.29 | 10.52 |
| Speedup vs Stable | completed | 1.00x | 0.57x-0.67x | 18.97x-44.63x | 15.64x-31.67x | 86.09x-740.92x | 55.18x-1375.2x | 194.44x-508.79x | 4.04x-6.97x |

## BF46-2

> BF46-2. No baseline beats 1.6e-2 at any tested budget (best: CoFEM, 507 ms); FBME-Stable reaches 2.8-3.7e-3 in 1.1-2.1 ms.

Table BF462-1. Accuracy and latency across iteration budgets for all six baselines, textbook EM, and FBME at 64x64, 10 dB (sparse, S/M=2.05%, S/N=0.51%) (`tables/budget_sweeps.csv`). Archival 30-iteration CoFEM P50 in `tables/main_grid_16_512.csv` is 507.12 ms; the budget-sweep rerun below recorded 563.21 ms with identical median NMSE (0.0162).

| Method | Budget | Finite | NMSE | NMSE Q25 | NMSE Q75 | F1 | P50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FBME-Stable | 2 (T_e) | 50/50 | 2.760e-03 | 2.277e-03 | 3.148e-03 | 0.9945 | 1.15 |
| FBME-Stable | 3 (T_e) | 50/50 | 3.149e-03 | 2.755e-03 | 3.774e-03 | 0.9950 | 1.43 |
| FBME-Stable | 4 (T_e) | 50/50 | 3.504e-03 | 2.909e-03 | 4.150e-03 | 0.9950 | 1.72 |
| FBME-Stable | 6 (T_e) | 50/50 | 3.706e-03 | 2.998e-03 | 4.496e-03 | 0.9945 | 2.13 |
| FBME-Fast | 2 (T_e) | 50/50 | 5.284e-03 | 4.785e-03 | 7.203e-03 | 0.9927 | 0.84 |
| FBME-Fast | 3 (T_e) | 50/50 | 4.479e-03 | 3.873e-03 | 5.744e-03 | 0.9923 | 1.35 |
| FBME-Fast | 4 (T_e) | 50/50 | 4.090e-03 | 3.459e-03 | 5.273e-03 | 0.9919 | 1.43 |
| FBME-Fast | 6 (T_e) | 50/50 | 3.755e-03 | 3.154e-03 | 4.508e-03 | 0.9919 | 2.09 |
| CoFEM | 10 (iterations) | 50/50 | 0.5304 | 0.5144 | 0.5380 | 0.0000 | 55.66 |
| CoFEM | 30 (iterations) | 50/50 | 0.0162 | 0.0155 | 0.0167 | 0.9980 | 563.21 |
| CoFEM | 60 (iterations) | 50/50 | 0.0219 | 0.0207 | 0.0228 | 0.9980 | 1033.01 |
| UAMP-SBL | 10 (iterations) | 50/50 | 0.6377 | 0.6235 | 0.6557 | 0.0000 | 20.36 |
| UAMP-SBL | 30 (iterations) | 50/50 | 0.0165 | 0.0161 | 0.0172 | 0.9845 | 64.85 |
| UAMP-SBL | 100 (iterations) | 50/50 | 0.0426 | 0.0356 | 0.0464 | 0.1970 | 187.82 |
| UAMP-SBL | 300 (iterations) | 50/50 | 0.0343 | 0.0245 | 0.0452 | 0.2596 | 562.57 |
| Triton UAMP+ | 10 (iterations) | 50/50 | 0.0380 | 0.0338 | 0.0461 | 0.9953 | 16.28 |
| Triton UAMP+ | 30 (iterations) | 50/50 | 0.0419 | 0.0400 | 0.0430 | 0.9670 | 43.14 |
| Triton UAMP+ | 100 (iterations) | 50/50 | 0.0844 | 0.0822 | 0.0877 | 0.0898 | 146.28 |
| Dense SBL (MacKay) | 30 (iterations) | 50/50 | 0.0976 | 0.0944 | 0.1031 | 0.0850 | 126.18 |
| Dense SBL (MacKay) | 60 (iterations) | 50/50 | 0.1016 | 0.0976 | 0.1070 | 0.0797 | - |
| Dense SBL (MacKay) | 100 (iterations) | 50/50 | 0.1029 | 0.0991 | 0.1089 | 0.0778 | 380.05 |
| Dense SBL (MacKay) | 200 (iterations) | 50/50 | 0.1038 | 0.1010 | 0.1105 | 0.0765 | - |
| Dense SBL (MacKay) | 400 (iterations) | 50/50 | 0.1043 | 0.1015 | 0.1108 | 0.0760 | 1551.09 |
| Dense SBL (MacKay) | 800 (iterations) | 50/50 | 0.1048 | 0.1025 | 0.1109 | 0.0759 | - |
| Dense SBL (MacKay) | 1500 (iterations) | 50/50 | 0.1057 | 0.1026 | 0.1112 | 0.0757 | 5981.63 |
| Textbook EM (gamma+noise) | 30 (iterations) | 50/50 | 0.0609 | 0.0585 | 0.0626 | - | 291.16 |
| Textbook EM (gamma+noise) | 100 (iterations) | 50/50 | 0.0933 | 0.0914 | 0.0980 | - | 934.82 |
| Textbook EM (gamma+noise) | 300 (iterations) | 50/50 | 0.0989 | 0.0966 | 0.1040 | - | 2976.19 |
| Textbook EM (gamma+noise) | 1000 (iterations) | 47/50 | 0.0986 | 0.0971 | 0.1028 | - | 10079.77 |
| GGAMP | 5 (outer_iterations) | 50/50 | 0.6908 | 0.6795 | 0.6996 | 0.0000 | 179.76 |
| GGAMP | 15 (outer_iterations) | 50/50 | 0.4576 | 0.4396 | 0.4839 | 0.0000 | 531.80 |
| GGAMP | 30 (outer_iterations) | 50/50 | 0.2070 | 0.1893 | 0.2325 | 0.0000 | 1097.42 |
| GGAMP | 60 (outer_iterations) | 50/50 | 0.0638 | 0.0573 | 0.0749 | 0.0000 | 2095.62 |
| GGAMP | 120 (outer_iterations) | 50/50 | 0.0350 | 0.0336 | 0.0372 | 0.0000 | 4109.85 |
| GGAMP | 240 (outer_iterations) | 50/50 | 0.0316 | 0.0308 | 0.0326 | 0.0000 | 8172.42 |
| AFCIFSBL | 10 (iterations) | 50/50 | 0.7745 | 0.7705 | 0.7765 | 0.0102 | 6.87 |
| AFCIFSBL | 30 (iterations) | 50/50 | 0.7745 | 0.7705 | 0.7765 | 0.0102 | 6.43 |
| AFCIFSBL | 100 (iterations) | 50/50 | 0.7745 | 0.7705 | 0.7765 | 0.0102 | 6.22 |
| AFCIFSBL | 300 (iterations) | 50/50 | 0.7745 | 0.7705 | 0.7765 | 0.0102 | 6.25 |

## BF46-4

> BF46-4. Varying L (0-24), damping (0.02-0.2) or T_u coefficient (0.4-3.2) keeps NMSE below every baseline. T_e=3 is the shortest cycle refitting \gamma, \beta post-exchange (R_\beta 19-27x below T_e=2); extra steps change evidence <=0.2%. \nu bounds false alarms; gate margin guards float32 round-off (0-256 changes NMSE <1%).

Table BF464-1. Single-parameter sensitivity around defaults (* marks default) at 64x64, T_e=3 (sparse, S/M=2.05%, S/N=0.51%) (`tables/parameter_sensitivity.csv`).

| SNR (dB) | Param | Value | NMSE | NMSE IQR | F1 | P50 (ms) | T_u Iters |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | L | 0 | 0.0143 | 5.366e-03 | 0.9935 | 1.05 | 4 |
| 5 | L | 4 | 0.0192 | 5.219e-03 | 0.9958 | 1.22 | 4 |
| 5 | L | 8 | 0.0213 | 4.530e-03 | 0.9949 | 1.70 | 4 |
| 5 | L | 12* | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | L | 16 | 0.0203 | 3.168e-03 | 0.9953 | 1.22 | 4 |
| 5 | L | 24 | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | damping | 0.02 | 0.0203 | 3.273e-03 | 0.9935 | 1.23 | 4 |
| 5 | damping | 0.05* | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | damping | 0.1 | 0.0203 | 3.507e-03 | 0.9953 | 1.23 | 4 |
| 5 | damping | 0.2 | 0.0206 | 3.666e-03 | 0.9949 | 1.22 | 4 |
| 5 | c | 0.4 | 0.0188 | 2.748e-03 | 0.9967 | 1.20 | 3 |
| 5 | c | 0.8* | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | c | 1.6 | 0.0204 | 3.091e-03 | 0.9945 | 1.31 | 7 |
| 5 | c | 3.2 | 0.0223 | 3.274e-03 | 0.9949 | 1.47 | 13 |
| 5 | nu | 0.1 | 0.0203 | 3.168e-03 | 0.9962 | 1.23 | 4 |
| 5 | nu | 0.5* | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | nu | 1 | 0.0203 | 3.168e-03 | 0.9940 | 1.23 | 4 |
| 5 | nu | 2 | 0.0203 | 3.168e-03 | 0.9890 | 1.64 | 4 |
| 5 | margin | 0 | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | margin | 16 | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | margin | 64* | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 5 | margin | 256 | 0.0203 | 3.168e-03 | 0.9953 | 1.23 | 4 |
| 10 | L | 0 | 4.479e-03 | 1.872e-03 | 0.9923 | 1.23 | 4 |
| 10 | L | 4 | 5.070e-03 | 2.456e-03 | 0.9955 | 1.27 | 4 |
| 10 | L | 8 | 4.498e-03 | 1.748e-03 | 0.9950 | 1.26 | 4 |
| 10 | L | 12* | 3.149e-03 | 1.019e-03 | 0.9950 | 1.24 | 4 |
| 10 | L | 16 | 3.149e-03 | 1.019e-03 | 0.9950 | 1.22 | 4 |
| 10 | L | 24 | 3.149e-03 | 1.019e-03 | 0.9950 | 1.23 | 4 |
| 10 | damping | 0.02 | 2.840e-03 | 8.548e-04 | 0.9973 | 1.89 | 4 |
| 10 | damping | 0.05* | 3.149e-03 | 1.019e-03 | 0.9950 | 1.66 | 4 |
| 10 | damping | 0.1 | 5.000e-03 | 1.464e-03 | 0.9950 | 1.87 | 4 |
| 10 | damping | 0.2 | 4.381e-03 | 1.654e-03 | 0.9954 | 2.27 | 4 |
| 10 | c | 0.4 | 2.223e-03 | 8.328e-04 | 0.9995 | 1.26 | 3 |
| 10 | c | 0.8* | 3.149e-03 | 1.019e-03 | 0.9950 | 1.25 | 4 |
| 10 | c | 1.6 | 6.200e-03 | 7.153e-04 | 0.9986 | 1.31 | 7 |
| 10 | c | 3.2 | 6.799e-03 | 1.304e-03 | 0.9945 | 1.47 | 13 |
| 10 | nu | 0.1 | 3.149e-03 | 1.019e-03 | 0.9964 | 1.23 | 4 |
| 10 | nu | 0.5* | 3.149e-03 | 1.019e-03 | 0.9950 | 1.42 | 4 |
| 10 | nu | 1 | 3.149e-03 | 1.019e-03 | 0.9945 | 1.23 | 4 |
| 10 | nu | 2 | 3.149e-03 | 1.019e-03 | 0.9922 | 1.23 | 4 |
| 10 | margin | 0 | 3.149e-03 | 1.019e-03 | 0.9950 | 1.23 | 4 |
| 10 | margin | 16 | 3.149e-03 | 1.019e-03 | 0.9950 | 1.23 | 4 |
| 10 | margin | 64* | 3.149e-03 | 1.019e-03 | 0.9950 | 1.23 | 4 |
| 10 | margin | 256 | 3.149e-03 | 1.019e-03 | 0.9950 | 1.23 | 4 |

Table BF464-2. Effect of T_e=3 (L=12) at 64x64 (sparse, S/M=2.05%, S/N=0.51%) from `tables/exchange_ablation.csv`: R_beta reduction from T_e=2 to T_e=3 and Type-II evidence change from T_e=3 to T_e=6.

| SNR (dB) | R_beta (T_e=2) | R_beta (T_e=3) | R_beta(2)/R_beta(3) | J_full (T_e=3) | J_full (T_e=6) | Rel. Delta J |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.0768 | 2.843e-03 | 27.02x | 3135.71 | 3135.59 | 0.004% |
| 10 | 0.1456 | 6.666e-03 | 21.84x | 2005.76 | 2001.94 | 0.190% |
| 20 | 0.6187 | 0.0333 | 18.59x | -287.37 | -287.98 | 0.213% |

Table BF464-3. Gate-margin sensitivity at T_e=6, 64x64 (sparse, S/M=2.05%, S/N=0.51%) (`tables/gate_margin.csv`).

| SNR (dB) | T_e | Margin | NMSE | Rel. Delta NMSE vs 64 | F1 | Accept t1..t5 | Monotone | P50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 5 | 6 | 0 | 0.0202 | 0.171% | 0.9958 | 100%/100%/100%/100%/100% | 100% | 2.31 |
| 5 | 6 | 1 | 0.0202 | 0.134% | 0.9958 | 100%/100%/100%/100%/96% | 100% | 2.30 |
| 5 | 6 | 4 | 0.0202 | 0.134% | 0.9958 | 100%/100%/100%/98%/78% | 100% | 2.31 |
| 5 | 6 | 16 | 0.0201 | 0.014% | 0.9958 | 100%/100%/100%/76%/30% | 100% | 2.31 |
| 5 | 6 | 64 | 0.0201 | 0.000% | 0.9958 | 100%/100%/94%/16%/10% | 100% | 2.29 |
| 5 | 6 | 256 | 0.0200 | 0.640% | 0.9958 | 100%/100%/10%/4%/2% | 100% | 2.08 |
| 10 | 6 | 0 | 3.706e-03 | 0.000% | 0.9945 | 100%/100%/100%/98%/96% | 100% | 2.00 |
| 10 | 6 | 1 | 3.706e-03 | 0.000% | 0.9945 | 100%/100%/100%/98%/96% | 100% | 2.00 |
| 10 | 6 | 4 | 3.706e-03 | 0.000% | 0.9945 | 100%/100%/100%/96%/90% | 100% | 1.99 |
| 10 | 6 | 16 | 3.706e-03 | 0.000% | 0.9945 | 100%/100%/96%/96%/90% | 100% | 2.00 |
| 10 | 6 | 64 | 3.706e-03 | 0.000% | 0.9945 | 100%/100%/96%/90%/84% | 100% | 2.00 |
| 10 | 6 | 256 | 3.691e-03 | 0.410% | 0.9945 | 100%/100%/96%/84%/74% | 100% | 2.00 |

## BF46-5

> BF46-5. On measured Boeing-727 SBRA504 (24 settings, 0-20 dB, 5 seeds) vs. all 7 baselines: in 64x32-256x128 2D phase history (12 settings), FBME-Fast/Stable give lowest entropy (3.51/3.52 vs. 3.96-6.42) and FBME-Fast lowest holdout NMSE (0.538; 0.9-2.9 ms, 417-1613x faster than CoFEM); in Fig. 2 (32-128 pulses, 12 settings), FBME-Stable wins 6/6 10-20 dB settings (0.50-0.58 ms). On ground-truth 2D ISAR models (Ship, Fighter, B727; 64^2/128^2, 5-20 dB, 18 settings), FBME-Stable tops completed baselines in 12/12 Ship/Fighter, 15/18 total (<=2.3 ms). Ongoing 2D/1D refinements (FBME-SBL+) are on GitHub.

Table BF465-1A. Reference-free 2-D measured Boeing-727 phase history SBRA504 (sparse, top-K energy E_topK=89.2%-91.1%, K/M=2.34%-12.5%, K/N=0.59%-3.12%; RawData with fft(RawData, dim=1) == rngpro, M/N = 1/4, 0-20 dB, 12 settings x 5 seeds 2027..2031; full 12-row table in `tables/measured_2d_sbra504_rawdata.csv`).

| Method | Finite | Entropy H (mean) | Contrast C (mean) | 2-D extrap. error E_ext (GMean) | P50 latency: 64x32 / 128x64 / 256x128 (ms) | Speedup vs CoFEM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FBME-Fast (frozen) | 12/12 | 3.514 | 22.52 | 0.5376 | 0.94 / 1.08 / 1.64 | 681.8x-1613.3x |
| FBME-Stable (frozen) | 12/12 | 3.517 | 24.29 | 0.6143 | 1.54 / 1.82 / 2.87 | 417.4x-920.4x |
| CoFEM (oracle noise) | 12/12 | 3.957 | 24.11 | 0.5413 | 641.61 / 766.82 / 2644.21 | 1.0x |
| Triton UAMP+ | 12/12 | 4.600 | 16.83 | 0.6277 | 44.66 / 46.30 / 43.97 | 14.4x-60.1x |
| UAMP-SBL | 12/12 | 4.276 | 27.84 | 0.7288 | 58.34 / 59.31 / 58.30 | 11.0x-45.4x |
| Dense SBL (MacKay) | 12/12 | 4.302 | 20.14 | 0.8051 | 94.08 / 327.89 / 12886.48 | 0.2x-6.8x |
| GGAMP-SBL (oracle noise) | 12/12 | 6.315 | 8.05 | 0.9861 | 574.67 / 469.05 / 479.15 | 1.1x-5.5x |
| 2D-AFCIFSBL | 12/12 | 6.418 | 7.61 | 1.0000 | 7.10 / 9.70 / 9.79 | 79.1x-270.2x |
| 2D Range-Doppler | 12/12 | 6.350 | 7.80 | 1.0000 | 0.01 / 0.03 / 0.02 | 25560.6x-114965.7x |

Table BF465-1B. Reference-free main-paper Fig. 2 measured SBRA504 cross-range benchmark (sparse, E_top64=75.7%, 71.1% empty range bins; P in {32, 64, 128} of 256 pulses across B = 128 range bins under per-bin independent estimation, 0-20 dB, 12 settings x 5 seeds 2027..2031; full 12-row table in `tables/measured_fig2_sbra504_all_baselines.csv`). In this pure-PyTorch release (`torch_sbl_fastest_stable`), Batch-128 P50 latency is 0.793-0.845 ms for `FBME-Fast` and 1.388-1.437 ms for `FBME-Stable`; the 0.50-0.58 ms latency in `BF46-5` above was timed with the fused shared-memory active-set Cholesky kernel on the identical `FBME-Stable` updates (T_e=3, L=12).

| Method | 10-20 dB wins vs all 7 baselines | Entropy H (mean) | Contrast C (mean) | Extrap. error E_ext (12-cond GMean) | Batch-128 P50: P=32 / 64 / 128 (ms) | Speedup vs CoFEM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FBME-Stable (frozen, Batch Graph) | 6/6 | 5.221 | 26.41 | 0.4453 | 1.423 / 1.388 / 1.437 | 948x-1579x |
| FBME-Fast (frozen, Batch Graph) | - | 5.202 | 26.62 | 0.4466 | 0.845 / 0.793 / 0.800 | 1596x-2764x |
| CoFEM (batched, oracle noise) | 0/6 (leads 0-5 dB) | 4.890 | 30.14 | 0.4185 | 1348.702 / 2191.955 / 1809.091 | 1.0x |
| Triton UAMP+ (batched) | 0/6 | 5.524 | 24.01 | 0.4959 | 50.723 / 44.319 / 43.869 | 27x-49x |
| UAMP-SBL (batched vmap) | 0/6 | 4.763 | 34.46 | 0.5409 | 93.639 / 85.072 / 84.397 | 14x-26x |
| GGAMP-SBL (batched, oracle noise) | 0/6 | 6.207 | 23.28 | 0.6338 | 550.905 / 548.700 / 562.265 | 2x-4x |
| Dense SBL (batched MacKay) | 0/6 | 5.503 | 25.52 | 0.7014 | 156.865 / 193.288 / 189.701 | 9x-11x |
| 2D-AFCIFSBL (identity range) | 0/6 | 7.133 | 11.91 | 1.0000 | 10.039 / 7.014 / 6.165 | 134x-313x |
| Range-Doppler (zero-padded IFFT) | 0/6 | 7.133 | 11.91 | 1.0000 | 0.055 / 0.016 / 0.015 | 24522x-136997x |

Table BF465-2. Two-dimensional ground-truth ISAR point-scatterer target models (Ship with 11 scatterers, Fighter with 29, and B727 with 44-46; 64^2 and 128^2 grids, 5-20 dB, 50 seeds 1000..1049; median image NMSE in `tables/isar_ground_truth_all3_targets.csv`). With K ~ 1.5-2x scatterer count, frozen `FBME-Stable` leads all completed (50/50 finite) baselines in 12/12 Ship and Fighter settings and 15/18 total settings at 1.36-2.31 ms.

| Target | Grid | Scatt. | SNR | K | FBME-Stable | P50 (ms) | FBME-Fast | UAMP-SBL | Triton UAMP+ | CoFEM | Dense SBL | GGAMP | AFCIFSBL | Oracle LS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ship | 64^2 (sparse, S/M=1.07%, S/N=0.27%) | 11 | 5 | 32 | 0.02574 | 1.79 | 0.01484 | 0.07772 | 0.1612 | 0.04893 | 0.3092 | 0.2792 | 0.8218 | 0.003461 |
| Ship | 64^2 (sparse, S/M=1.07%, S/N=0.27%) | 11 | 10 | 32 | 0.007436 | 1.56 | 0.006006 | 0.01665 | 0.04249 | 0.01573 | 0.09636 | 0.2207 | 0.7655 | 0.001094 |
| Ship | 64^2 (sparse, S/M=1.07%, S/N=0.27%) | 11 | 20 | 32 | 0.0003064 | 1.36 | 0.0009556 | 0.001344 | 0.002546 | 0.002386 | 0.007741 | 0.195 | 0.7423 | 0.0001094 |
| Ship | 128^2 (sparse, S/M=0.27%, S/N=0.067%) | 11 | 5 | 32 | 0.004766 | 1.71 | 0.3465 | 0.05616 | 0.1875 | 0.04603 | 0.2831 | 0.2767 | 0.8257 | 0.0008731 |
| Ship | 128^2 (sparse, S/M=0.27%, S/N=0.067%) | 11 | 10 | 32 | 0.002023 | 1.38 | 0.3441 | 0.01611 | 0.1008 | 0.01673 | 0.0836 | 0.2204 | 0.7701 | 0.0002761 |
| Ship | 128^2 (sparse, S/M=0.27%, S/N=0.067%) | 11 | 20 | 32 | 0.0003193 | 1.39 | 0.3401 | 0.00154 | 0.08412 | 0.01256 | 0.005179 | 0.1966 | 0.7471 | 2.76e-05 |
| Fighter | 64^2 (sparse, S/M=2.83%, S/N=0.71%) | 29 | 5 | 48 | 0.04675 | 1.42 | 0.05764 | 0.1663 | 0.2285 | 0.09804 (2/50 fail) | 0.3527 | 0.5615 | 0.8229 | 0.01071 |
| Fighter | 64^2 (sparse, S/M=2.83%, S/N=0.71%) | 29 | 10 | 48 | 0.0149 | 1.42 | 0.0276 | 0.0835 | 0.1103 | 0.04895 | 0.1098 | 0.5012 | 0.7681 | 0.003387 |
| Fighter | 64^2 (sparse, S/M=2.83%, S/N=0.71%) | 29 | 20 | 48 | 0.002322 | 1.41 | 0.00977 | 0.06245 | 0.07474 | 0.01708 | 0.008661 | 0.4787 | 0.7457 | 0.0003387 |
| Fighter | 128^2 (sparse, S/M=0.71%, S/N=0.18%) | 29 | 5 | 48 | 0.008206 | 1.74 | 0.01412 | 0.06303 | 0.1789 | 0.05777 (8/50 fail) | 0.2983 | 0.465 | 0.8222 | 0.00232 |
| Fighter | 128^2 (sparse, S/M=0.71%, S/N=0.18%) | 29 | 10 | 48 | 0.001992 | 1.58 | 0.06946 | 0.01663 | 0.0748 | 0.01804 | 0.09017 | 0.4068 | 0.7658 | 0.0007336 |
| Fighter | 128^2 (sparse, S/M=0.71%, S/N=0.18%) | 29 | 20 | 48 | 0.0006728 | 1.57 | 0.07366 | 0.001522 | 0.04422 | 0.03017 | 0.006187 | 0.3835 | 0.7414 | 7.34e-05 |
| B727 | 64^2 (sparse, S/M=4.30%, S/N=1.07%) | 44 | 5 | 96 | 0.1685 | 1.67 | 0.1721 | 0.2567 | 0.2792 | 0.1573 (4/50 fail) | 0.4406 | 0.6137 | 0.8188 | 0.02313 |
| B727 | 64^2 (sparse, S/M=4.30%, S/N=1.07%) | 44 | 10 | 96 | 0.09753 | 1.67 | 0.1477 | 0.1897 | 0.1297 | 0.07532 | 0.1448 | 0.5527 | 0.7605 | 0.007315 |
| B727 | 64^2 (sparse, S/M=4.30%, S/N=1.07%) | 44 | 20 | 96 | 0.08383 | 1.67 | 0.1356 | 0.1714 | 0.07714 | 0.04864 | 0.008497 | 0.5243 | 0.7367 | 0.0007315 |
| B727 | 128^2 (sparse, S/M=1.12%, S/N=0.28%) | 46 | 5 | 96 | 0.02077 | 2.31 | 0.04558 | 0.07516 | 0.181 | 0.06038 | 0.2871 | 0.6159 | 0.8229 | 0.003924 |
| B727 | 128^2 (sparse, S/M=1.12%, S/N=0.28%) | 46 | 10 | 96 | 0.01363 | 2.31 | 0.04735 | 0.0336 | 0.08149 | 0.02306 | 0.08115 | 0.5592 | 0.7674 | 0.001241 |
| B727 | 128^2 (sparse, S/M=1.12%, S/N=0.28%) | 46 | 20 | 96 | 0.01358 | 2.31 | 0.04695 | 0.0176 | 0.06164 | 0.014 | 0.004366 | 0.5358 | 0.7442 | 0.0001241 |

## Post-submission extensions (FBME-SBL+)

In post-submission extensions exposed in `torch_sbl` (`make_fbme_fast_plus_sbl_plan` and `make_fbme_plus_sbl_plan`), we retain the same PyTorch, Triton, and single-CUDA-Graph execution model while adding four solver refinements without altering `torch_sbl_fastest_stable`. First, `PrefixFourierOperator.gram_submatrix` evaluates exact active-to-candidate Fourier inner products in `O(KC)` time and memory from separable 1-D Dirichlet lookup tables, eliminating full-grid inverse fast Fourier transforms (IFFTs) during covariance-adjusted Type-II candidate scoring. Second, scale-invariant unitary approximate message passing (UAMP) screening with 3x3 local-peak priority (`uamp_scale_invariant_init=True`, `uamp_screening_nms_factor=0.25`) prevents 2-D sinc sidelobe ridges from filling the K active slots before `topk`, reducing `FBME-Fast+_2D` NMSE at 256^2 and 10 dB from 0.3023 to 2.467e-04 at 0.90 ms.

Third, `FBME-Stable+` combines two covariance-adjusted Type-II support-exchange rounds with variance-inflation-protected Type-II maximum a posteriori (MAP) shrinkage on dormant slots (`uamp_polish_static_shrink=True`), yielding lower NMSE than `FBME-Fast+` across all 15 32^2-512^2 settings, all 18 2-D ISAR target settings, and both 1-D noise regimes. Fourth, in batched 1-D Doppler imaging across B range bins, `batch_shared_noise=False` (Regime I, per-bin independent blind estimation) pairs single-channel pre-truncation noise regularization (`uamp_polish_pretrunc_noise_floor=0.5`) with an exact closed-form empty-support Type-II evidence gate `J(empty) = M ln(||y_b||_2^2 / M) + M` (`uamp_polish_null_support_gate=True`) so empty range bins avoid fitting K = 16 noise spikes without cross-bin pooling; setting `batch_shared_noise=True` (Regime II) estimates a joint Type-II maximum-likelihood (ML) receiver noise floor across the B range bins.

Table PLUS-1A. Post-submission 2-D ground-truth image reconstruction NMSE across 32^2-512^2 (`tables/fbme_plus_2d_clean_main_grid.csv`) and 2-D ISAR target models (`tables/isar_ground_truth_all3_targets.csv`). Across all 15 32^2-512^2 settings, `FBME-Stable+_2D` lowers geometric-mean NMSE from 7.964e-04 to 3.645e-04 (2.30-4.18 ms) and `FBME-Fast+_2D` lowers geometric-mean NMSE from 2.121e-02 to 8.166e-04 (0.71-1.38 ms); across all 18 2-D ISAR settings, `FBME-Stable+_2D` lowers geometric-mean NMSE from 7.974e-03 to 2.180e-03 (16/18 wins against completed baselines).

| Suite / condition | Frozen FBME-Stable NMSE | FBME-Fast+_2D NMSE | Fast+ P50 (ms) | FBME-Stable+_2D NMSE | Stable+ P50 (ms) | Best completed baseline (NMSE, P50) | Oracle LS NMSE |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Main 32^2, 10 dB (sparse, S/M=8.20%, S/N=2.05%) | 0.021848 | 0.049173 | 0.71 | 0.0094457 | 2.30 | CoFEM (0.02922, 456.0 ms) | - |
| Main 64^2, 5 dB (sparse, S/M=2.05%, S/N=0.51%) | 0.020307 | 0.0076942 | 0.72 | 0.0067725 | 2.35 | CoFEM (0.05090, 353.7 ms) | 6.414e-03 |
| Main 64^2, 10 dB (sparse, S/M=2.05%, S/N=0.51%) | 0.0031494 | 0.0029635 | 0.73 | 0.0021496 | 2.35 | CoFEM (0.01620, 507.1 ms) | 2.028e-03 |
| Main 64^2, 20 dB (sparse, S/M=2.05%, S/N=0.51%) | 0.00022268 | 0.00094819 | 0.73 | 0.00020771 | 2.35 | UAMP-SBL (0.001329, 46.2 ms) | 2.028e-04 |
| Main 128^2, 10 dB (sparse, S/M=0.51%, S/N=0.13%) | 0.0018727 | 0.00056812 | 0.80 | 0.00048971 | 2.55 | UAMP-SBL (0.01554, 55.4 ms) | - |
| Main 256^2, 10 dB (sparse, S/M=0.13%, S/N=0.032%) | 0.00034527 | 0.00024670 | 0.90 | 0.00012362 | 2.82 | UAMP-SBL (0.01635, 53.3 ms) | - |
| Main 512^2, 10 dB (sparse, S/M=0.032%, S/N=0.008%) | 7.3039e-05 | 3.5928e-05 | 1.38 | 3.1412e-05 | 4.18 | UAMP-SBL (0.01690, 49.5 ms) | - |
| ISAR Ship_64, 10 dB (sparse, S/M=1.07%, S/N=0.27%) | 0.0074358 | 0.0012316 | 0.72 | 0.0011357 | 2.33 | CoFEM (0.01573, 435.6 ms) | 0.0010945 |
| ISAR Ship_128, 10 dB (sparse, S/M=0.27%, S/N=0.067%) | 0.0020232 | 0.31559 | 0.80 | 0.00028103 | 2.53 | UAMP-SBL (0.01611, 49.9 ms) | 0.0002761 |
| ISAR Fighter_64, 10 dB (sparse, S/M=2.83%, S/N=0.71%) | 0.014896 | 0.059759 | 0.84 | 0.0048528 | 2.69 | CoFEM (0.04895, 1105.6 ms) | 0.0033870 |
| ISAR Fighter_128, 10 dB (sparse, S/M=0.71%, S/N=0.18%) | 0.0019923 | 0.0038613 | 0.92 | 0.00085711 | 2.94 | UAMP-SBL (0.01663, 51.8 ms) | 0.0007336 |
| ISAR B727_64, 5 dB (sparse, S/M=4.30%, S/N=1.07%) | 0.16849 | 0.22697 | 0.98 | 0.11673 | 3.12 | UAMP-SBL (0.25665, 52.6 ms) | 0.023132 |
| ISAR B727_64, 10 dB (sparse, S/M=4.30%, S/N=1.07%) | 0.097527 | 0.19039 | 0.97 | 0.063077 | 3.11 | CoFEM (0.07532, 869.6 ms) | 0.0073150 |
| ISAR B727_64, 20 dB (sparse, S/M=4.30%, S/N=1.07%) | 0.083829 | 0.18400 | 0.97 | 0.058760 | 3.12 | Dense SBL (0.008497, 119.9 ms) | 0.0007315 |
| ISAR B727_128, 5 dB (sparse, S/M=1.12%, S/N=0.28%) | 0.020773 | 0.066769 | 1.28 | 0.010177 | 4.06 | CoFEM (0.06038, 405.0 ms) | 0.0039237 |
| ISAR B727_128, 10 dB (sparse, S/M=1.12%, S/N=0.28%) | 0.013627 | 0.098952 | 1.27 | 0.0015334 | 4.10 | CoFEM (0.02306, 628.1 ms) | 0.0012408 |
| ISAR B727_128, 20 dB (sparse, S/M=1.12%, S/N=0.28%) | 0.013581 | 0.10908 | 1.27 | 0.0053927 | 4.09 | Dense SBL (0.004366, 1905.8 ms) | 0.0001241 |

Table PLUS-1B. Reference-free 2-D measured Boeing-727 RawData evaluation (sparse, top-K energy E_topK=89.2%-91.1%, K/M=2.34%-12.5%, K/N=0.59%-3.12%; 12 settings x 5 seeds 2027..2031, `tables/measured_2d_sbra504_rawdata.csv`). Type-II MAP dormant-slot shrinkage in `FBME-Fast+_2D` and `FBME-Stable+_2D` sharpens dominant scatterers (entropy 2.438 and 3.307 vs. 3.514 and 3.517) while zeroing weak diffuse airframe returns that contribute energy on the unobserved 1.5x aperture (E_ext 0.6951 and 0.6453 vs. 0.5376 for unshrunk `FBME-Fast`).

| 2-D measured RawData solver | Entropy H (mean) | Contrast C (mean) | 2-D extrap. error E_ext (GMean) | P50 latency range (ms) |
| --- | ---: | ---: | ---: | ---: |
| FBME-Fast (frozen, unshrunk K slots) | 3.514 | 22.52 | 0.5376 | 0.94-1.64 |
| FBME-Stable (frozen, unshrunk K slots) | 3.517 | 24.29 | 0.6143 | 1.54-2.87 |
| FBME-Fast+_2D (MAP dormant-slot shrink) | 2.438 | 33.18 | 0.6951 | 0.82-1.58 |
| FBME-Stable+_2D (2-round exchange + MAP shrink) | 3.307 | 23.16 | 0.6453 | 2.64-5.25 |
| Best Baseline: CoFEM (oracle sigma^2) | 3.957 | 24.11 | 0.5413 | 641.61-2644.21 |

Table PLUS-2. Batched 1-D range-Doppler evaluation across B = 128 range bins (K = 16 per bin in one CUDA Graph for `FBME-SBL+`) on 24-setting ground-truth radar (`Ship` and `Fighter`, P in {32, 64, 128} x 0-20 dB; sparse, S/M=0.067%-0.71%, S/N=0.034%-0.089%, 93.0%-94.5% empty range bins; `tables/radar_1d_ground_truth_24cond.csv`), 12-setting measured Fig. 2 SBRA504 (sparse, E_top64=75.7%, 71.1% empty range bins; `tables/measured_fig2_sbra504_all_baselines.csv`), and the three-regime comparison (`tables/controlled_1d_noise_regimes.csv`). At P = 32 (N/M = 256/32 = 8, matching the N/M = 8 undersampling factor of 512^2 in Table 1BFD1-2), fixed 0.1-damping `Triton UAMP+` under shared blind EM diverges in high-SNR target bins (24-cond True-NMSE GMean 49.58, 12-cond E_ext GMean 1.21e4); on the converged P in {64, 128} subset (N/M in {2, 4}), it reaches 0.210834 True-NMSE and 0.6112 E_ext.

| Noise regime | Method | 1-D GT True-NMSE (GMean) | 1-D GT Holdout-NMSE (GMean) | 1-D GT empty-bin energy (median) | Fig. 2 SBRA504 H (mean) | Fig. 2 SBRA504 C (mean) | Fig. 2 SBRA504 E_ext (GMean) | Batch-128 P50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regime I: per-bin blind | FBME-Stable+_1D (indep) | 0.002120 | 0.001656 | 0.000000 | 3.690 | 36.96 | 0.4520 | 2.35-2.38 |
| Regime I: per-bin blind | FBME-Fast+_1D (indep) | 0.006154 | 0.003536 | 0.000000 | 3.586 | 38.26 | 0.4709 | 0.96-1.04 |
| Regime I: per-bin blind | UAMP-SBL (indep, Luo 2021 Alg. 2) | 0.063275 | 0.009930 | 0.034562 | 4.763 | 34.46 | 0.5409 | 84.40-93.64 |
| Regime I: per-bin blind | Dense SBL (indep, MacKay) | 0.119974 | 0.111870 | 0.161710 | 5.503 | 25.52 | 0.7014 | 156.87-193.29 |
| Regime I: per-bin blind | FBME-Stable (frozen, indep) | 0.148952 | 0.093370 | 0.085107 | 5.221 | 26.41 | 0.4453 | 1.39-1.44 |
| Regime I: per-bin blind | FBME-Fast (frozen, indep) | 0.195215 | 0.112289 | 0.079323 | 5.202 | 26.62 | 0.4466 | 0.79-0.84 |
| Regime I: per-bin blind | Triton UAMP+ (indep) | 0.207880 | 0.116848 | 0.070187 | 5.524 | 24.01 | 0.4959 | 43.87-50.72 |
| Regime I: per-bin blind | 2D-AFCIFSBL (identity range) | 0.792370 | 1.000000 | 0.041920 | 7.133 | 11.91 | 1.0000 | 6.17-10.04 |
| Regime I: per-bin blind | Range-Doppler (zero-padded IFFT) | 0.792371 | 1.000000 | 0.041920 | 7.133 | 11.91 | 1.0000 | 0.01-0.06 |
| Regime II: frame-shared blind | FBME-Stable+_1D (shared blind) | 0.005647 | 0.003008 | 0.000000 | 3.953 | 33.75 | 0.3967 | 2.46-2.50 |
| Regime II: frame-shared blind | FBME-Fast+_1D (shared blind) | 0.014486 | 0.005783 | 0.000000 | 3.697 | 36.71 | 0.4292 | 1.09-1.16 |
| Regime II: frame-shared blind | UAMP-SBL (shared blind, Luo 2021 Eq. 56) | 0.063133 | 0.009628 | 0.039189 | 4.766 | 34.46 | 0.5424 | 53.04-55.26 |
| Regime II: frame-shared blind | Dense SBL (shared blind ML) | 0.120335 | 0.111905 | 0.147042 | 5.514 | 25.36 | 0.6972 | 99.24-138.32 |
| Regime II: frame-shared blind | Triton UAMP+ (shared blind EM) | 49.578482 | 28.914171 | 0.070004 | 4.827 | 30.70 | 12088.7761 | 46.03-46.90 |
| Regime III: frame-shared oracle | CoFEM (batched, oracle noise) | 0.065006 | 0.022099 | 0.026332 | 4.890 | 30.14 | 0.4185 | 1348.70-2191.95 |
| Regime III: frame-shared oracle | GGAMP-SBL (batched, oracle noise) | 0.265336 | 0.095865 | 0.041773 | 6.207 | 23.28 | 0.6338 | 548.70-562.26 |
