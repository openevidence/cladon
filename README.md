# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)

https://github.com/user-attachments/assets/4937bf23-dbb5-40a0-aa81-c444e52279b3

**Structure-aware multiple sequence alignment and maximum-likelihood phylogenetic tree inference with no dataset-specific tuning.**

*Current release: v1.19.0 (100k-tip ML phylogeny scaling — 5.89–13.58x faster on 16-vCPU CPU at up to 4.15x lower RAM with bit-exact bare-driver CUDA `TreeEngine<S>` parity up to 100,000 tips; 16-state RNA Helix-CTMC covariance-model ncRNA alignment lifting Rfam69 +1.41/+3.76 pp SP/TC and Rfam Large +1.27/+4.45 pp while cutting column expansion -57.0 to -63.5 pp; zero-dependency `.pbx` ingestion; 5 calibration & safety fixes with 0/180 prepared L4 nulls and bit-exact protein & DNA parity vs. v1.17.0; 9 tracked open constants [9 MSA, 0 phylogeny]; zero tuning knobs).*

CLADON aligns protein, DNA, RNA and coding sequences and infers maximum-likelihood trees in one C++20/OpenMP engine. Both full `CladonESM35` CPU alignment and full NVIDIA GPU acceleration (`CladonESM35`, Unified Recursive MSA, and bit-exact ML phylogenetics on `sm_80..sm_120 + compute_120`) now run out of the box from `pip install cladon` with zero PyTorch and zero `nvcc` required.

For proteins it combines amino-acid substitutions (LG), predicted 3Di structural states, evolutionary profiles and protein-language-model embeddings from the bundled 33.5M-parameter `CladonESM35` encoder. One unified recursive scale-free Pair-HMM and consistency-profile engine aligns every family size without a separate Plan-7 split.

- **Twilight-zone & large-N MSA:** 0.9093 SP / 0.6837 TC on Balifam 100 (2.93x faster on L4 GPU vs. v1.16.0), 0.8248 / 0.6851 on extHomFam 100 (2.80x faster), 0.8121 / 0.6693 on extHomFam 1000 (4.18x faster, +0.09 / +0.06 pp over v1.16.0), 0.8981 / 0.6584 on Balifam 1000 (4.44x faster), 0.8959 / 0.6999 on Rfam ncRNA (+1.54 pp TC via 16-state RNA Helix-CTMC; 0.8569 / 0.2874 on Rfam69 and 0.8815 / 0.2635 on Rfam Large N >= 700), 0.7885 / 0.5613 on BAliBASE 3 RV11 (1.76x faster), 0.4070 / 0.2800 on Mattbench twilight (9/34 remote homologs detected), 0.9113 / 0.6685 on full BAliBASE 3 (v1.15.0), 0.8591 / 0.7488 on HOMSTRAD (v1.15.0), and 0.7894 / 0.6579 on ehf5000 (+5.29 pp over FAMSA2, v1.15.0).
- **Unified Gamma-4 ML phylogenies at every size:** One search covers all N >= 3 with zero size caps, lifting 30 small/medium alignments +67.4 LL in 2.68x less time, 15/15 large alignments (4k–10k) +689 to +139,037 LL, and lifting SILVA 20,000 +115,781 LL at 1.94x lower RAM (1.77 vs. 3.44 GB).
- **Bootstrap-calibrated distant-rival supports:** Across 16 full 100-replicate bootstraps, false high-confidence splits (< 70% bootstrap) drop 99.3% (144 to 1; < 50% drops 85 to 0) and MAE drops 2.66x (0.1905 to 0.0717) while >= 90% recall rises (1,942 to 1,985).
- **Whole-genome precision, calibrated homology & canonical missing data:** Length-scaled branch floor keeps exact 1 - exp(-k) supports on 10–24 Mb genomes; 0 false splits on all homogeneous nulls up to 10k DNA & 4k protein; PR #14 missing-code clamping and PR #16 minus-strand RNA U preservation.
- **Direct 3Di input, incremental `--add`, and exact invariance:** accepts Foldseek 3Di strings via `struct_3di`, adds sequences onto frozen MSAs, and stays exact under column shuffles, DNA/coding reverse complement, and portable CPU BLAS kernels (Haswell == Sandybridge; SkylakeX AVX-512 can differ on rare edge families).


## Known issues

- **Structureless-noise runtime & 4k-protein RAM:** Historically (v1.10.0), unified Gamma-4 ML search with 64-rival supports ran longer on pure random sequences (10k random DNA 55.6 to 579.5 s; 4k random protein 86.4 to 1,265.1 s) and uses +0.01–0.23 GB more RAM on 4,000-taxon proteins (while cutting SILVA 5k–10k RAM 1.46–2.50x).
- **Single-composition model & short-alignment limits:** Two-composition stars break single-composition GTR assumptions (20/1,940 false splits at 0.95 vs. 21 in v1.9.0). Single-column alignments cannot vary under resampling; very short alignments (< 10 columns) need caution.
- **Deterministic trees, native builds & optional models:** Default Gamma-4 ML search and cubic-Weyl fixed-length multinomial Rosenblatt branch supports are fully deterministic and seed-free (`0/56` split flips across 5 seeds on `dna_59`; `0` flips across 7 seeds on 60-taxon DNA; `CLADON_SUPPORT_SEED` is no longer needed for default trees). `--c20` and `--indel` keep the legacy engine; the initial DNA GTR rate-guess in `build_reversible_dna_gtr` steps `max(1, N // 16)` tips before full-data ML optimization; native builds (`CLADON_NATIVE=1`, `cladon build-native`) disable FP contraction (`-ffp-contract=off`), so default trees match portable builds exactly on the same OS and math library.
- **v1.19.0 100k-tip ML phylogenetics, RNA Helix-CTMC ncRNA alignment, `.pbx` ingestion & calibration fixes (matched vs. v1.17.0):** Shared-frontier 5-branch NNI support loops, single-traversal parsimony/search arenas, early parsed-sequence release, and common-host `gridDim.y <= 65,535` + release-before-alloc CUDA `Buffer::reserve` accelerate 50k–100k-tip ML phylogenetics **5.89–13.58x** on 16-vCPU CPU at up to **4.15x** lower RAM (`yule_50k_prot_600` 2541.5 to 187.2 s, 3904.6 to 1611.1 MB; `yule_100k_prot_1200` 2450.3 to 416.1 s, 15427.2 to 3720.6 MB; `yule_100k_dna` 2211.3 to 186.9 s; `SILVA 5,000` CPU 62.5 to 42.1 s / 357.0 to 263.0 MB; `SILVA 10,000` 1x L4 74.4 to 62.3 s / 602.5 to 517.4 MB) with bit-exact log-likelihoods and 6/6 bare-driver L4 `CPU == CUDA` parity up to 100,000 tips (zero PyTorch, zero `nvcc`, zero `.fatbin` changes). For `alphabet="rna"`, a 16-state `RnaHelixCTMC` covariance-model engine (0.25/nt overflow-safe McCaskill folding + symmetric outer/inner helix stacks) lifts `Rfam ncRNA` (20) to **0.8959 / 0.6999** (+1.54 pp TC), `Rfam69` (64) to **0.8569 / 0.2874** (+1.41 / +3.76 pp, ColExp 1.7375 to 1.1674), and `Rfam Large N >= 700` (19) to **0.8815 / 0.2635** (+1.27 / +4.45 pp, ColExp 1.7499 to 1.1149) while trading RNA wall time and memory for base-pair folding (100% bit-exact protein & DNA MSA parity vs. v1.17.0; **0/180** prepared L4 nulls; 0/145 star-tree FP95). Adds zero-dependency `.pbx` ingestion (`cladon tree data.pbx`, `--pbx-group-by`, `--pbx-filter`, HTTP Range URLs) and fixes `--indel` single-evaluation + separate sequence/indel RELL resampling, unconditional 5-branch NNI supports, `detect_coding_orf` short-fragment & dinucleotide-Markov contrast, `add_to_alignment` single occupancy prior + canonical reference order, and actionable `device="cuda"` diagnostics.
- **v1.17.0 zero-PyTorch / zero-`nvcc` native NVIDIA GPU acceleration (matched 1x L4 GPU vs. v1.16.0 PyTorch 2.6 + CPU MSA):** Precompiled 8-architecture (`sm_80..sm_120 + compute_120`) CUDA Driver fatbins (`cladon_esm35_cuda.fatbin`, `cladon_msa_cuda.fatbin`, `cladon_phylo_cuda.fatbin`, loaded lazily via `dlopen("libcuda.so.1")` with zero PyTorch, `cuBLAS`, `libcudart`, or `nvcc` dependencies) accelerate `CladonESM35`, Unified Recursive MSA, and bit-exact `TreeEngine<S>` ML phylogenetics out of the box in one 70.9 MiB Linux wheel. Cold start drops **11.85x** (4.575 to 0.386 s; 3,968.2 to 531.6 MB combined Host+VRAM, **7.46x** lower), `extHomFam 1000` (121) speeds up **4.18x** (2,127.25 to 508.75 s, +0.09/+0.06 pp SP/TC, 6,130.7 to 1,889.5 MB combined), `Balifam 1000` (56) **4.44x** (1,079.74 to 243.06 s, 6,020.7 to 1,942.5 MB), `Balifam 100` (59) **2.93x** (343.38 to 117.20 s, 5,352.6 to 998.2 MB), `extHomFam 100` (121) **2.80x** (694.33 to 247.95 s, 5,434.2 to 949.4 MB), `BAliBASE 3 RV11 + 5 large multi-domain BBs` (43) **2.90x** (510.59 to 176.28 s, 5,916.0 to 1,150.0 MB, exact TC 0.5597), `Mattbench superfamily` (225) **1.37x** (224.64 to 163.93 s, 4,493.1 to 820.2 MB), and `Mattbench twilight` (34) **1.27x** (19.48 to 15.31 s, 4,007.0 to 739.5 MB).
- **v1.17.0 GPU null calibration, bare-driver ML trees & CPU parity:** On 1x L4 GPU, `N = 8,121` (L = 129) aligns in 22.67 s at 2,132.0 MB combined (exact 129 == 129 columns, 0.0 permutation drift, 0/6 GPU MSA null guards at 1.000x column expansion), GPU negative controls hold **0/100** `unrelated_cath_100`, **0/60** `shuffled_60`, **0/20** `tandem_20`, and **1/40** `gpu_iid40` (total 1/220 = 0.45%, 5.27x lower combined RAM), and bare-driver `TreeEngine<S>` GPU matches same-host 8-thread CPU bit-for-bit on `dna_404` (**3.09x**), `dna_500` (**2.06x**), and `prot_64x800` (**1.75x**). On CPU (`device="cpu"`), CUDA libraries are never loaded (`0` VRAM allocated) and accuracy matches v1.16.0 to 6 decimal places (`9` tracked open constants unchanged: 9 MSA, 0 phylogeny).
- **v1.16.0 unified scale-free recursive MSA (matched 1x L4 GPU vs. v1.15.0, default `Cladon().align()`):** Deletes the 2,326-line legacy Plan-7 kernel and replaces it with one unified recursive solver (`13` to `9` tracked open constants: 9 MSA, 0 phylogeny). On matched 1x L4 GPU, `extHomFam 100` (121 families) improves +2.62 pp SP / +3.64 pp TC (0.7986 / 0.6488 to 0.8249 / 0.6852) at **1.99x** speed (1,354.4 to 681.8 s, -482 MB combined Host+VRAM alloc / -262 MB reserved), `Balifam 100` (59 families) gains +0.94 / +3.55 pp (0.9002 / 0.6500 to 0.9096 / 0.6855) at **2.75x** speed (912.3 to 331.7 s, -797 MB alloc / -932 MB reserved), `extHomFam 1000` (121 families) gains +1.48 / +2.00 pp (0.7964 / 0.6487 to 0.8112 / 0.6687, -155 MB combined reserved, trading 1,375.2 to 2,078.4 s / 0.66x wall), `Balifam 1000` (56 families) holds 0.8992 / 0.6604 (-215 MB combined reserved, 645.1 to 1,046.1 s / 0.62x GPU wall), and multi-domain `BB40002` jumps +42.11 pp TC (0.5263 to 0.9474). Small-N structural suites trade small accuracy shifts for lower memory and simpler unified code (`BAliBASE 3 RV11` 38 families 0.8017 / 0.5846 to 0.7886 / 0.5613, **1.15x** faster; `Mattbench superfamily` 225 families 0.7013 / 0.4643 to 0.6946 / 0.4592, -339 MB combined reserved, 0.89x; `Mattbench twilight` 34 families 0.4082 / 0.2832 to 0.4068 / 0.2800, homology recall rising 7/34 to **9/34** via exhaustive `S_6` at K = 1, 6.82 to 16.14 s GPU wall).
- **v1.16.0 zero-PyTorch native C++20 `CladonESM35` CPU encoder (matched 16-vCPU CPU vs. v1.15.0 PyTorch-CPU):** Runs the bundled 33.5M-parameter `CladonESM35` weights directly in C++20 (AVX-512 / AVX2+F16C+FMA / portable scalar) with universal FP16-to-FP32 default (`0/10` cross-ISA call flips, `0.0000` max |dz| across Scalar == AVX2 == AVX-512) and zero PyTorch import. On matched 16-vCPU CPU, `Balifam 100` runs **2.33x** faster (599.9 to 257.0 s) at **1.72x** lower Host RAM (1,626.7 to 947.6 MB, +0.88 / +3.28 pp SP/TC), `Balifam 1000` runs **1.70x** faster (1,663.6 to 976.4 s, -150 MB Host RAM), `Mattbench twilight` (34 families, exhaustive `S_6` at K = 1) runs **1.57x** faster (9.05 to 5.76 s) at **2.35x** lower Host RAM (431.7 to 184.0 MB) while lifting homology recall 7/34 to **9/34**, `BAliBASE 3 RV11` (38 families) runs **1.31x** faster (45.82 to 35.00 s), `N = 4,000` proteins (L = 170) align **2.37x** faster (118.64 to 50.11 s, -219 MB Host RAM), `Rfam ncRNA` (20 families) gains +0.10 / +1.24 pp at **1.78x** speed (5.05 to 2.83 s), and IID `prot_N256` (`cpp_lite`) drops from 39.64 s / 4,064.2 MB / 47.59x column expansion to **1.16 s / 178.0 MB / 1.00x** (**34.26x** faster, **22.84x** lower RAM; 117.2 MB at 4 threads). Homologous `dna_N280`/`N1000`/`N4000` trade 1.41–2.00 s to 1.66–8.22 s (-3 to -6 MB RAM) under the unified recursive path.
- **v1.16.0 null calibration & column-expansion hygiene:** Prepared negative controls hold **0/100** `unrelated_cath_100`, **0/60** `shuffled_60`, and **0/20** `tandem_20` on both zero-PyTorch CPU and 1x L4 GPU (`max_col_exp <= 1.49`), while IID stress holds **1/50** on CPU (`0/10` `prot_N1024`, `0/10` `dna_N1024`; total 1/230 = 0.43% CPU) and **3/40** on GPU (`0/10` `prot_N1024`; total 3/220 = 1.36% GPU) with exact **1.000x** `max_col_exp` across all 90 IID matrices and 0/145 star-tree FP95.
- **v1.15.0 CPU phylogeny acceleration & seed-free supports (matched 8-core CPU vs. v1.14.1):** Native column-multiplicity compression, continuous-arm `TreeEngine<S>` with phase-overlaid arenas, and deterministic cubic-Weyl fixed-length Rosenblatt supports (retiring `MAX_PLACES = 64` -> **0 open phylogeny cliffs**) speed up `sim_1000taxa` (protein) **5.27x** (13.32 to 2.53 s, 151.7 to 124.8 MB RSS, -17.7% RAM, 0 FP95), `alisim_open` (44 trees) **2.47x** (93.22 to 37.79 s, 286.0 to 168.3 MB max RSS, -41.2% RAM, nRF 0.06757 to 0.06730, +6 TP95, 0 FP95), `stamatak_open` (12 empirical trees) **1.59x** overall (1,182.15 to 742.38 s, +50.53 mean LL, 949.9 to 788.3 MB max RSS; `dna_354` **4.12x**, `dna_500` **3.78x**, `dna_404` **3.31x** [-46.6% RAM, +5.78 LL], `dna_994` **3.15x** [-45.5% RAM], `prot_140` **2.60x**, `dna_150` **2.52x**, `dna_218` **2.46x** [+10.02 LL], `dna_128` **2.40x**, `dna_125` **2.37x**, `dna_59` **1.94x**, `dna_101` **1.76x** [+23.04 LL], `prot_94` **1.53x** [+567.39 LL]), `phylo_dev` (100 trees) **1.29–1.74x** (+3 net TP95, 0 FP95), and `star_tree` (20 nulls) **1.25x** (0 FP95), with 0/9,884 FP95 across 12 random matrices up to N = 4,000.
- **v1.15.0 CUDA GPU phylogeny (matched 1x L4 vs. v1.13.0/v1.14.1 1x L4):** At 100% `CPU == CUDA` bit-exactness across all 8 empirical and scaling trees and all 11 CUDA tests, `silva_10000` speeds up **1.37x** (103.3 to 75.17 s, 607.3 MB host RAM vs. 969 MB in v1.13.0/v1.14.1; GPU VRAM not separately re-logged; compared against v1.13.0/v1.14.1's identical-phylogeny 1x L4 times), `silva_5000` **1.46x** (41.9 to 28.72 s, 450.8 MB host RAM), `ATP-synt_3000` **1.16x** (40.1 to 34.70 s, 444.8 MB host RAM), and `dna_404` **1.06x** (7.8 to 7.36 s, 363.4 MB host RAM).
- **v1.15.0 unified `S_6^K` product-group homology calibration (default `Cladon().align()`):** Replaces the legacy `k < 4` / `k >= 4` / `> 4M` paths with one orientation-preserving finite-group `S_6^K` test (zero re-encoding, 1D degree-3 Legendre `q3`/`qp` detrending, and zero-frameshift phase-matched domain-seam resets). Cuts `CladonESM35` prepared negative-control false positives to **0/100** on `unrelated_cath_100` (down from 4/100 in the v1.11.0–v1.14.1 identical-homology-engine baseline), **0/60** on `shuffled_60`, **0/20** on `tandem_20` (down from 14/20 in v1.11.0–v1.14.1), and **0/10** on IID `prot_N1024` & `prot_N64` (3/40 across `N = 64, 256, 512, 1024`; total 3/220 = 1.36% at nominal alpha = 1.0%) while lifting `BAliBASE 3 RV11` homology detection **30/38 to 36/38** at exact 0.0000 SP/TC/ColExp parity (85.73 to 86.74 s on 1x L4; `Mattbench twilight` 2.30 to 5.35 s, `rfam_ncrna` 5.31 to 8.56 s, and homologous `dna_N280`/`N1000`/`N4000` 0.95–1.73 to 1.86–2.64 s trade +1–3 s for exact finite-group calibration).
- **v1.14.1 MSA speed kernels & RAM tradeoffs (default `Cladon().align()`, `run_null_calibration=True`):** Runtime-dispatched row-scaled SIMD Pair-HMM forward tables (`L1 * L2 <= 2.5M`), register-blocked zero-FMA AVX2 GEMM, factored profile GEMM, packed `uint16_t` Viterbi traceback, 2-row MEA DP, and incremental expected-accuracy scoring speed up `rfam_ncrna` (20 families, CPU) **3.33x** (12.75 to 3.83 s, exact 0.0000 SP/TC/ColExp, +9.7 MB RSS), `rfam69` **2.29x** (251.38 to 109.78 s, +0.19 pp TC / -0.05 pp SP, +77.2 MB RSS), `Mattbench twilight` (`CladonESM35`, L4) **1.55x** (6.37 to 4.11 s, exact 0.0000 SP/TC/ColExp, -2.0 MB RSS), `BAliBASE 3 RV11` (`cpp_lite`, CPU) **1.54x** (59.07 to 38.28 s, +0.004 pp SP, +35.4 MB RSS), `Balifam 100` **1.26x** (1,023.46 to 811.30 s, -0.005 pp SP, +26.1 MB RSS), `Balifam 1000` **1.15x** (680.58 to 592.41 s, +0.001 pp SP, +33.8 MB RSS), IID `prot_N256` (`cpp_lite`) **1.64x** (13.99 to 8.51 s, 701.1 to 698.0 MB RSS; 595.6 MB at 4 threads), and homologous `dna_N280`/`N1000`/`N4000` **1.87–2.48x** (+2.6–3.8 MB RSS) (while small-N `BAliBASE 3 RV11` on `CladonESM35` L4 stays nearly flat at 55.23 to 57.32 s / 0.96x, -0.005 pp SP, +49.8 MB RSS, dominated by PyTorch GPU encoding and the 119-permutation small-N homology test).
- **Optional CUDA tree acceleration, host RAM & v1.13.0 CPU parity:** CUDA tree acceleration requires Linux with `nvcc` and a C++20 compiler (`g++` >= 11) to build the optional GPU library (`cladon build-native --cuda-tree`, re-run after package upgrades); the default PyPI wheel carries zero CUDA runtime dependency. On small-to-medium trees (59–4,000 tips, empirical alignments and gap-trimmed scaling fixtures), CUDA context initialization adds +0.08–0.25 GB host RAM vs. v1.12.0 CPU (+0.08–0.22 GB vs. v1.13.0 CPU; +0.06 GB on `silva_5000`; 0.22–1.38 GiB VRAM), whereas large gap-trimmed scaling fixtures (`silva_10000`, `silva_20000`) use 8.8–18.8% less host RAM than v1.12.0 CPU (at 1.39–2.45 GiB VRAM). Under `device="auto"`, trees with N * M < 16,384 stay on CPU with zero slowdown or extra host RAM. Unifying CPU and CUDA masked/gap-tip row sums in sequential binary32 guarantees exact v1.13.0 CPU == CUDA bit-identity while introducing a ~1e-7 rounding shift vs. v1.12.0 (<= 1.6e-7 LL on `dna_59`, `dna_150`, `prot_140`, `aabp_4000`, `ace_4000`; symmetric borderline SPR tie-breaks on large trees: `ATP-synt_3000` -4.28 LL, `silva_10000` -0.60 LL, `dna_404` +0.57 LL, `silva_5000` +0.93 LL, `silva_20000` +3.43 LL; net +0.04 LL across 10 trees). On pure 8-core CPU vs. v1.12.0, `ATP-synt_1000` (1.27x, -9 MB RSS), `ATP-synt_3000` (1.17x, -52 MB), `silva_10000` (1.12x, +3 MB), `silva_5000` (1.05x, -24 MB), and `dna_404` (1.04x, +21 MB RSS from float32 resampling panels vs. compact integer counts) speed up while `ace_4000` (1.00x, -33 MB), `prot_140` (0.99x), `dna_150` (0.98x), and `aabp_4000` (0.90x single-run, -8 MB) stay flat or vary within single-run noise.
- **Null-star policy, MSA limits & open constants:** `align_and_tree()` returns `collapsed_null_star` when `homologous is False` (`infer_tree()` bypasses it). Proteins, 3Di, and RNA are directional. 7/56 `Balifam 1000` and 31/139 `extHomFam` trail FAMSA2 > 2 pp SP; against v1.10.0, 6 large families drop > 5 pp (`LRR` -14.6, `EFTU_2` -13.2, `PF13393` -9.1, `PF13378` -7.1, `transketolase_C` -6.2, `AAA` -5.4) while 60 gain > 5 pp; on large-N RNA two families drop > 5 pp (`RF00005` -6.2, `RF02913` -7.5), and on 15%-carrier tests `CBS` (-15.6) and `cyt5` (-7.9 `cpp_lite` / -9.9 `CladonESM35`) drop while overall carrier means rise +3.1 to +7.0 pp. Against v1.11.0, `ehf1000-dev` moves -0.20 pp SP (`0.8171 -> 0.8151`, remaining +6.66 pp above FAMSA2), while across all 195 large families default-encoder mean SP is essentially unchanged overall (+0.10 pp; `ehf5000` +1.29 pp, `ehf10000` +1.51 pp, `balifam1000` +0.19 pp; 8/195 families drop > 5 pp — worst `helicase_NC` -21.1, `aadh` -9.3, `fkbp` -9.1, `C2` -7.7, `Ald_Xan_dh_1` -7.5 — alongside 9 gaining > 5 pp), and the `cpp_lite` fallback encoder gains +2.17 pp on full `BAliBASE 3`, +1.63 pp on `Mattbench`, and +0.68 pp on `Balifam 100` (default `CladonESM35` improves on full `BAliBASE 3` 0.9107 -> 0.9113, `HOMSTRAD` 0.8588 -> 0.8591, and `Balifam 100` 0.8999 -> 0.9003). Default-encoder protein sets above ~2,000 residues (`> 4M` pairwise cells) are accelerated 1.30–1.89x in v1.13.0 via per-pair tiled Jacobi-Sinkhorn dual caching (45.3 -> 34.2 s on simulated 8 x 2,100-aa homologs; 33.9 -> 17.9 s on 2 x 5,000-aa uncalibrated pairs, bit-exact at equal RAM), while Jacobi-Sinkhorn EBA introduced in v1.12.0 adds ~3% runtime on large protein sets and ~7% on large RNA sets alongside its accuracy gains; AT-rich (95% AT, N = 1,000) random DNA widens 1.40x -> 1.72x with 0 false calls under the universal 1-nat drift time. Nine open internal constants are tracked (`_W_EMB = 2.0`, `0.5 * t_near`, and `0.02f` Taylor-2 retired in v1.12.0; `MAX_PLACES = 64` retired in v1.15.0 -> 0 open phylogeny cliffs; 8 legacy Plan-7 and progressive MSA cliffs retired in v1.16.0 while 4 unified recursive MSA constants are newly tracked -> 9 MSA, 0 phylogeny).
- **High-prevalence long insertions:** When many sequences in a large alignment carry a multi-kilobase insertion (e.g., 64 or 128 of 270 genomes carrying a 6.2-kb insertion), the homology-cubed backbone favors long carriers and peak RAM rises from 7.9 to 12.6 GB (64 carriers) and 7.3 to 17.4 GB (128 carriers); across 264 real protein and RNA families, the median peak-RAM ratio is 1.00 (max 2.00 on RF03087).

## Install and quick start

```bash
pip install cladon          # full native C++20 CPU + native 8-arch NVIDIA GPU (CladonESM35, MSA & ML trees; zero PyTorch, zero nvcc!)
# Optional fallback: pip install "cladon[plm]" for PyTorch CladonESM35 fallback on older pre-Ampere GPUs
# Optional: cladon build-native   # rebuild native C++ library with -march=native for this CPU
```

```python
from cladon import align, add_to_alignment, infer_tree, align_and_tree

# Joint structure-aware MSA + ML phylogenetic tree (protein, DNA, RNA, or auto-detected coding)
msa, tree = align_and_tree("family.fasta")
print(f"Homologous: {msa.homologous} (z={msa.homology_z:.2f}, p={msa.homology_p:.2e})")
msa.to_fasta("aligned.fasta")

# Optional direct 3Di structures or incremental alignment
msa_3di = align("family.fasta", struct_3di="family_3di.fasta")
expanded = add_to_alignment(msa, "new_seqs.fasta")

# Tree inference from an existing alignment
tree = infer_tree("aligned.fasta")
```

```bash
cladon align family.fasta -o aligned.fasta [--alphabet auto|protein|dna|rna|codon] [--struct-3di 3di.fasta]
cladon add aligned.fasta new_seqs.fasta -o combined.fasta
cladon tree aligned.fasta -o tree.nwk [--device auto|cpu|cuda] [--c20] [--collapse-polytomies] [--indel]
cladon tree atlas.pbx -o clusters.nwk [--pbx-group-by cluster]   # zero-dependency PBX v1 ingestion (path or HTTP(S) URL)
cladon align genes.fasta --pbx-filter atlas.pbx -o aligned.fasta  # restrict FASTA to genes expressed in a .pbx file
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
```

CPU only is fine: weights ship in the package, and the optional encoder module and PyTorch are imported lazily only when `CladonESM35` runs, keeping DNA, RNA, tree, and `cpp_lite` processes free of PyTorch.

## What's new in v1.12.0

- **1-step symmetric Jacobi Log-Sinkhorn EBA & local 3-mer Shannon EVT channel weighting (`_W_EMB = 2.0` retired):** Replaces fixed `w_emb = 2.0` with a local per-pair centered 3-mer diagonal extreme-value Shannon capacity weight `w_emb* = ln(1 + sum_er/d1 + sum_ec/d2)` over bit-exact transpose-symmetric Jacobi Log-Sinkhorn EBA matrices (with exact 64-row-tiled `O(M2)`-RAM parity above 4M cells and inside Myers-Miller above 32M cells). Lifts the pure-CPU `cpp_lite` fallback encoder across all small/medium protein suites (`BAliBASE 3` 386: +2.17 pp SP / +4.35 pp TC at ~4% less wall time, `Mattbench 34`: +1.63 / +0.96 pp ~1.6x faster, `Balifam 100`: +0.68 / +0.11 pp at equal speed under balanced order), keeps default `CladonESM35` essentially unchanged overall across all 195 large families (+0.10 pp; `ehf5000` +1.29 / +0.88 pp, `ehf10000` +1.51 / +0.83 pp, `balifam1000` +0.19 / +0.62 pp) while lifting `Mattbench 34` (+0.77 / +0.94 pp), full `BAliBASE 3` (`0.9107 -> 0.9113`), `HOMSTRAD` (`0.8588 -> 0.8591`), and `Balifam 100` (`0.8999 -> 0.9003`), and tightens `CladonESM35` random null widths at N = 32 (1.656 to 1.053x), N = 1,000 (1.422 to 1.294x), and N = 4,000 (2.800 to 1.329x) in 1.34–1.54x less time with 0 false calls.
- **Two additional open constants retired, two newly tracked (15 - 3 + 2 = 14 open constants):** Replaces `(A_dim == 4) ? (0.5 * t_near) : t_near` in Plan-7 with universal 1-nat Karlin-Altschul null-drift inversion `D_KL(pi x pi || P_t) = 1.0` across all alphabets, and replaces the `0.02f` Taylor-2 short-branch crossover in `RatioEngine::flow` with the derived IEEE-754 binary32 3rd-order Lagrange remainder bound `(6 * eps_f32)^(1/3) = 0.0089431f`; tracks the 3-residue diagonal window (`diag_k = 3`) and `1.0`-nat KL drift target honestly.
- **Zero-RAM pure-CPU acceleration & exact dense/linear parity:** Adds runtime-dispatched AVX2/AVX-512 register-blocked `cladon_encoder.hpp` (3.0–3.9x faster pure-CPU `cpp_lite` encoding, 0-bit diff, 0 FMA), zero-RAM `RatioEngine` leaf eigen-projections + quartet leaf pick + fused `multiply2` (1.0–1.24x faster pure-CPU phylogenies across 140–1,000 taxa), and original-orientation Step-2 acceptance inside Myers-Miller (18/18 bit-exact dense vs. linear protein parity).

### v1.12.0 vs. v1.11.0 Paired Release Benchmarks

| Benchmark (paired) | v1.11.0 | v1.12.0 |
|---|---:|---:|
| BAliBASE 3 (386, `cpp_lite`) SP / TC | 0.8552 / 0.5316 | 0.8769 / 0.5751 |
| Balifam 100 (59, `cpp_lite`) SP / TC | 0.8487 / 0.5713 | 0.8555 / 0.5724 |
| Mattbench 34 (`cpp_lite`) SP / TC | 0.3082 / 0.1868 | 0.3245 / 0.1964 |
| Mattbench 34 (`CladonESM35`) SP / TC | 0.4005 / 0.2738 | 0.4082 / 0.2832 |
| BAliBASE 3 RV11 (38, `CladonESM35`) SP / TC | 0.8018 / 0.5804 | 0.8017 / 0.5846 |
| extHomFam 1000-dev (66) SP / TC | 0.8171 / 0.6783 | 0.8151 / 0.6742 |
| Balifam 1000 (56) SP / TC | 0.8969 / 0.6574 | 0.8988 / 0.6636 |
| extHomFam 1000-conf (55) SP / TC | 0.7768 / 0.6220 | 0.7763 / 0.6212 |
| Combined 1,000-seq (177) SP / TC | 0.8298 / 0.6542 | 0.8295 / 0.6544 |
| extHomFam 5000 (12) SP / TC | 0.7765 / 0.6491 | 0.7894 / 0.6579 |
| extHomFam 10000 (6) SP / TC | 0.7283 / 0.5892 | 0.7434 / 0.5975 |
| Large-N Rfam 69 ncRNA SP / TC | 0.8350 / 0.2538 | 0.8349 / 0.2511 |
| Random ESM35 32 false calls / width | 0 / 1.656 | 0 / 1.053 |
| Random ESM35 1,000 false calls / width | 0 / 1.422 | 0 / 1.294 |
| Random ESM35 4,000 false calls / width | 0 / 2.800 | 0 / 1.329 |

## What's new in v1.10.0

- **One unified Gamma-4 ML search for all N >= 3:** Removes size caps and legacy fallbacks for default DNA/protein trees, gaining +67.4 mean LL in 2.68x less time across 30 small/medium alignments, +689 to +139,037 LL across 15/15 large (4k–10k) alignments, and lifting SILVA 20,000 +115,781 LL at 1.94x lower RAM (3.44 to 1.77 GB; 1,558 s).
- **Bootstrap-calibrated distant-rival supports:** Derived `sqrt(2 ln 1112)` rival screening (capped at 64/subtree) cuts `< 70%` bootstrap errors 144 to 1 (`< 50%` 85 to 0) across 16 full bootstraps while lifting `>= 90%` recall (1,942 to 1,985) and cutting `sim_10000` nRF from 0.08543 to 0.07792 (+817 true splits, 0 false).
- **Whole-genome & numerical hardening:** Length-scaled branch floor `min(1e-7, 0.01 / M)` preserves exact `1 - exp(-k)` support at 10–24 Mb; exponent-safe/subnormal-safe ratios and small-branch Taylor-2 flow eliminate float32 overflow and cancellation (0/400 negative LG probs, 0/132 aborts across 1M–30M-site protein and 10M–100M-site DNA runs, 0.009 LL mean error on 40x1M proteins).
- **PR #16 & cleaner codebase:** Preserves `U` in auto-ORF alignments of minus-strand coding RNA (`#16`), skips unused indel prep when `--indel` is off, deletes magic `tie_gap_open = -1e-4f`, and retires the old PathML `0.5 * log(m)` cliff (10 open internal constants remaining).

## Benchmarks

Every CLADON number uses the default `Cladon().align()` / `Cladon().infer_tree()` call with zero subsampling. Comparators are sequence-only aligners (retained from v1.1.0); CLADON's protein mode uses `CladonESM35` (distilled on 29,772 UniRef/AlphaFold proteins sharing 0 exact sequences with HOMSTRAD, SABRE and OXBench, and 15/3,904 with BAliBASE 3).


### v1.10.0 vs. v1.9.0 Paired Release Benchmarks

| Benchmark (paired) | v1.9.0 | v1.10.0 |
|---|---:|---:|
| Bootstrap 16x100 false >= 0.95 (< 70% BS) | 144 | 1 |
| Bootstrap 16x100 false >= 0.95 (< 50% BS) | 85 | 0 |
| Bootstrap 16x100 recall (>= 90% BS) | 1942 | 1985 |
| Bootstrap 16x100 MAE vs. 100-rep BS | 0.1905 | 0.0717 |
| SILVA 10,000 IQ-TREE 3 ML LL | -1425286.1 | -1377582.9 |
| SILVA 10,000 peak RAM (GB) | 1.753 | 1.045 |
| SILVA 20,000 IQ-TREE 3 ML LL | -2430838.6 | -2315057.3 |
| SILVA 20,000 peak RAM (GB) | 3.443 | 1.773 |
| Simulated 10,000-taxon tree nRF | 0.08543 | 0.07792 |
| Simulated 1,000-taxon tree nRF | 0.08927 | 0.08325 |
| BAliBASE 3 RV11 (38) SP / TC | 0.8018 / 0.5804 | 0.8018 / 0.5804 |
| HOMSTRAD (402) SP / TC | 0.8588 / 0.7480 | 0.8588 / 0.7480 |
| OXBench (395) SP / TC | 0.9340 / 0.8653 | 0.9340 / 0.8653 |
| SABRE (423) SP / TC | 0.7494 / 0.5764 | 0.7494 / 0.5764 |
| Mattbench twilight (34) SP / TC | 0.4005 / 0.2738 | 0.4005 / 0.2738 |
| Mattbench superfamily (225) SP / TC | 0.6966 / 0.4604 | 0.6966 / 0.4604 |
| Balifam 100 (59) SP / TC | 0.9000 / 0.6524 | 0.9000 / 0.6524 |
| Balifam 1000 (56) SP / TC | 0.8980 / 0.6597 | 0.8986 / 0.6607 |
| Rfam 20 ncRNA SP / TC | 0.8938 / 0.6721 | 0.8938 / 0.6721 |
| Null DNA 10,000 false splits (>= 0.95) | 6 | 0 |
| Null protein 4,000 false splits (>= 0.95) | 0 | 0 |
| Null DNA 32x200,000 false splits (>= 0.95) | 0 | 0 |

### Independent Open Benchmark (measured on v1.2.3, Audited)

On 5 independent MSA suites (394 families), 8 simulated tree regimes, and 11 real Stamatakis empirical alignments (10 unique matrices, as `dna_125`/`dna_128` share a base matrix; exact fixed-topology ML log-likelihood via `IQ-TREE 3.1.4 -te`), measured on `cladon==1.2.3` (1× H100 GPU for protein MSA `cladon[plm]`; C++20/OpenMP CLI for Rfam ncRNA and trees; `v1.2.4` leaves all 394 open MSA families [max `L1 * L2` = 854,582 < 4,000,000] and all trees bit-identical):

| Comparison (v1.2.3) | Paired N | W / T / L | CLADON 1.2.3 | Incumbent | Mean Delta |
|---|---:|---:|---:|---:|---:|
| Open MSA (5 suites) SP vs. MAFFT | 5 | 4/0/1 | 0.7371 | 0.6727 | +0.0643 |
| Open MSA (5 suites, matched-46 Balifam 1000) SP vs. MUSCLE 5.3 | 5 | 4/0/1 | — | — | +0.0428 |
| Protein MSA (4 suites) SP vs. FAMSA 2.4.1 | 4 | 3/0/1 | 0.6975 | 0.6124 | +0.0851 |
| Protein MSA (4 suites) Column expansion vs. FAMSA 2.4.1 | 4 | 0/2/2 | 3.79× | 1.61× | +2.18× |
| Simulated trees (8 regimes) nRF vs. FastTree 2.2.0 | 8 | 3/3/2 | 0.0690 | 0.0919 | −0.0229 |
| Simulated trees (6 regimes) nRF vs. IQ-TREE 3.1.4 `-fast` | 6 | 2/1/3 | 0.0707 | 0.0571 | +0.0136 |
| Empirical phylogenies (10 unique matrices) ML LL vs. FastTree 2.2.0 | 10 | 3/0/7 | — | — | −611.0 LL (med −65.0) |
| Empirical phylogenies (9 unique matrices) ML LL vs. IQ-TREE 3.1.4 `-fast` | 9 | 1/0/8 | — | — | −628.8 LL (med −90.6) |
| Empirical phylogenies (5 unique matrices) ML LL vs. RAxML-NG 2.0.4 | 5 | 0/1/4 | — | — | −63.6 LL (med −45.9) |

- **MSA wins (`v1.2.3`):** Ahead on 4 of 5 suites vs. MAFFT and MUSCLE 5.3 (and 3 of 4 protein suites vs. FAMSA 2.4.1): `Mattbench twilight` (SP 0.4010 vs. MUSCLE5 0.2305, +17.05 pp), `superfamily` (0.6962 vs. 0.5898, +10.64 pp), `Balifam 100` (vs. MUSCLE5 `-super5`: 27W/12T/20L, mean +0.0132), and `Rfam ncRNA` (11W/5T/4L, mean +0.0096).
- **MSA losses (`v1.2.3`):** Behind on the 1,000-sequence Pfam suite (`Balifam 1000`, 56 families): trails FAMSA 2.4.1 (20W/4T/32L, mean SP −0.0510, TC −0.0811) and MUSCLE 5.3 `-super5` on 46 completed families (11W/6T/29L, mean SP −0.0858, 95% CI −0.1417 to −0.0375), with 11.252× column expansion vs. ClustalO 2.477× and FAMSA2 3.155×.
- **Empirical tree losses (`v1.2.3`, bit-identical in `v1.2.4`):** Trails IQ-TREE 3.1.4 `-fast` on 8 of 9 unique matrices (9/10 incl. shared matrix), FastTree 2.2.0 on 7 of 10 (7/11), and RAxML-NG 2.0.4 on 4 of 5 (4/6). Largest deficits: `dna_404` (−4,862.9 LL vs. IQ-TREE3, −3,966.6 vs. FastTree2), `dna_994` (−2,136.4 vs. FastTree2), `dna_500` (−208.0 vs. IQ-TREE3), and `prot_140` (−45.9 vs. RAxML-NG). On simulated trees, leads `deep128_prot_indel` (0.0608 vs. RAxML-NG 0.0720, IQ-TREE3 0.0816) and ties FastTree2 on `scale_2000t_prot` (0.0546 vs. 0.0566), while trailing IQ-TREE3 on `lba4_felsenstein` (0.10 vs. 0.00) and `scale_500t_prot/dna` (0.0583/0.0805 vs. 0.0443/0.0664).
- **Homology-gate nulls (`v1.2.3`):** 0/60 (0.0%) on shuffled protein/DNA nulls (N = 2, 16, 40), 0/20 on distinct-motif 15%-mutated tandem repeats, N = 1,024 random proteins passes (`homologous=False`, p = 0.135), and 4/100 on natural unrelated CATH folds (0/20 at N = 2/8/16; 2/20 at N = 40 and 64).


### Independent Sealed Evaluation (v1.8.0 vs. v1.7.0 and v1.6.0, second-generation suite, aggregate-only)
- **Large-N protein MSA (24 unseen families, ~1,000–2,500 sequences, paired vs. v1.7.0):** Mean SP rises from 0.7666 to **0.7855** (**+0.0189**, 95% CI [+0.0074, +0.0330], **17W / 2T / 5L** — 3.26× the open Balifam 1000 gain) and mean TC rises from 0.6108 to **0.6279** (**+0.0171**, 95% CI [+0.0013, +0.0366], **10W / 10T / 4L**), with column-width expansion moving from 2.35× to 2.52× (still tighter than FAMSA at 2.54× and MAFFT at 3.00×; ClustalO 1.99×; 0/24 non-homologous flags; mean wall 10.55 to 11.19 s).
- **3D structural protein MSA (40 unseen families) & structural ncRNA MSA (30 unseen families):** 3D structural protein holds exact 0.0000 parity at **0.8151** SP and **0.6517** TC (leading FAMSA, MAFFT, and ClustalO by at least +0.0780 SP). Structural ncRNA holds **0.8347** SP (-0.0004 vs. v1.7.0, +0.0924 vs. MAFFT) and exact **0.2579** TC, with a disclosed secondary column-width tradeoff from 1.07× to **1.14×** (+0.0769, 0W / 14T / 16L, slightly wider than MAFFT at 1.13×; queued for v1.9.0).
- **Large empirical phylogenies (10 unseen alignments, 5 DNA + 5 protein, 10/10 under 600 s):** Mean ML log-likelihood moves +32.56 LL over same-container v1.7.0 (+2,233.68 LL over v1.6.0, holding **6W / 0T / 4L** vs. FastTree 2, VeryFastTree, and IQ-TREE 3 fast; mean delta-LL remains negative vs. incumbents due to larger trees above the PathML cutoff). Mean peak VmHWM RSS drops 11% from 0.83 GB to **0.74 GB**, with an honest single-order mean wall tradeoff of 1.11× (168.71 to 187.26 s, comparing a Debian source build against the PyPI manylinux wheel).
- **Large simulated trees (3 unseen alignments, same-container):** Exact **0.0519** mean nRF parity vs. v1.7.0 (-0.0065 vs. v1.6.0, ahead of FastTree 0.0555, VeryFastTree 0.0577, and IQ-TREE 3 fast 0.0546) while running **1.11× faster** (128.96 to 116.40 s).
- **Open-tier & null verification:** Independently verified across 3,051 open MSA families (paired Balifam 1000 wall ratio 1.03×), exact 0.00 LL cross-vendor determinism on all 5/5 SILVA trees across AMD Zen 3 and Intel AVX-512 (SILVA 6,000 runs 1.35× faster at 315.8 s and 1.21 GB), 1.86–1.89× lower protein PathML null peak RAM, and 0 null regressions across all 5 null classes (0/4,057,601 Plan-7 DNA RC diffs). Nine open heuristic constants remain tracked (0 new algorithm cliffs added in v1.8.0).

### v1.19.0 vs. v1.17.0 Paired Release Benchmarks

Strictly like-for-like paired runs comparing live `v1.17.0` (`c0c3d250`) against `v1.19.0` under identical hardware and default settings (`run_null_calibration=True` for MSA). GPU rows compare matched 1x L4 containers (8 CPU threads) counting combined Host `VmHWM` + GPU VRAM; CPU rows compare matched 16-vCPU containers (`0` VRAM on CPU).

| Benchmark (hardware) | Metric | v1.17.0 | v1.19.0 |
|---|---|---:|---:|
| Yule 50k DNA tree (50k x 200 bp, 16-vCPU CPU) | Wall (s) / VmHWM (MB) | 888.8 / 1159.4 | 148.9 / 1069.3 |
| Yule 100k DNA tree (100k x 200 bp, 16-vCPU CPU) | Wall (s) / VmHWM (MB) | 2211.3 / 2147.1 | 186.9 / 2049.5 |
| Yule 50k protein tree (50k x 600 aa, 16-vCPU CPU) | Wall (s) / VmHWM (MB) | 2541.5 / 3904.6 | 187.2 / 1611.1 |
| Yule 100k protein tree (100k x 1,200 aa, 16-vCPU CPU) | Wall (s) / VmHWM (MB) | 2450.3 / 15427.2 | 416.1 / 3720.6 |
| SILVA 5,000 DNA tree (8-thread CPU) | Wall (s) / VmHWM (MB) | 62.5 / 357.0 | 42.1 / 263.0 |
| SILVA 5,000 DNA tree (1x L4 GPU) | Wall (s) / VmHWM (MB) | 29.5 / 447.3 | 27.1 / 435.2 |
| SILVA 10,000 DNA tree (1x L4 GPU) | Wall (s) / VmHWM (MB) | 74.4 / 602.5 | 62.3 / 517.4 |
| Empirical dna-404 tree (16-vCPU CPU) | Wall (s) / VmHWM (MB) | 9.92 / 111.7 | 7.64 / 118.9 |
| Empirical prot-140 tree (16-vCPU CPU) | Wall (s) / VmHWM (MB) | 1.10 / 71.2 | 0.89 / 76.7 |
| Rfam ncRNA accuracy (20, 1x L4) | SP / TC / ColExp | 0.8948 / 0.6845 / 1.0276 | 0.8959 / 0.6999 / 1.0286 |
| Rfam ncRNA speed & memory (20, 1x L4) | Wall (s) / Host+VRAM (MB) | 10.5 / 511.7 | 18.8 / 557.8 |
| Rfam69 accuracy (64, 1x L4) | SP / TC / ColExp | 0.8428 / 0.2498 / 1.7375 | 0.8569 / 0.2874 / 1.1674 |
| Rfam69 speed & memory (64, 1x L4) | Wall (s) / Host+VRAM (MB) | 454.6 / 869.4 | 706.2 / 1246.3 |
| Rfam Large N >= 700 accuracy (19, 1x L4) | SP / TC / ColExp | 0.8688 / 0.2189 / 1.7499 | 0.8815 / 0.2635 / 1.1149 |
| Rfam Large N >= 700 speed & memory (19, 1x L4) | Wall (s) / Host+VRAM (MB) | 326.9 / 549.0 | 384.8 / 592.4 |
| BAliBASE 3 RV11 parity (38, 1x L4) | SP / TC / Wall (s) | 0.7885 / 0.5613 / 46.0 | 0.7885 / 0.5613 / 45.6 |
| extHomFam 100 parity (121, 1x L4) | SP / TC / Wall (s) | 0.8248 / 0.6852 / 215.7 | 0.8248 / 0.6852 / 211.7 |
| Balifam 1000 parity (56, 1x L4) | SP / TC / Wall (s) | 0.8981 / 0.6584 / 245.2 | 0.8981 / 0.6584 / 240.3 |
| Prepared GPU nulls (180, 1x L4) | FP / Wall (s) | 0 / 132.9 | 0 / 132.4 |
| Rfam ncRNA CPU (20, 16-vCPU CPU) | SP / TC / Wall (s) | 0.8948 / 0.6845 / 4.8 | 0.8959 / 0.6999 / 9.3 |
| Rfam69 CPU (64, 16-vCPU CPU) | SP / TC / Wall (s) | 0.8428 / 0.2498 / 67.9 | 0.8569 / 0.2874 / 245.9 |
| Rfam Large CPU (19, 16-vCPU CPU) | SP / TC / Wall (s) | 0.8688 / 0.2189 / 14.9 | 0.8815 / 0.2635 / 55.2 |
| Mattbench twilight parity (34, 16-vCPU CPU) | SP / TC / Wall (s) | 0.4071 / 0.2800 / 8.8 | 0.4071 / 0.2800 / 6.9 |
| AliSim deep128 DNA parity (5, 16-vCPU CPU) | SP / TC / Wall (s) | 0.5634 / 0.2181 / 81.1 | 0.5634 / 0.2181 / 80.5 |

*Bare-driver NVIDIA L4 (zero PyTorch, zero `nvcc`, installed Linux wheel) `TreeEngine<S>` ML phylogeny parity:* 100% bit-exact identical log-likelihood and Newick vs. same-host 8-thread CPU across all 6 tested trees up to 100,000 tips: `dna_404` (-156052.544722; 16.51 s CPU, 7.38 s GPU), `dna_500` (-85756.740552; 2.9 s CPU, 1.76 s GPU), `prot_140` (-120720.460342; 1.32 s CPU, 0.96 s GPU), `silva_5000` (-768805.385189; 44.61 s CPU, 26 s GPU), `yule_65536_dna` (-1196505.738077; 186.11 s CPU, 162.42 s GPU), and `yule_100000_dna` (-1824625.427078; 357.18 s CPU, 316.25 s GPU). All 4 CPU scaling trees (`yule_50k_dna`, `yule_100k_dna`, `yule_50k_prot_600`, `yule_100k_prot_1200`) and all 3 SILVA trees preserve bit-exact log-likelihood vs. `v1.17.0`.

*Disclosed v1.19.0 tradeoffs:* On `alphabet="rna"`, the 16-state `RnaHelixCTMC` McCaskill folding and covariance-model refinement add wall time (`Rfam ncRNA` 10.5 to 18.8 s L4 / 4.8 to 9.3 s CPU; `Rfam69` 454.6 to 706.2 s L4 / 67.9 to 245.9 s CPU; `Rfam Large` 326.9 to 384.8 s L4 / 14.9 to 55.2 s CPU) and Host+VRAM (`Rfam69` 869.4 to 1246.3 MB) in exchange for the SP/TC and column-expansion gains above. Protein and DNA MSAs do not invoke `RnaHelixCTMC` and match `v1.17.0` bit-for-bit.

### v1.17.0 vs. v1.16.0 Paired Release Benchmarks

Strictly like-for-like paired runs comparing live `v1.16.0` (PyTorch 2.6 + cuBLAS GPU `CladonESM35` + CPU MSA) against `v1.17.0` (zero-PyTorch, zero-`nvcc` native CUDA Driver `CladonESM35` + Full-GPU Unified MSA + bit-exact `TreeEngine<S>`) under default `Cladon().align()` (`run_null_calibration=True`). GPU rows compare matched 1x L4 containers (8 CPU threads) counting combined Host `VmHWM` + GPU VRAM; CPU rows compare matched 16-vCPU containers (`0` VRAM on CPU).

| Benchmark (hardware, encoder) | Metric | v1.16.0 | v1.17.0 |
|---|---|---:|---:|
| GPU cold start (1x L4, CladonESM35) | Wall (s) / Host+VRAM (MB) | 4.58 / 3968.2 | 0.39 / 531.6 |
| extHomFam 1000 accuracy (121, 1x L4) | SP / TC | 0.8112 / 0.6687 | 0.8121 / 0.6693 |
| extHomFam 1000 speed & memory (121, 1x L4) | Wall (s) / Host+VRAM (MB) | 2127.2 / 6130.7 | 508.7 / 1889.5 |
| Balifam 1000 accuracy (56, 1x L4) | SP / TC | 0.8992 / 0.6604 | 0.8981 / 0.6584 |
| Balifam 1000 speed & memory (56, 1x L4) | Wall (s) / Host+VRAM (MB) | 1079.7 / 6020.7 | 243.1 / 1942.5 |
| Balifam 100 accuracy (59, 1x L4) | SP / TC | 0.9096 / 0.6855 | 0.9093 / 0.6837 |
| Balifam 100 speed & memory (59, 1x L4) | Wall (s) / Host+VRAM (MB) | 343.4 / 5352.6 | 117.2 / 998.2 |
| extHomFam 100 accuracy (121, 1x L4) | SP / TC | 0.8249 / 0.6852 | 0.8248 / 0.6851 |
| extHomFam 100 speed & memory (121, 1x L4) | Wall (s) / Host+VRAM (MB) | 694.3 / 5434.2 | 248.0 / 949.4 |
| BAliBASE 3 RV11 (38, 1x L4) | SP / TC / Wall (s) | 0.7886 / 0.5613 / 79.9 | 0.7885 / 0.5613 / 45.5 |
| BAliBASE 3 RV11 + 5 large BBs (43, 1x L4) | TC / Wall (s) / Host+VRAM (MB) | 0.5597 / 510.6 / 5916.0 | 0.5597 / 176.3 / 1150.0 |
| Mattbench superfamily accuracy (225, 1x L4) | SP / TC | 0.6946 / 0.4592 | 0.6946 / 0.4591 |
| Mattbench superfamily speed & memory (225, 1x L4) | Wall (s) / Host+VRAM (MB) | 224.6 / 4493.1 | 163.9 / 820.2 |
| Mattbench twilight accuracy (34, 1x L4) | SP / TC / Hom | 0.4068 / 0.2800 / 9 | 0.4070 / 0.2800 / 9 |
| Mattbench twilight speed & memory (34, 1x L4) | Wall (s) / Host+VRAM (MB) | 19.5 / 4007.0 | 15.3 / 739.5 |
| N = 8,121 proteins L = 129 (1x L4) | Wall (s) / Host+VRAM (MB) | 27.8 / 5934.5 | 22.7 / 2132.0 |
| Prepared GPU nulls (180, 1x L4) | FP / Wall (s) / Host+VRAM (MB) | 0 / 161.7 / 4576.8 | 0 / 130.2 / 868.8 |
| IID GPU nulls (40, 1x L4) | FP / Max ColExp / Host+VRAM (MB) | 1 / 1.000 / 5150.9 | 1 / 1.000 / 1163.7 |
| Balifam 100 (59, 16-vCPU CPU) | SP / TC / Wall (s) | 0.9091 / 0.6828 / 277.8 | 0.9091 / 0.6828 / 270.7 |
| Mattbench twilight (34, 16-vCPU CPU) | SP / TC / Wall (s) | 0.4071 / 0.2800 / 11.3 | 0.4071 / 0.2800 / 6.9 |
| Rfam ncRNA (20, 16-vCPU CPU) | SP / TC / Wall (s) | 0.8948 / 0.6845 / 5.7 | 0.8948 / 0.6845 / 3.4 |

*Bare-driver NVIDIA L4 (zero PyTorch, zero `nvcc`) ML phylogeny parity:* bit-exact identical log-likelihood and Newick vs. same-host 8-thread CPU on `dna_404` (-156,052.544722; 22.4 s CPU, 7.2 s GPU), `dna_500` (-85,756.740552; 3.5 s CPU, 1.7 s GPU), and `prot_64x800` (-53,595.449643; 7.4 s CPU, 4.2 s GPU).

### v1.16.0 vs. v1.15.0 Paired Release Benchmarks

Strictly like-for-like paired runs comparing live `v1.15.0` against `v1.16.0` under default `Cladon().align()` (`run_null_calibration=True`). GPU rows compare matched 1x L4 containers (8 CPU threads) counting combined Host `VmHWM` + GPU VRAM; CPU rows compare matched 16-vCPU containers (`v1.15.0` PyTorch-CPU vs. `v1.16.0` zero-PyTorch native C++20 `CladonESM35`).

| Suite (Hardware) | CLADON v1.15.0 | CLADON v1.16.0 | Delta / Speedup |
|---|---:|---:|---|
| extHomFam 100 (121, 1x L4 GPU) | 0.7986 / 0.6488 / 1,354.4 s / 6,070 MB | 0.8249 / 0.6852 / 681.8 s / 5,809 MB | +2.62 / +3.64 pp SP/TC, 1.99x faster, -262 MB Host+VRAM |
| Balifam 100 (59, 1x L4 GPU) | 0.9002 / 0.6500 / 912.3 s / 6,139 MB | 0.9096 / 0.6855 / 331.7 s / 5,207 MB | +0.94 / +3.55 pp SP/TC, 2.75x faster, -932 MB Host+VRAM |
| extHomFam 1000 (121, 1x L4 GPU) | 0.7964 / 0.6487 / 1,375.2 s / 6,190 MB | 0.8112 / 0.6687 / 2,078.4 s / 6,035 MB | +1.48 / +2.00 pp SP/TC, -155 MB Host+VRAM, 0.66x GPU wall |
| Balifam 1000 (56, 1x L4 GPU) | 0.8988 / 0.6637 / 645.1 s / 6,311 MB | 0.8992 / 0.6604 / 1,046.1 s / 6,096 MB | +0.04 / -0.33 pp SP/TC, -215 MB Host+VRAM, 0.62x GPU wall |
| BAliBASE 3 RV11 (38, 1x L4 GPU) | 0.8017 / 0.5846 / 87.9 s | 0.7886 / 0.5613 / 76.3 s | 1.15x faster, 36/38 hom, -1.31 / -2.33 pp SP/TC |
| Mattbench superfamily (225, 1x L4 GPU) | 0.7013 / 0.4643 / 156.8 s / 4,805 MB | 0.6946 / 0.4592 / 175.7 s / 4,465 MB | -339 MB Host+VRAM, -0.67 / -0.51 pp SP/TC |
| Mattbench twilight (34, 1x L4 GPU) | 0.4082 / 0.2832 / 6.82 s / 7 hom | 0.4068 / 0.2800 / 16.14 s / 9 hom | +2 remote homologs (9/34 vs. 7/34), exhaustive K=1 S_6 |
| Multi-domain BB40002 (1x L4 GPU) | 0.9813 / 0.5263 / 62.2 s | 0.9963 / 0.9474 / 43.6 s | +1.50 pp SP, +42.11 pp TC, 1.43x faster |
| Balifam 100 (59, 16-vCPU CPU) | 0.9002 / 0.6500 / 599.9 s / 1,626.7 MB | 0.9091 / 0.6828 / 257.0 s / 947.6 MB | +0.88 / +3.28 pp SP/TC, 2.33x faster, 1.72x lower RAM (0 PyTorch) |
| Balifam 1000 (56, 16-vCPU CPU) | 0.8988 / 0.6637 / 1,663.6 s / 2,192.1 MB | 0.8986 / 0.6596 / 976.4 s / 2,042.1 MB | 1.70x faster, -150 MB Host RAM (0 PyTorch) |
| Mattbench twilight (34, 16-vCPU CPU) | 0.4082 / 0.2832 / 9.05 s / 431.7 MB | 0.4071 / 0.2800 / 5.76 s / 184.0 MB | 1.57x faster, 2.35x lower RAM, 9/34 vs. 7/34 hom (0 PyTorch) |
| BAliBASE 3 RV11 (38, 16-vCPU CPU) | 0.8017 / 0.5846 / 45.82 s | 0.7885 / 0.5613 / 35.00 s | 1.31x faster, 36/38 hom (0 PyTorch) |
| Rfam ncRNA (20, 16-vCPU CPU) | 0.8938 / 0.6721 / 5.05 s | 0.8948 / 0.6845 / 2.83 s | +0.10 / +1.24 pp SP/TC, 1.78x faster, 20/20 hom |
| N = 4,000 protein family (16-vCPU CPU) | 118.64 s / 1,379.5 MB | 50.11 s / 1,160.3 MB | 2.37x faster, -219 MB Host RAM (0 PyTorch) |
| IID prot-N256 null (lightweight CPU, 16-vCPU) | 39.64 s / 4,064.2 MB / 47.59x | 1.16 s / 178.0 MB / 1.000x | 34.26x faster, 22.84x lower RAM, bounded width |

### v1.9.0 Open Development Benchmark, Scale Tree, MSA, and Null Calibration

Measured in fresh 8-core Linux containers (`OMP_NUM_THREADS=8`; peak child RAM via `/proc/self/status` `VmHWM`; protein MSA suites on 1x H100 GPU with CUDA warmed up prior to timing; `div_indel_n270` paired at 8 threads on a standing 8-core workspace). These 11 empirical matrices are the open development tier (see the Independent Sealed Evaluation section above for v1.8.0 sealed results; v1.9.0 is queued for second-generation sealed evaluation; the 94 x 270,580 matrix `prot_94` is omitted here).

Fixed-topology ML log-likelihoods use IQ-TREE 3.1.4 `-te` (`GTR+G4` empirical `+F` for DNA, `LG+G4` for protein; `+FO` rankings match across all matrices). RAxML-NG ran with matched empirical frequencies (`--model GTR+FC+G4` / `LG+FC+G4`, `--search1`, 8 threads). CLADON's `--c20` uses 20 empirical 3Di-state-conditioned amino-acid profiles (not Quang et al. 2008 C20).

#### Open Development Empirical Phylogenies (11 Matrices, 10 Unique — IQ-TREE 3.1.4 `-te` ML LL / Wall / RAM)

| Matrix | CLADON v1.8.0 (LL / wall / RAM) | CLADON v1.9.0 (LL / wall / RAM) | IQ-TREE3 `-fast` (wall) | FastTree 2 | VeryFastTree 8t | RAxML-NG `+FC+G4` (wall) | Col / RC RF |
|---|---:|---:|---:|---:|---:|---:|---:|
| dna 59 | -53,901.97 / 0.83 s / 0.120 GB | -53,901.97 / 0.94 s / 0.110 GB | -53,900.94 / 2.2 s | -53,941.85 | -53,928.04 | -53,901.63 / 4.4 s | 0 / 0 |
| dna 101 | -64,771.10 / 1.00 s / 0.112 GB | -64,771.10 / 1.11 s / 0.103 GB | -64,817.40 / 1.2 s | -64,915.53 | -64,975.62 | -64,772.39 / 6.6 s | 0 / 0 |
| dna 125 | -825,203.98 / 10.18 s / 0.211 GB | -825,203.98 / 10.13 s / 0.201 GB | -825,204.13 / 18.3 s | -825,588.57 | -826,244.94 | -825,203.98 / 72.0 s | 0 / 0 |
| dna 128 | -825,210.37 / 9.72 s / 0.213 GB | -825,210.37 / 10.43 s / 0.203 GB | -825,210.37 / 15.2 s | -825,594.78 | -826,251.32 | -825,210.37 / 68.0 s | 0 / 0 |
| dna 150 | -39,601.10 / 1.81 s / 0.119 GB | -39,601.10 / 1.90 s / 0.111 GB | -39,664.66 / 1.9 s | -39,758.74 | -39,734.56 | -39,601.43 / 10.6 s | 0 / 0 |
| dna 218 | -134,189.56 / 5.02 s / 0.150 GB | -134,189.56 / 5.41 s / 0.147 GB | -134,485.98 / 3.4 s | -134,467.75 | -134,673.94 | -134,202.84 / 24.3 s | 0 / 0 |
| dna 354 | -6,561.25 / 3.47 s / 0.135 GB | -6,561.25 / 3.99 s / 0.127 GB | -6,583.00 / 3.9 s | -6,591.72 | -6,584.32 | -6,562.70 / 12.0 s | 0 / 0 |
| dna 404 | -156,188.90 / 24.95 s / 0.245 GB | -156,188.90 / 25.18 s / 0.242 GB | -156,890.58 / 82.5 s | -157,435.23 | -157,603.57 | -156,132.08 / 143.5 s | 0 / 0 |
| dna 500 | -85,807.69 / 11.37 s / 0.190 GB | -85,807.69 / 11.52 s / 0.183 GB | -85,949.23 / 10.6 s | -85,941.72 | -85,945.22 | -85,779.85 / 74.7 s | 0 / 0 |
| dna 994 | -348,848.02 / 34.38 s / 0.322 GB | -348,848.02 / 32.94 s / 0.309 GB | -349,450.84 / 40.0 s | -349,397.28 | -349,633.00 | -348,852.16 / 285.6 s | 0 / 0 |
| prot 140 | -120,855.58 / 13.14 s / 0.221 GB | -120,855.58 / 13.31 s / 0.198 GB | -120,859.46 / 7.7 s | -120,860.66 | -120,890.89 | -120,850.62 / 54.8 s | 0 / n/a |

Same-container paired on all 11/11 open matrices: CLADON v1.9.0 matches v1.8.0 ML log-likelihood to 0.00 LL on 11/11 and lowers peak RAM on 11/11 (by 0.003–0.023 GB from lazy `cladon_hybrid.cldn` loading). It beats FastTree 2 and VeryFastTree on 11/11, beats IQ-TREE3 `-fast` on 8/11 and ties 2/11, and beats RAxML-NG `+FC+G4` on 5/11 and ties 2/11.

#### Large-Scale Trees, 32-Taxon Regimes, Support Power, and Open MSA Suites (v1.8.0 vs. v1.9.0)

| Benchmark | CLADON v1.8.0 | CLADON v1.9.0 | Notes |
|---|---:|---:|---|
| SILVA 138.2 16S (N = 2,500, M = 1,200) | -407,142.02 / 65.69 s / 0.553 GB | -407,168.38 / 59.11 s / 0.535 GB | Same-container paired: faster (65.69 to 59.11 s, faster than FastTreeMP at 67.37 s) and -0.02 GB RAM; +1,529.6 LL vs. FastTreeMP (-408,697.96); -26.36 LL PR #14 missing-code shift |
| SILVA 138.2 16S wide (N = 2,500, M = 1,891) | -681,351.43 / 132.10 s / 0.676 GB | -681,325.54 / 129.12 s / 0.679 GB | Same-container paired: +25.89 LL and faster (132.10 to 129.12 s) under PR #14 missing-code canonicalization |
| SILVA 138.2 16S (N = 3,500, M = 1,200) | -571,443.25 / 95.89 s / 0.734 GB | -571,518.06 / 140.96 s / 0.710 GB | Same-container paired: -0.02 GB RAM, +1,933.0 LL vs. FastTreeMP (-573,451.02); -74.81 LL PR #14 shift & wall 95.89 to 140.96 s |
| SILVA 138.2 16S (N = 5,000, M = 1,200) | -769,573.99 / 270.71 s / 1.031 GB | -769,695.21 / 210.75 s / 1.024 GB | Same-container paired: 1.28x faster (-60 s), -0.01 GB RAM, +3,007.7 LL vs. FastTreeMP (-772,702.91); -121.22 LL PR #14 shift |
| SILVA 138.2 16S (N = 6,000, M = 1,200) | -907,009.95 / 417.57 s / 1.193 GB | -907,184.30 / 429.25 s / 1.176 GB | Same-container paired: -0.02 GB RAM, +3,982.3 LL vs. FastTreeMP (-911,166.63); -174.35 LL PR #14 shift |
| SILVA 138.2 16S (N = 7,000, M = 1,200) | -1,075,877.85 / 90.25 s / 1.262 GB | -1,034,885.80 / 763.20 s / 1.357 GB | Newly admitted PathML Gamma4 (replacing Gamma2): +40,992.1 LL vs. v1.8.0 (+4,418.3 LL vs. FastTreeMP -1,039,304.07; pre-PR-#14 -1,039,798), trading 90.25 to 763.20 s & +0.10 GB RAM |
| SILVA 138.2 16S (N = 8,000, M = 1,200) | -1,177,100.59 / 85.21 s / 1.430 GB | -1,146,149.49 / 547.06 s / 2.157 GB | Newly admitted PathML Gamma4 (replacing Gamma2): +30,951.1 LL vs. v1.8.0 in 547.06 s (single run; earlier pre-PR-#14 run 850.3 s; +4,840.7 LL vs. FastTreeMP -1,150,990.23), trading 1.430 to 2.157 GB RAM |
| Simulated 1,000 taxa (nRF / wall / RAM) | 0.0893 / 24.69 s / 0.908 GB | 0.0893 / 25.59 s / 0.946 GB | Same-container paired: identical tree (RF 178; FastTree2 0.0843) |
| Simulated 4,000 taxa DNA (3-seed nRF / wall / RAM) | 0.0630 / 38.28 s / 0.761 GB | 0.0630 / 38.35 s / 0.753 GB | Same-container paired: identical RF (494 / 502 / 516), lower mean RAM |
| Simulated 10,000 taxa (nRF / wall / RAM) | 0.0854 / 238.80 s / 0.596 GB | 0.0854 / 206.80 s / 1.061 GB | Same-container paired: identical topology (RF 1,708), 238.80 to 206.80 s single-run variance (support stage saves ~8 s at 4t) with Gamma4-refitted 4-arm support (0.596 to 1.061 GB RAM) |
| Post-cap known-truth support power (sim10k / P2900-LG / P2900-unif / D8050, true>=0.95) | 4190 / 911 / 864 / 2377 | 4158 / 842 / 762 / 1986 | Identical topologies; Gamma4 refit recovers +282 true splits on P2900-unif vs. unrefitted 480 |
| Post-cap known-truth false>=0.95 & cost (sim10k / P2900-LG / P2900-unif / D8050) | 0 / 3 / 15 / 423; 94.4 s / 0.303 GB, 95.0 s / 0.300 GB, 32.8 s / 0.531 GB | 0 / 4 / 11 / 349; 77.0 s / 0.485 GB, 105.7 s / 0.461 GB, 31.0 s / 0.520 GB | P2900-LG, P2900-unif, and D8050 wall / VmHWM (sim10k wall / RAM two rows above); D8050 cuts 74 false splits |
| 32t short AA (20 reps nRF / s/tree) | 0.0983 / 0.30 s | 0.0983 / 0.30 s | Same-container alternating AB/BA (3 runs): exact LL/nRF parity (1.00x) |
| 32t deep AA (20 reps nRF / s/tree) | 0.0638 / 0.64 s | 0.0638 / 0.63 s | Same-container alternating AB/BA (3 runs): exact LL/nRF parity (1.02x) |
| 32t heterotachy AA (20 reps nRF / s/tree) | 0.0345 / 0.64 s | 0.0345 / 0.66 s | Same-container alternating AB/BA (3 runs): exact LL/nRF parity (0.98x) |
| 32t gapped AA (20 reps nRF / s/tree) | 0.0483 / 0.72 s | 0.0483 / 0.72 s | Same-container alternating AB/BA (3 runs): exact LL/nRF parity (1.00x) |
| 32t DNA GTR (20 reps nRF / s/tree) | 0.0552 / 0.08 s | 0.0552 / 0.09 s | Same-container alternating AB/BA (3 runs): exact LL/nRF parity (0.96x) |
| 50-tree sim32 support (TPR / FPR @ 0.95) | 0.5885 / 0.0000 | 0.5885 / 0.0000 | Exact parity with zero power loss |
| Balifam 1000 (56 families, SP / TC / exp / wall) | 0.8980 / 0.6597 / 2.92x / 399.3 s | 0.8980 / 0.6597 / 2.92x / 341.4 s | Exact SP/TC/width parity (protein 1/20 = 0.05 unchanged; separate H100 run; per-fam wall sum 336.8 s) |
| Balifam 100 (59, SP / TC / exp / wall) | 0.8999 / 0.6524 / 2.27x / 683.6 s | 0.8999 / 0.6524 / 2.27x / 634.2 s | Exact SP/TC/width parity (separate H100 run) |
| Mattbench twilight (34, SP / TC / wall) | 0.4005 / 0.2738 / 4.13 s | 0.4005 / 0.2738 / 3.15 s | Exact SP/TC parity (separate H100 run) |
| Mattbench superfamily (225, SP / TC / wall) | 0.6966 / 0.4603 / 96.3 s | 0.6966 / 0.4603 / 79.9 s | Exact SP/TC parity (separate H100 run) |
| BAliBASE-DNA auto (141, SP / TC / ORFs) | 0.8956 / 0.7593 / 98 | 0.8956 / 0.7593 / 98 | Exact SP/TC/ORF parity |
| Rfam 20 ncRNA (SP / TC / exp / wall) | 0.8938 / 0.6721 / 1.0436x / 13.95 s | 0.8938 / 0.6721 / 1.0436x / 16.26 s | Exact SP/TC/width parity; DNA RC diff: 0 / 741,068 pairs (paired rfam20 wall 16.86 to 14.67 s) |
| Large Rfam ncRNA (6 fams, N = 406–954, SP / TC / exp) | 0.7809 / 0.1125 / 3.194x | 0.7805 / 0.1132 / 2.965x | Same-container paired: derived 1/A = 0.25 floor tightens width 3.194 to 2.965x (-7.2%; RF00023 7.319 to 6.100x) and lifts TC (+0.07 pp) |
| Human-chimp mitogenome (16.5 kb, wall / RAM) | 49.35 s / 0.380 GB | 47.67 s / 0.377 GB | Faster and lower RAM; DNA RC diff: 0 chars |
| Divergent indel protein (N = 270, 8.9% id, cpp_lite) | 0.2542 (90 cols) | 0.2542 (90 cols) | Same-host paired (8t, seed 919): exact SP/column parity (3.90 to 4.29 s) |

#### Null Calibration and Invariance Summary (v1.9.0)

| Null Class / Check | CLADON v1.8.0 | CLADON v1.9.0 | Details |
|---|---:|---:|---|
| Structureless tree (20x32t star, 5 seeds) | 1 / 580 (0.17%) | 1 / 580 (0.17%) | All 5 seeds 1/580; exact collapse parity: 1 kept |
| Saturated 4-clade independent ancestors (20x16t, false 2v2 / true 4-clade) | 3 / 18 / 21 / 63 | 3 / 18 / 21 / 63 | Exact parity on both false 2v2 and true 4-clade stems |
| Clonal 2x200-tip 40-synapomorphy stress | 1.0000 | 1.0000 | Retains unity stem support with 0 false >= 0.95 splits inside clonal clades |
| Paired structureless protein trees (P16 / P32 / P160 / P2048 / P2600) | 0/13, 0/29, 0/157, 1/2,045, 1/2,597 | 0/13, 0/29, 0/157, 1/2,045, 1/2,597 | Same-container paired: exact FP parity across all 5 sizes |
| Isolated paired PathML null cost: P2048 / P2500 / P2600 (wall / VmHWM) | 98.98 s / 0.755 GB, 129.40 s / 0.899 GB, 112.78 s / 0.930 GB | 97.25 s / 0.734 GB, 133.72 s / 0.887 GB, 117.44 s / 0.916 GB | Lower peak VmHWM on all 3/3 (lazy `.cldn` loader) at exact FP parity (`P2048` 1, `P2500` 0, `P2600` 1) |
| Paired structureless trees (Prot 256 / Prot 2,500 / Prot 4,000) | 0/253, 3/2,497, 54/3,997 | 0/253, 3/2,497, 0/3,997 | Gamma4-refitted 4-arm support cuts `Prot 4,000` 54 to 0/3,997 |
| Isolated paired post-cap Prot 4,000 null cost (seed 174004 & 174000: FP; wall / VmHWM) | 54/3,997, 44/3,997; 54.33 s / 0.204 GB, 57.13 s / 0.165 GB | 0/3,997, 0/3,997; 63.84 s / 0.521 GB, 72.20 s / 0.482 GB | Both independent 4,000-protein null seeds drop to 0/3,997 false splits, trading +9.5–15.1 s wall & +0.32 GB VmHWM |
| Paired structureless DNA trees (2,048 / 3,500 / 5,000 / 5,001 / 6,000 / 6,001) | 2/2,045, 4/3,497, 5/4,997, 3/4,998, 10/5,997, 146/5,998 | 2/2,045, 4/3,497, 5/4,997, 3/4,998, 10/5,997, 5/5,998 | `DNA 6,001` enters PathML (`N <= 8,000`): false splits drop 29.2x (146 to 5/5,998) |
| Isolated paired PathML null cost: DNA 5,001 / DNA 6,000 (wall / VmHWM) | 28.72 s / 0.926 GB, 34.57 s / 1.221 GB | 28.54 s / 0.880 GB, 36.30 s / 1.187 GB | Lower peak VmHWM on both (-0.046 & -0.035 GB) at exact FP parity |
| Isolated paired large DNA nulls: 7,000 / 8,000 / 8,001 / 10,000 (FP; wall / VmHWM) | 171/6,997, 185/7,997, 188/7,998, 212/9,997; 39.97 s / 0.278 GB, 37.67 s / 0.307 GB, 47.30 s / 0.316 GB, 56.04 s / 0.376 GB | 12/6,997, 9/7,997, 8/7,998, 9/9,997; 52.97 s / 1.190 GB, 44.79 s / 1.565 GB, 48.08 s / 0.305 GB, 62.00 s / 0.365 GB | 14.3–23.6x fewer false splits (`DNA 8,001` 5/5 bit-exact across 1t/4t/8t/row/col/RC; `DNA 8,001` & `10k` lower RAM; `DNA 7k/8k` enter PathML) |
| Structureless i.i.d. DNA star (N=160/256, 5 draws each) | 0.00% / 0.08% | 0.00% / 0.08% | L=200 & L=1,000 means across 20 draws: 0.00% / 0.00% / 0.08% / 0.08% (max 0.40%) |
| Finite-branch DNA star (5x32t) & exact hard polytomy (5x4x8t) | 0 / 145 / 0 / 125 | 0 / 145 / 0 / 125 | Exact bipartition truth: 20/20 planted clades kept, 0/125 unplanted (0/5 central 2v2) |
| Seed stability (real dna_59, 5 seeds) | 2 / 56 / 0.0357 / sd 0.0048 | 1 / 56 / 0.0179 / sd 0.0056 | Within B = 1,112 Monte Carlo SE (0.015) |
| Shuffle & reverse complement (emp / Rfam20 / mtDNA) | 0 / 0 / 0 | 0 / 0 / 0 | 11/11 empirical colRF=0, 10/10 DNA rcRF=0, `DNA 8,001` 1t/4t/row/col/rc exact, 0/741,068 Rfam20, 0 mtDNA |
| Role swap (20 unrelated protein pairs, fwd / rev) | 0 / 0 | 0 / 0 | Exact forward/reverse symmetry; unrelated CATH 4/100 (0 NaNs) |
| Paired structureless MSA (N=16 / 256 / 257 / P1,024 / D1,024) | 0 FP / 2.87x / 56.01x / 1.00x / 1.00x / 1.00x | 0 FP / 2.87x / 56.01x / 1.00x / 1.00x / 1.00x | Exact parity + 18/18 on the 18-draw random protein suite (N=257..1,024, L=40..300) 0 FP & bit-identical width |

### Structural protein and coding-DNA MSA (Internal Panel, v1.2.0)

![CLADON structural MSA benchmarks](figures/fig1_structural_msa_benchmarks.png)

*Figure 1 reflects historical v1.1/v1.2 MSA benchmarks; see the v1.12.0 vs. v1.11.0 paired table above and `CHANGELOG.md` for current measurements.*

| Suite (zero subsampling) | Clustal Omega 1.2.4 | MAFFT L-INS-i | MUSCLE 5.3 | CLADON v1.1.0 | **CLADON v1.2.0** | v1.2.0 homology recall |
|---|---:|---:|---:|---:|---:|---:|
| BAliBASE 3 RV11 (< 20% ID, n = 38) | 0.5901 / 0.3622 | 0.6492 / 0.4143 | 0.6854 / 0.4343 | 0.8006 / 0.5794 | **0.8012 / 0.5804** | 30 / 38 (v1.1.0: 36) |
| BAliBASE 3 full (n = 218, v1.1.0 ref) | 0.8416 / 0.5586 | 0.8671 / 0.5863 | 0.8703 / 0.5783 | 0.9045 / 0.6396 | — (not re-run) | — |
| HOMSTRAD (≥ 3 seqs, n = 402) | 0.8085 / 0.6936 | 0.8059 / 0.6856 | 0.8197 / 0.7000 | 0.8583 / 0.7476 | **0.8588 / 0.7478** | 364 / 402 (v1.1.0: 395) |
| Held-out SABRE (n = 423) | 0.5502 / 0.3547 | 0.5754 / 0.3749 | 0.6004 / 0.3978 | 0.7477 / 0.5735 | **0.7492 / 0.5769** | 252 / 423 (v1.1.0: 369) |
| Held-out OXBench (n = 395) | 0.8891 / 0.7999 | 0.8858 / 0.7928 | 0.8978 / 0.8110 | 0.9334 / 0.8659 | **0.9342 / 0.8657** | 374 / 395 (v1.1.0: 382) |
| BAliBASE-DNA (n = 141, default `auto`) | 0.7105 / 0.4796 | 0.7631 / 0.5581 | 0.7838 / 0.5719 | 0.8986 / 0.7648 | **0.9014 / 0.7683** | 125 / 141 (105 auto-ORF) |
| *BAliBASE-DNA explicit codon (v1.0.0 ref)* | — | — | — | 0.9375 / 0.8276 | — (not re-run) | — |
| *Pure-C++ fallback (`cpp_lite`) RV11 (v1.0.0 ref)* | — | — | 0.6854 / 0.4343 | 0.6261 / 0.3441 | — (not re-run) | — |
| *Synthetic `BB11005` (N = 2,000, no-null)* | — | 0.1500 (`--auto`) | FAMSA: 0.2060 | 0.2740 / 0.0000 (113.1 s) | **0.6814 / 0.2955** (56.9 s) | — |
| *Synthetic `BB11030` (N = 5,000, no-null)* | — | 0.2240 (`--auto`) | FAMSA: 0.1140 | 0.2890 / 0.0000 (187.2 s) | **0.8935 / 0.7536** (98.2 s) | — |

Scores are SP / TC. The two synthetic large-N rows expand the 14-sequence structural cores with 15–45% uniform substitution and a 25% chance of a 3-aa deletion; note that v1.2.0 yields 7,561 and 19,362 total columns respectively (over-gapping that SP does not penalize; see Limitations).

### Phylogenetic trees (Simulated Internal Panel, v1.2.0 — see Independent Open Benchmark above for empirical trees)

![CLADON phylogeny and nucleotide/codon benchmarks](figures/fig2_phylo_accuracy_speed.png)

*Figure 2 reflects historical v1.2.0 phylogeny benchmarks; see the v1.12.0 vs. v1.11.0 paired table above and `CHANGELOG.md` for current likelihoods, supports, and RAM.*

| Regime (32 taxa unless noted) | IQ-TREE 3.1.4 (nRF / s) | FastTree 2.2.0 (nRF / s) | CLADON v1.1.0 (nRF / s) | **CLADON v1.2.0 (nRF / s / model)** |
|---|---:|---:|---:|---|
| Dev `short_aa` (n = 20) | 0.0966 / 22.7 s | 0.1034 / 0.5 s | 0.0966 / 1.00 s | **0.0948** / 1.40 s (LG 19, Q.pfam 1) |
| Dev `deep_aa` (n = 20) | 0.0569 / 48.0 s | 0.0552 / 0.6 s | **0.0517** / 1.50 s | 0.0586 / 2.74 s (LG 20/20) |
| Dev `heterotachy_aa` (n = 20) | **0.0345** / 48.5 s | 0.0362 / 0.5 s | 0.0414 / 1.43 s | 0.0397 / 2.51 s (LG 20/20) |
| Dev `gapped_aa` (n = 20) | 0.0448 / 82.5 s | 0.0466 / 0.5 s | 0.0431 / 2.13 s | **0.0345** / 3.17 s (LG 20/20) |
| Dev `dna_gtr` (n = 20) | **0.0517** / 7.9 s | 0.0621 / 0.3 s | 0.0638 / 0.57 s | 0.0586 / 2.07 s (GTR 20/20) |
| Held-out `blind_deep_qpfam` (n = 10) | **0.0414** / 46.9 s | 0.0483 / 0.6 s | 0.0552 / 1.63 s | 0.0621 / 2.90 s (Q.pfam 10/10) |
| Held-out `blind_hetero_jtt` (n = 10) | **0.0172** / 47.0 s | 0.0241 / 0.5 s | 0.0310 / 1.55 s | 0.0207 / 2.24 s (JTT 10/10) |
| Held-out `blind_gapped_wag` (n = 10) | 0.0276 / 79.0 s | **0.0241** / 0.5 s | 0.0310 / 2.06 s | 0.0345 / 2.98 s (WAG 10/10) |
| Held-out `blind_dna_hky` (n = 10) | 0.0517 / 7.7 s | 0.0552 / 0.3 s | 0.0517 / 0.61 s | 0.0552 / 1.89 s (GTR 10/10) |
| **9-regime mean nRF** | **0.0469** | 0.0506 | 0.0517 | 0.0510 |
| Scale 1,000-taxon protein | — | **0.0843** / 13.0 s | 0.0893 / 26.7 s (0.447 GB) | 0.0893 / 21.3 s (0.479 GB) |
| Scale 10,000-taxon protein | — | **0.0851** / 154.0 s | 0.0915 / 120.1 s (1.118 GB) | 0.0892 / 111.8 s (0.583 GB) |

Comparator 32-taxon timings were single-threaded on CPU (retained from v1.1.0); CLADON uses multi-core OpenMP CPU (capped at ≤ 8 threads per site-pattern loop). Lower nRF is better.

### Homology-test calibration and production scaling

![CLADON homology controls, encoder ablation and scaling](figures/fig3_nulls_ablation_scale.png)

*Figure 3 reflects historical v1.1/v1.2 null and scaling plates; see the v1.12.0 vs. v1.11.0 paired table above and `CHANGELOG.md` for current large-N null measurements.*

All null tests below use α = 0.01 with zero encoder re-encoding.

- **Standard i.i.d. nulls (N = 16):** 0/20 (0.0%) protein and 0/10 (0.0%) DNA (v1.1.0: 0/20 protein, 1/10 DNA).
- **Out-of-sample i.i.d. proteins (`cpp_lite`, L = 80–200):** 1/40 at N = 6, 0/20 at N = 16, 0/20 at N = 40, and 0/20 at N = 64 (pooled 1/100 = 1.0%; mean t from -0.05 to +0.65).
- **Out-of-sample i.i.d. proteins (`CladonESM35`, L = 80–200):** 1/20 at N = 6, 1/20 at N = 16, 0/20 at N = 40 (mean t = -0.16), and 0/20 at N = 64 (mean t = -0.10) (pooled 2/80 = 2.5%).
- **Out-of-sample i.i.d. DNA (L = 120–240):** 2/40 at N = 2, 0/40 at N = 16, and 0/20 at N = 40 (pooled 2/100 = 2.0%).
- **Natural protein vs reversed natural protein (N = 2, HOMSTRAD):** 1/60 (1.7%) on seed 202601 and 1/60 (1.7%) on fresh seed 202602 (v1.1.0 on seed 202601: 6/60 = 10.0%; v1.1.0 README: 1/60).
- **Unrelated natural HOMSTRAD sets (seed 202601 / fresh seed 202602):** 5/60 (8.3%) / 3/60 (5.0%) at N = 2 (v1.1.0 seed 202601: 8/60 = 13.3%; v1.1.0 README: 11/60 = 18.3%), 0/40 / 0/40 at N = 8, 0/40 / 1/40 (2.5%) at N = 16, and 3/20 (15.0%) / 2/20 (10.0%) at N = 40.

| Stress workload (subprocess peak RSS, pairwise `no-null`) | CLADON v1.0.1 | CLADON v1.1.0 | **CLADON v1.2.0** |
|---|---:|---:|---:|
| DNA 12,000 nt pair (8% sub) | 3.42 GB / 210.0 s | 0.116–0.136 GB / 5.6–10.9 s | **0.142 GB** / 17.1 s (no PyTorch) |
| Viral genome 30,000 nt pair (8% sub) | 21.6 GB/thread | 0.949 GB / 17.0 s | **0.172 GB** / 45.1 s (5.5× less RAM) |
| Protein 5,000 aa pair (`cpp_lite`) | 0.64 GB/thread / 65.0 s | 0.119 GB / 4.5 s | **0.120 GB** / 9.6 s |
| Skewed N = 20,000 Voronoi spanner (64 hubs) | 4.66 GB | 0.233 GB / 0.40 s | **0.200 GB** / 0.71 s |
| 10,000-taxon protein tree | ~27 GB / nRF 0.2037 | 1.118 GB / nRF 0.0915 | **0.583 GB** / nRF 0.0892 (1.92× less RAM) |

#### v1.2.4 paired long-pair & SIMD verification (same 32-core CPU host, 8 threads)

| Workload | CLADON v1.2.3 (3-run mean) | **CLADON v1.2.4** |
|---|---:|---:|
| Human vs chimp mitogenome (`NC_012920.1` vs `NC_001643.1`) | 0.303 GB / 29.83 s | **0.300 GB** / **28.73 s** |
| HIV-1-like 5'/3' LTR repeat pair (9.7 kb, 634-nt LTRs) | 0.144 GB / 8.50 s | 0.153 GB / **8.02 s** |
| DNA 12,000 nt pair (8% sub) | 0.175 GB / 10.52 s | **0.133 GB** / **9.89 s** |
| Viral genome 30,000 nt pair (8% sub) | 0.179 GB / 26.09 s | **0.168 GB** / **24.50 s** |
| Natural protein 5,000 aa pair (`cpp_lite`) | 0.149 GB / 6.89 s | 0.149 GB / **6.63 s** |
| AT-rich 16,000 nt 3'-del (75% AT, 382-nt del) | 0.2899 recall / 18.84 s / 0.538 GB | **1.0000** recall / 19.63 s / **0.173 GB** |
| 1,000-taxon protein tree (SIMD CTMC) | 0.0883 nRF / 22.8 s / 0.502 GB | 0.0883 nRF / **21.7 s** / 0.502 GB |

## Limitations

- **Homology recall tradeoff on remote proteins:** omitting the contextual embedding channel from the homology test restored nominal i.i.d. calibration at N = 40–64 on both encoders, but lowered recall on divergent twilight families (RV11 30/38 vs 36/38, HOMSTRAD 364/402 vs 395/402, SABRE 252/423 vs 369/423, OXBench 374/395 vs 382/395).
  On natural HOMSTRAD sets at N = 40, false calls remain 3/20 (seed 202601) and 2/20 (seed 202602), reflecting real-protein structural/fold similarity and residual block-boundary effects rather than i.i.d. drift (0/40 at N = 40).
- **Where tree incumbents lead and held-out split:** IQ-TREE 3.1.4 leads CLADON v1.2.0 on 7 of 9 32-taxon regimes (all except `short_aa` and `gapped_aa`, mean 0.0469 vs 0.0510), and FastTree 2.2.0 also has a slightly lower 9-regime mean (0.0506) and lower 1,000/10,000-taxon nRF (0.0843 vs 0.0893; 0.0851 vs 0.0892).
  Relative to v1.1.0, the 5 dev tree regimes improved (mean 0.0593 → 0.0572) while the 4 held-out regimes shifted slightly higher (0.0422 → 0.0431; `blind_deep_qpfam`, `blind_gapped_wag`, `blind_dna_hky`, and dev `deep_aa` rose slightly while `blind_hetero_jtt` improved 0.0310 → 0.0207).
- **Runtime regressions on small trees and long pairs:** 32-taxon trees are 1.4–2× slower than v1.1.0 (from wider SPR screening and GTR EM), and the 12k/30k/5k pairwise benchmarks ran slower on this host (17.1 s, 45.1 s, and 9.6 s vs 5.6–10.9 s, 17.0 s, and 4.5 s in v1.1.0).
- **Large-N over-gapping:** on the synthetic N = 2,000 and N = 5,000 expansions (substitutions and deletions only), v1.2.0 achieves high core SP/TC (0.6814 / 0.2955 and 0.8935 / 0.7536) but produces 7,561 and 19,362 total columns — over-gapping that SP does not penalize. FAMSA and MAFFT `--auto` remain much faster at N ≥ 2,000.
- **Pure-nucleotide, short-sequence and non-coding RNA limits:** explicit `alphabet="dna"` trails MUSCLE 5.3 on coding DNA (use `alphabet="auto"` or `"codon"`).
  Homology recall drops on very short inputs (< 25–40 aa or < 30 nt), and sequences with fewer than 5 canonical residues or homopolymers return `homologous=False` (p = 1.0); the unified `S_6^K` product-group null applies identical terminal trim, 1D Legendre detrending, and two-scale banded scoring above and below 4M pairwise cells. Domain rearrangements are not modeled (non-coding RNA secondary-structure base-pairing is modeled via the 16-state `RnaHelixCTMC` covariance model when `alphabet="rna"`).
- **Pretrained encoder and fallback:** `CladonESM35` uses a pretrained language model; the pure-C++ fallback (`cpp_lite`) scores below MUSCLE 5.3 and MAFFT.

<details><summary>Runtime scaling paths (logged in <code>result.stats</code>)</summary>

| Component | Regime transition | Behavior |
|---|---|---|
| Embedding storage | total residues > 500,000 | Stores 480-dim embeddings in an automatically unlinked float16 memory-mapped temp file (`used_fp16_mmap = 1`; `q3` and `qp` stay FP32 in RAM). |
| MSA architecture | Unified for all `N >= 2` | `unified_recursive_msa`: One scale-free recursive consistency-profile solver across all family sizes (deletes the legacy `plan7_medoid_hmm` kernel and `N <= 36 / <= 256 / > 256` regime ladder), with bounded column expansion (`1.000x` across all 90 `CladonESM35` IID nulls; `<= 1.038x` on `cpp_lite` IID) and native C++20 zero-PyTorch `CladonESM35` CPU encoding (`FP16->FP32` default across Scalar / AVX2 / AVX-512). |
| Pair-HMM & Template-HMM DP | L1·L2 ≤ 4M vs > 4M (all N) | Dense (`<= 4M`) vs tiled (`> 4M`) Jacobi-Sinkhorn + 64-row-checkpointed 8-lane SIMD binary64 row-scaled Forward-Backward (`cladon_pair_engine.hpp`) with exact log-space fallback on `max_span >= 450`, `0x1p-800` subnormal guards, NaN-propagating `top8`, and `|log_z_bwd - log_z| > 1e-4`. |
| Progressive & recursive alignment | Unified for all `N >= 2` | `O(nnz log M)` Fenwick-tree sparse consistency DP + recursive core-backbone/slot placement (`cladon_unified_msa.hpp`) with zero separate Plan-7 branch. |
| Protein CPU & GPU encoders | CPU (`device="cpu"` or no Ampere+ GPU) vs NVIDIA GPU (`sm_80..sm_120 + compute_120`) | CPU runs zero-PyTorch native C++20 multi-ISA `CladonESM35` (`cladon_esm35_cpu.hpp`, `FP16->FP32` default, `0` VRAM); NVIDIA Ampere+ GPUs lazily `dlopen("libcuda.so.1")` bundled `cladon_esm35_cuda.fatbin` (`cp.async` double-buffered 128x64 WMMA + Tensor-Core FlashAttention-2, zero PyTorch, zero `cuBLAS`, `0.0` batch/permutation drift). |
| Full-GPU Unified MSA | NVIDIA GPU (`sm_80..sm_120 + compute_120`, `device="auto"` / `"cuda"`) | Lazily loads bundled `cladon_msa_cuda.fatbin` per call (`use_gpu_msa`) for batched FP32 GEMM, Jacobi-Sinkhorn + KA beta, and 64-row strip-checkpointed Q31.32 Pair/Template/EM anti-diagonal wavefronts (`0` VRAM on CPU runs; falls back cleanly to CPU when unavailable or overridden via `CLADON_MSA_CUDA_FATBIN`). |
| Phylogeny engine | Unified for all `N >= 3` (default models, CPU & bare-driver NVIDIA GPU) | `pathml_g4_spr`: Unified Gamma-4 ML `TreeEngine<S>` search (Linux wheels bundle `libcladon_tree_<hash>.so` + `cladon_phylo_cuda.fatbin` via lazy `dlopen("libcuda.so.1")` for bit-exact zero-`nvcc` GPU phylogenetics) with native column-multiplicity compression, continuous-arm evaluation, phase-overlaid arenas, branch-and-bound Fitch screening, NNI/SPR climb + subtree-fusion escape, and deterministic seed-free cubic-Weyl fixed-length Rosenblatt supports over an adaptive rival frontier (`MAX_PLACES = 64` retired). Excludes explicit `--c20` and gapped `--indel`, which route to the legacy auxiliary-model engine. |

</details>

<details><summary>Audited fixed internal constants</summary>

| Module | Constants and ranges | Role |
|---|---|---|
| Scoring and calibration | `w_seq=1.0`, `w_3di=1.0`, `w_pssm=1.0`, `rho_3di=1.0`; 1-step symmetric Jacobi Log-Sinkhorn EBA with local 3-mer Shannon EVT channel weight `w_emb* = ln(1 + e_r + e_c)` (`w_emb=2.0` retired in v1.12.0), EBA shift -0.5, variance floor 1e-6; CTMC mutual-information quadrature I(t)/H(pi) in {e^-1, e^-2}; log-evidence clamp [-16, 16]; Karlin-Altschul bracket [0.15, 4.50], diagonal exclusion 0.08; posterior prune 1e-3 (floor 5e-4); direct 3Di one-hot 0.99 | Multi-channel log-odds and Karlin-Altschul scaling |
| Bi-affine gap EM & Unified Recursive MSA | Initial (d1, e1, d2, e2) = (0.030, 0.68, 0.006, 0.94) protein / (0.012, 0.86, 0.002, 0.96) nucleotide; priors `PRIOR_M=50`, `PRIOR_G=10`; 9 tracked open MSA constants (0 open phylogeny constants — 4 kept: `w_seq=w_3di=w_pssm=1.0` & EBA shift `-0.5`, diagonal window `diag_k = 3`, diagonal exclusion `0.08`, Karlin-Altschul bracket `[0.15, 4.50]`; 5 unified-MSA: `K_CORE = 32`, `qbal` weight `0.25`, coherence/specificity powers `s^8`/`c^4`/`r_hom^4`/`a^4`, `eps2_kl_floor = clamp(1.0 - 0.25 * d_null, 0.70, 0.99)`, `H_ama = min(H_seq, 2.0)`); native C++20 `CladonESM35` CPU encoder defaults to `FP16->FP32` (`precision_mode = 1`) | Regularized gap adaptation, scale-free recursive MSA, and native CPU pLM encoding |
| Homology and ORF tests | Nominal α = 0.01; null weights `(1, 1, 0, 1)` protein / `(1, 0, 0, 0)` nucleotide; protein pLM trim `min(10, max(0, (L - 40) / 4))`; 1D per-sequence Legendre degree 3 on `q3` & `qp`; off-diagonal Karlin-Altschul scaling; unified `H = 256` band with zero-frameshift phase-matched domain-seam reset (`sn = sf = 0`, `M -> M` uses `l_d2`); `B = 6` blocks (`S_6^K` product group, up to 32 SHA-256-ordered pairs, exhaustive `R = 719` at `K = 1` and `R = clamp(199/K, 15, 199)`, `N_MC = 999` for `K >= 2`); finite `NaN`/`Inf` guards; ORF test L ≥ 60 nt, ≥ 20 codons, ≥ 90% stop-free across all 6 frames | Unified orientation-preserving finite-group null calibration and automatic coding detection |
| Unified Gamma-4 phylogeny & support | Zero size caps (`N >= 3`); native column-multiplicity compression; L-BFGS history `m = 16`; Gamma4 4-term Cornish–Fisher `alpha >= 1e3` (< 3e-10 vs. SciPy), `alpha in [0.02, 1e6]`; length-scaled branch floor `min(1e-7, 0.01 / M)` and cap `10.0`; continuous-arm `TreeEngine<S>` (`Grid` retired); escape/climb improvement share `0.1`; adaptive rival frontier (`MAX_PLACES = 64` retired in v1.15.0 -> 0 open phylogeny cliffs); deterministic cubic-Weyl fixed-length multinomial Rosenblatt quadrature (`DRAWS = 1,112` per panel, self-stopping RMS convergence), tie floor `max(1e-4, resolution(LL))`, dimensionless `orig_slope <= 0` zero-length support; `--collapse-polytomies` default 0.95 | Unified ML tree search, model fitting, and deterministic bootstrap-calibrated branch support |

</details>

## Citation

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  version = {1.19.0},
  url     = {https://github.com/openevidence/cladon},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
