# Changelog

## [1.22.1] - 2027-01-01

Same alignments, faster. Trees, GPU code, file formats and options are unchanged.

- **Long sequences.** The two alignment recursions (sequence against sequence, and sequence against profile) now run in 64 × 64 tiles that each keep their own exponent, as RNA structure alignment already did. Before, pairs of related sequences longer than about 1,000 letters left the range of double precision and were computed again with logarithms, which is over ten times slower. On 16 CPU threads, eight DNA sequences of 1,000 nt align about 6 times faster, of 1,500 nt about 3 times and of 2,600 nt more than 50 times. Four RNAs of 5,000 nt align in 0.6 s instead of 23 s, with 12% more memory. On BAliBASE 3, the time spent outside the protein encoder falls to about a third.
- **Not faster.** When the pairs above 4 million cells in one group add up to more than 512 million cells (for example 12 sequences of 3,000 nt), they still take the narrower banded path of 1.22.0 and need the same time.
- **Tests.** Posteriors of the tiled and the whole-row recursions are compared for pairs and profiles from 1 letter to beyond 4 million cells, with either sequence the longer one.

## [1.22.0] - 2026-12-31

### New
- **One likelihood engine for every tree mode.** Partitions (`-p`), codon positions (`--alphabet codon`), starting trees (`-t`), constraint trees (`-g`), the gap channel (`--indel`) and the structure-aware mixture (`--c20`) all run the same search (interchanges, regrafts, escapes from local optima) and the same branch supports as a plain tree. `--indel` and `--c20` now also work above 1,200 taxa without falling back to a simpler search.
- **File formats and pipes.** FASTA (plain or `.gz`), PHYLIP, NEXUS, Stockholm (with `#=GC SS_cons` for RNA), Clustal and A3M are read and written; `-` stands for stdin and stdout.
- **Ambiguity letters count for what they say.** `R/Y/S/W/K/M/B/D/H/V` enter the likelihood as sets of bases, on CPU and GPU.
- **Base pairs at any distance.** RNA folding no longer stops at a span of 400 nucleotides.
- `--threads`, `--version`, `--outgroup`, `--midpoint`, `--support-scale`, `--report`, `cladon add --keep-length`, and `benchmarks/reproduce.py`.
- Repeated alignment columns are counted by binary weights in parsimony, and columns are sorted and packed in parallel: less time and memory on very large nucleotide alignments, with the same trees.

### Changed
- **Small packages.** The protein encoder (64 MB) is no longer inside the wheels: it is downloaded from GitHub at the first protein alignment, checked by SHA-256 and kept in `~/.cache/cladon` (`CLADON_CACHE_DIR`). `CLADON_WEIGHTS_PATH` names a local copy. Without either, a warning says so and the small built-in encoder is used. Compiled GPU code ships in the Linux wheels only. macOS wheels run on macOS 13 and later.
- **Relatedness of two or three sequences** is tested with 199 permutations, and with all 719 only where those leave the call open: about 3.6 times faster for most pairs.
- Unknown `--device` and `alphabet` values, text before the first FASTA header (FASTQ files, for example), alignments without residues, and empty names are refused; 3Di structures whose names match no sequence are reported.
- `--stats-json` writes standard JSON (`null` for missing numbers); trees and statistics are gzipped for `*.gz`; failures print one line and exit with code 1 or 2.
- **Identical sequences** are searched once. Copies stand next to each other at length zero, count for the state frequencies, and the branch that sets them apart gets a support like any other.
- **Alphabet detection** compares the evidence for a nucleotide and an amino-acid reading of the letters, and gives the same answer for files and for sequences in memory, whatever their number.
- `--indel`: the rate of gaps is fitted together with branch lengths, starting from its best value on the first tree; before, branch lengths bent to a guess.
- `--indel` or `--c20` together with `-p`, `-t`, `-g` or `--alphabet codon` is refused; before, one of the two was dropped without a word. Partition models that CLADON does not have, and columns in no partition, are reported.
- An alignment without significant homology gives an unresolved tree in every mode.
- Two sequences: branch length and likelihood come from one fit, in every mode.
- Duplicate names, empty files and files without sequences are refused with a clear message and exit code 2.

### Fixed
- RNA alignment read pair probabilities from before the structure step in one of the two directions.
- Branch supports with several partitions or channels read memory that was not filled yet, and gaps of regrafts were looked up at the wrong place.
- Trees as deep as they have taxa no longer exceed the recursion limit when rerooted or rescaled.
- The tree of two sequences does not depend on which comes first.
- Ambiguity letters are left out of the base frequencies.
- `cladon build-native` replaces the library only once the new one is complete.
- Names with letters outside ASCII are quoted alike on every processor.

## [1.20.0] - 2026-12-29

### Windowed Wide-Alignment Phylogeny, 64-Bit Parsimony, and Production Hardening

- **Windowed likelihood arenas & compact tree storage:** Bounds site-likelihood working memory on wide and ultra-large alignments with 100% bit-exact log-likelihood and Newick parity against v1.19.0 across every empirical and simulated benchmark:
  - `prot_94` (94 × 270,580 aa, 8 threads): **445.51 s -> 286.74 s (1.55x faster)** and **495.3 MB -> 277.7 MB (-217.6 MB)**, bit-exact LL `-6089818.473484`.
  - `yule_100k_prot_1200` (100,000 × 1,200 aa, 16 threads): **507.25 s -> 499.20 s** and **3582.2 MB -> 2839.7 MB (-742.5 MB, 2.77 GiB)**, bit-exact LL `-20379193.559058`.
  - `yule_100k_prot_4800` (100,000 × 4,800 aa = 480M symbols, 8 threads): peak RSS **3515.73 MiB (3.43 GiB)** in **1872.1 s**.
  - `dna_404` (9.01 -> 7.50 s, 1.20x), `dna_500` (1.50 -> 1.33 s, 1.13x), `prot_140` (1.13 -> 0.92 s, 1.23x), `dna_994` (6.47 -> 6.29 s), `yule_50k_prot_600` (200.6 -> 195.5 s), and `yule_100k_dna` (202.8 -> 202.1 s): all 100% bit-exact LL and Newick parity.
  - Bare-driver NVIDIA L4 GPU (`0` PyTorch, `0` `nvcc`): 6/6 `CPU == CUDA` bit-exact parity up to `65,536` and `100,000` taxa (`67 passed, 3 skipped`).
- **64-bit whole-tree parsimony accumulation:** Accumulates total parsimony scores in `int64_t` so ultra-wide/mega-taxon trees exceeding `2^31 - 1` total substitutions never overflow signed 32-bit counters.
- **Compiler, FMA, and `ctypes` alignment hardening:**
  - Balanced `#pragma GCC push_options / optimize("fp-contract=off") / pop_options` in `cladon_pathml.hpp` and `cladon_phylo_core.hpp`, zero-count `0.0 * -inf` guard, and `tip_slope` reuse clearing.
  - Full 10/10 `-Wall -Wextra -Werror` clean matrix including Clang 19 `-O3 -march=x86-64-v3 -fopenmp -Werror` (CPU and CUDA driver).
  - Enforced C-contiguous natural alignment (`np.require(..., requirements=["C", "A"])`) at all `ctypes` array handoffs for NumPy 2.x/2.6+ safety.
- **`.pbx` single-cell ingestion & CLI UX hardening:**
  - Added RFC-1951 (`1,032x`) decompression pre-allocation ceiling, pre-decompression shard `nnz` bounds, additive duplicate `gene_ids` preservation, fractional-EM `float32` parity, and verified non-root `0555` read-only `site-packages` HPC execution (`20/20` zero-`scipy` tests, `138 ms` cold import).
  - Empty, whitespace-only, non-FASTA, and `<2`-taxon tree inputs now raise `ValueError` (CLI exit code `2` with clear stderr) instead of emitting `();`.
  - Aligning RNA sequences longer than 400 nt emits one concise `UserWarning` noting the 400-nt local base-pair folding span and the faster `--alphabet dna` option.
- **MSA parity:** Bit-exact alignment parity against v1.19.0 across `Rfam ncRNA` (20 families: `0.8959` SP / `0.6999` TC, `8.35 -> 7.20 s`) and protein/DNA/RNA families.

## [1.19.0] - 2026-12-28

### Added & Changed
- **100k-tip ML phylogeny scaling & common-host CUDA fixes (`cladon_parsimony.hpp`, `cladon_tree_engine.hpp`, `cladon_tree_search.hpp`, `cladon_branch_support.hpp`, `cladon_cuda.hpp`, `engine.py`):**
  - Single-traversal parsimony/search arenas, wide-alignment pattern-tiled support scoring, shared-frontier 5-branch NNI swap fitting, and early parsed-sequence string release accelerate large ML phylogenies **5.89–13.58x** on 16-vCPU CPU at up to **4.15x** lower RAM while keeping bit-exact log-likelihoods vs. v1.17.0: `yule_50k_dna` (888.8 to 148.9 s / **5.97x**, 1159.4 to 1069.3 MB), `yule_100k_dna` (2211.3 to 186.9 s / **11.83x**, 2147.1 to 2049.5 MB), `yule_50k_prot_600` (2541.5 to 187.2 s / **13.58x**, 3904.6 to 1611.1 MB), `yule_100k_prot_1200` (2450.3 to 416.1 s / **5.89x**, 15427.2 to 3720.6 MB), `SILVA 5,000` CPU (62.5 to 42.1 s / **1.49x**, 357.0 to 263.0 MB), `SILVA 5,000` 1x L4 (29.5 to 27.1 s, 447.3 to 435.2 MB), and `SILVA 10,000` 1x L4 (74.4 to 62.3 s, 602.5 to 517.4 MB).
  - Common-host `Device<S>::grid_rows` paging (`<= 65,535` rows per launch) and release-before-allocate `Buffer<T>::reserve` in `cladon_cuda.hpp` enable zero-`nvcc` bare-driver CUDA `TreeEngine<S>` bit-exact `CPU == CUDA` parity up to **100,000 tips** (`6/6` verified: `dna_404`, `dna_500`, `prot_140`, `silva_5000`, `yule_65536_dna`, `yule_100000_dna`) with zero `.fatbin` changes.
- **16-state `RnaHelixCTMC` covariance-model ncRNA alignment (`cladon_rna_structure.hpp`, `cladon_unified_msa.hpp`, `cladon_native.cpp`, `engine.py`):**
  - Strictly gated to `alphabet="rna"` (`A_dim == 4`), combining 0.25/nt overflow-safe McCaskill partition-function folding (finite on 195-bp pure-GC inverted repeats inside `MAX_SPAN = 400`), symmetric outer+inner Watson–Crick + wobble helix transition stacks (`RnaHelixCTMC`), balanced file-scope `fp-contract=off` pragmas, and consensus secondary-structure template refinement.
  - On matched 1x L4 vs. v1.17.0: `Rfam ncRNA` (20) rises to **0.8959 / 0.6999** (+1.54 pp TC), `Rfam69` (64) rises to **0.8569 / 0.2874** (+1.41 / +3.76 pp, ColExp 1.7375 to 1.1674), and `Rfam Large N >= 700` (19) rises to **0.8815 / 0.2635** (+1.27 / +4.45 pp, ColExp 1.7499 to 1.1149), trading RNA wall time and memory for base-pair folding while keeping 100% bit-exact protein & DNA MSA parity vs. v1.17.0 and **0/180** false homology calls on L4 negative controls.
- **Zero-dependency PBX v1 (`.pbx`) ingestion (`_pbx.py`, `engine.py`, `cli.py`, `__init__.py`):**
  - Pure `numpy` + Python stdlib PBX v1 binary reader (`PbxReader`, `PbxError`, `is_pbx_source`, `read_pbx_profiles`, `select_expressed_from_pbx`) supporting local paths and HTTP(S) Range URLs, CRC-32 and shard-index bounds verification, fast `cluster_sums` extraction, deflate-raw gene-shard fallback without `scipy` or `zstandard`, legacy held-back block filtering, scale-invariant 4-state quartile discretization for `cladon tree data.pbx [--pbx-group-by cluster]`, and `--pbx-filter` expressed-gene FASTA filtering in `align`/`align_and_tree`.
- **Calibration & safety fixes (`cladon_phylo_core.hpp`, `cladon_branch_support.hpp`, `io.py`, `engine.py`, `cladon_cuda_drv.hpp`, `encoder.py`):**
  - Hoists `--indel` auxiliary log-likelihood outside the rate-block loop (single evaluation) and draws independent sequence-pattern (`M_seq`) and indel-pattern (`M_ind_eff`) deterministic SplitMix64 Walker-alias RELL replicates without inflating sequence variance.
  - Evaluates unconditional 5-branch profiled local NNI branch supports on CPU and CUDA (`0/145` star-tree FP95; `0/56` `dna_59` seed flips).
  - Updates `detect_coding_orf` to filter testable sequences (`>= 20` internal codons) before denominator checks and pair out-of-frame stop contrast with 1st-order Markov dinucleotide stop probability when alternate frames are open (handling `< 63`-nt fragments, high-GC coding exons, pseudogenes, and TA/TG-suppressed non-coding DNA).
  - Canonicalizes reference row order and uses a single `log(col_occ)` occupancy transition prior (removing double occupancy emission scaling) in `add_to_alignment`.
  - Adds actionable `device="cuda"` driver/library fallback diagnostics and permanent regression suites (`tests/test_v1190_calibration_and_safety_invariants.py`, `tests/test_v1190_cuda_tree_megascale.py`, `tests/test_v1190_rna_covariance_model.py`, `tests/test_pbx_ingestion.py`).

## [1.17.0] - 2026-12-27

### Added & Changed
- **Zero-PyTorch, zero-`nvcc` native 8-architecture NVIDIA GPU acceleration (`cladon_cuda_drv.hpp`, `cladon_esm35_cuda.cu`, `cladon_esm35_cuda_host.hpp`, `cladon_msa_cuda.cu`, `cladon_msa_cuda_host.hpp`, `cladon_phylo_cuda_driver.cpp`, `cladon_phylo_cuda_kernels.cu`, `encoder.py`, `engine.py`, `setup.py`, `build_native.py`):**
  - Bundles three compressed 8-architecture (`sm_80, sm_86, sm_87, sm_89, sm_90, sm_100, sm_120 + compute_120`) CUDA Driver API fatbins (`cladon_esm35_cuda.fatbin`, `cladon_msa_cuda.fatbin`, `cladon_phylo_cuda.fatbin`) plus `-Wl,-Bsymbolic` `libcladon_tree_<hash>.so` inside Linux wheels (`70.89 MiB` wheel; `0` `.so` files in `sdist`; `0` `libcudart`/`libcublas`/`libcuda`/`torch` link dependencies), loaded lazily via `dlopen("libcuda.so.1")` with `0` VRAM allocated on CPU runs and clean `UserWarning` CPU fallback on missing/unsupported GPUs.
  - **Sub-`cuBLAS` GPU `CladonESM35`:** Double-buffered `cp.async` 128x64x32 WMMA GEMM with fused bias/residual/GELU epilogues, fused RoPE + FP16 QKV packing, Tensor-Core FlashAttention-2, non-aliasing final LayerNorm and output heads, pinned DMA with pageable fallback, monotonic `offsets` validation, and `0.0` batch/permutation drift.
  - **Full-GPU Unified Recursive MSA:** Batched FP32 32x32 register-tiled GEMM, occupancy-weighted Jacobi-Sinkhorn EBA + Karlin-Altschul scaling (matching CPU EM DNA scaling), and 64-row strip-checkpointed Q31.32 anti-diagonal Pair-HMM, Template-HMM, and EM wavefront kernels with disjoint checkpoint reads (exact for all lengths including `L % 64 in (1, 2)`), pre-sized zero-initialized GPU arena (zero mid-chunk reallocation), and per-call `use_gpu_msa` isolation (thread-safe under concurrent `device="cuda"` and `device="cpu"` calls).
  - **Zero-`nvcc` Bit-Exact `TreeEngine<S>` GPU Phylogenetics:** Runs bit-for-bit identical `TreeEngine<S>` ML tree search on bare-driver NVIDIA GPUs without `nvcc` (`dna_404` 22.39 to 7.25 s / **3.09x**, `dna_500` 3.53 to 1.71 s / **2.06x**, `prot_64x800` 7.40 to 4.24 s / **1.75x**, exact identical log-likelihood and Newick).
  - **Matched 1x L4 GPU vs. v1.16.0 (PyTorch 2.6 + cuBLAS + CPU MSA; `torch` never imported in v1.17.0):** Cold start **11.85x** faster (4.575 to 0.386 s, 3,968.2 to 531.6 MB combined Host+VRAM, **7.46x** lower); `extHomFam 1000` (121) **4.18x** faster (2,127.25 to 508.75 s, +0.09/+0.06 pp SP/TC, 6,130.7 to 1,889.5 MB); `Balifam 1000` (56) **4.44x** faster (1,079.74 to 243.06 s, 0.8992/0.6604 to 0.8981/0.6584, 6,020.7 to 1,942.5 MB); `Balifam 100` (59) **2.93x** faster (343.38 to 117.20 s, 0.9096/0.6855 to 0.9093/0.6837, 5,352.6 to 998.2 MB); `extHomFam 100` (121) **2.80x** faster (694.33 to 247.95 s, 0.8249/0.6852 to 0.8248/0.6851, 5,434.2 to 949.4 MB); `BAliBASE 3 RV11 + 5 large BBs` (43) **2.90x** faster (510.59 to 176.28 s, exact TC 0.5597, 5,916.0 to 1,150.0 MB); `Mattbench superfamily` (225) **1.37x** faster (224.64 to 163.93 s, 4,493.1 to 820.2 MB); `Mattbench twilight` (34) **1.27x** faster (19.48 to 15.31 s, +0.014 pp SP, 4,007.0 to 739.5 MB); `N = 8,121` (`L = 129`) 27.80 to 22.67 s (exact 129 == 129 columns, 5,934.5 to 2,132.0 MB, 0.0 permutation drift, 0/6 GPU MSA null guards with 1.000x column expansion); GPU null calibration **0/100** `unrelated_cath_100`, **0/60** `shuffled_60`, **0/20** `tandem_20`, and **1/40** `gpu_iid40` (total 1/220 = 0.45%, 5.27x lower combined RAM).
  - **CPU parity & constants:** Zero regressions on matched 16-vCPU CPU (`Balifam 100` 0.9091/0.6828 exact, `Mattbench twilight` 0.4071/0.2800 exact, `Rfam ncRNA` 0.8948/0.6845 exact, `prot_N256` `col_exp 1.000` exact, `0` VRAM allocated); adds `tests/test_zero_torch_cuda.py` and `tests/test_gpu_msa_wavefront.py`.

## [1.16.0] - 2026-12-27

### Added & Changed
- **Unified scale-free recursive MSA (`cladon_unified_msa.hpp`, `cladon_pair_engine.hpp`, `cladon_native.cpp`, `cladon_msa_core.hpp`, `engine.py`):**
  - Deletes `cladon_plan7_kernel.hpp` (-2,326 lines) and legacy unused `run_isotonic_seriation`, `run_sparse_consistency`, `mea_dp_align_banded`, `transpose_sparse`, and `pava_monotone_unit_step` from `cladon_msa_core.hpp` (plus unused `_betacf` in `engine.py` and unused `acc_tasks` in `cladon_cuda.hpp`), replacing the `N <= 36 / <= 256 / > 256` progressive/Plan-7 ladder with one unified recursive solver.
  - Hardens the binary64 row-scaled Pair-HMM & Template-HMM engine with `max_span >= 450.0` log-space fallbacks, unconditional per-row `0x1p-800` subnormal guards, NaN-propagating `top8`/`vmax_nan`, direct lane-wise `<= 1.001` checks, canonical `A >= B` tiled symmetry, and exact backward `|log_z_bwd - log_z| <= 1e-4` fallback; restores exact exhaustive `720`-element `S_6` enumeration (`R = 719`) at `K = 1` in `cladon_score_forward_block_null`.
  - **Matched 1x L4 GPU vs. v1.15.0 (default `Cladon().align()`, 8 threads):** `extHomFam 100` (121 families) **+2.62 pp SP / +3.64 pp TC** (0.7986 / 0.6488 to 0.8249 / 0.6852, **1.99x** faster 1,354.4 to 681.8 s, -482 MB combined Host+VRAM alloc / -262 MB reserved); `Balifam 100` (59 families) **+0.94 / +3.55 pp** (0.9002 / 0.6500 to 0.9096 / 0.6855, **2.75x** faster 912.3 to 331.7 s, -797 MB alloc / -932 MB reserved); `extHomFam 1000` (121 families) **+1.48 / +2.00 pp** (0.7964 / 0.6487 to 0.8112 / 0.6687, -155 MB combined reserved, 1,375.2 to 2,078.4 s / 0.66x GPU wall); `Balifam 1000` (56 families) 0.8988 / 0.6637 to 0.8992 / 0.6604 (-215 MB combined reserved, 645.1 to 1,046.1 s / 0.62x GPU wall); multi-domain `BB40002` **+42.11 pp TC** (0.5263 to 0.9474); `BAliBASE 3 RV11` (38) 0.8017 / 0.5846 to 0.7886 / 0.5613 (**1.15x** faster 87.9 to 76.3 s, 36/38 hom); `Mattbench superfamily` (225) 0.7013 / 0.4643 to 0.6946 / 0.4592 (-339 MB combined reserved, 156.8 to 175.7 s); `Mattbench twilight` (34) 0.4082 / 0.2832 to 0.4068 / 0.2800 (hom recall **7/34 to 9/34**, 6.82 to 16.14 s GPU wall).
- **Zero-PyTorch native C++20 multi-ISA `CladonESM35` CPU encoder (`cladon_esm35_cpu.hpp`, `encoder.py`, `cladon_native.cpp`, `engine.py`):**
  - Unpacks the bundled `cladon_esm35.pt` PKZIP archive with strict restricted-unpickler security and bounds checks (path-traversal ban, `data.pkl <= 32 MiB`, per-storage `<= 512 MiB`, total `<= 2 GiB`, little-endian check, bounded zip reads, strict non-bool/non-negative offset/shape/stride bounds), lock-free immutable `std::shared_ptr<const ESM35Model>` weight snapshots, C++17 aligned allocation, `static thread_local` scratch reuse (including opt-in `CLADON_ESM35_BF16=1`), `#ifdef _OPENMP`-guarded raw `-Wall -Wextra -Werror` builds, and universal `FP16->FP32` default (`0/10` cross-ISA flips, `0.0000` max |dz| across Scalar == AVX2 == AVX-512; PyTorch numerical parity verified live).
  - **Matched 16-vCPU CPU vs. v1.15.0 PyTorch-CPU (`torch` not imported in v1.16.0):** `Balifam 100` **2.33x** faster (599.9 to 257.0 s, **1.72x** lower Host RAM 1,626.7 to 947.6 MB, +0.88 / +3.28 pp); `Balifam 1000` **1.70x** faster (1,663.6 to 976.4 s, -150 MB Host RAM); `Mattbench twilight` (34, exhaustive `S_6` at K = 1) **1.57x** faster (9.05 to 5.76 s, **2.35x** lower Host RAM 431.7 to 184.0 MB, hom recall 7/34 to **9/34**); `BAliBASE 3 RV11` (38) **1.31x** faster (45.82 to 35.00 s, 36/38 hom); `N = 4,000` proteins (L = 170) **2.37x** faster (118.64 to 50.11 s, -219 MB Host RAM); `Rfam ncRNA` (20) **1.78x** faster (5.05 to 2.83 s, +0.10 / +1.24 pp); IID `prot_N256` (`cpp_lite`) **34.26x** faster (39.64 to 1.16 s) and **22.84x** lower RAM (4,064.2 to 178.0 MB, `col_exp 47.59x -> 1.000x`; 117.2 MB at 4 threads); homologous `dna_N280`/`N1000`/`N4000` 1.41–2.00 to 1.66–8.22 s (-3 to -6 MB RAM).
  - **Null calibration:** `0/100` `unrelated_cath_100`, `0/60` `shuffled_60`, `0/20` `tandem_20` on both CPU & GPU; `1/50` CPU IID & `3/40` GPU IID (`0/10` `prot_N1024` on both) with exact `1.000x` `max_col_exp` across all 90 IID matrices and `0/145` star-tree FP95.

## [1.15.0] - 2026-12-26

### Added & Changed
- **Unified `TreeEngine<S>`, native column compression & bit-exact GPU reductions (`cladon_tree_engine.hpp`, `cladon_tree_search.hpp`, `cladon_parsimony.hpp`, `cladon_cuda.cu`, `cladon_cuda.hpp`):**
  - Replaces `RatioEngine` and `cladon_spectral.hpp` with a unified continuous-arm `TreeEngine<S>` (`Grid` retired), native prefix-radix column-multiplicity compression (`cladon_column_classes`), phase-overlaid per-worker arenas with OpenMP worksharing across all logical bins under `OMP_THREAD_LIMIT` short teams, and 4-way bit-exact `Plain == AVX2 == AVX-512 == CUDA` reductions (including GPU `whole()`, `slopes_at_zero()`, `Resampling::sum()`, and on-GPU FP64 block reductions).
  - **Matched 8-core CPU speedups & RAM reductions vs. v1.14.1:** `sim_1000taxa` (protein) **5.27x** (13.32 to 2.53 s, 151.7 to 124.8 MB RSS, -17.7% RAM, 0 FP95); simulated alignments (44 trees) **2.47x** (93.22 to 37.79 s, 286.0 to 168.3 MB max RSS, -41.2% RAM, nRF 0.06757 to 0.06730, +6 TP95, 0 FP95); empirical alignments (12 trees) **1.59x** overall (1,182.15 to 742.38 s, +50.53 mean LL, 949.9 to 788.3 MB max RSS: `dna_354` **4.12x**, `dna_500` **3.78x**, `dna_404` **3.31x** [36.87 to 11.14 s, -46.6% RAM, +5.78 LL], `dna_994` **3.15x** [-45.5% RAM], `prot_140` **2.60x**, `dna_150` **2.52x**, `dna_218` **2.46x** [+10.02 LL], `dna_128` **2.40x**, `dna_125` **2.37x**, `dna_59` **1.94x**, `dna_101` **1.76x** [+23.04 LL], `prot_94` **1.53x** [1,095.54 to 714.59 s, -17.0% RAM, +567.39 LL]); simulated 32-taxon trees (100 trees) **1.29–1.74x** (+3 net TP95, 0 FP95); `star_tree` (20 nulls) **1.25x** (0 FP95); matched 4-thread CPU `dna_404` **3.32x** (96.10 to 28.91 s, -39.0% RAM), `prot_140` **3.22x**, `dna_150` **3.09x**, `dna_59` **2.58x**.
  - **Matched 1x L4 GPU speedups vs. v1.13.0/v1.14.1 1x L4 (`100%` `CPU == CUDA` bit-exact across all 8 empirical and scaling trees and all 11 CUDA tests):** `silva_10000` **1.37x** (103.3 to 75.17 s, 607.3 MB host RAM vs. 969 MB in v1.13.0/v1.14.1; GPU VRAM not separately re-logged; compared against v1.13.0/v1.14.1's identical-phylogeny 1x L4 times), `silva_5000` **1.46x** (41.9 to 28.72 s, 450.8 MB host RAM), `ATP-synt_3000` **1.16x** (40.1 to 34.70 s, 444.8 MB host RAM), `dna_404` **1.06x** (7.8 to 7.36 s, 363.4 MB host RAM).
- **Deterministic seed-free cubic-Weyl fixed-length branch supports & `MAX_PLACES = 64` retirement (`cladon_branch_support.hpp`, `cladon_tree_search.hpp`):**
  - Replaces pseudo-random Walker-alias/Poisson resampling and the fixed `MAX_PLACES = 64` rival cap with deterministic fixed-length multinomial Rosenblatt quadrature driven by non-resonant cubic-Weyl permutations and an adaptive rival frontier (`0/56` `dna_59` seed flips across 5 seeds; `0` flips across 7 seeds on 60-taxon DNA; `0/9,884` FP95 across 12 random DNA and protein matrices up to `N = 4,000`; exact `orig == row_shuf == col_shuf == dna_rc` on CPU and CUDA). Retires `MAX_PLACES = 64`.
- **Unified orientation-preserving `S_6^K` product-group homology calibration (`cladon_native.cpp`, `engine.py`):**
  - Deletes dead `mode == 1`, `forward_logz_block_perm`, `_student_t_sf`, `_reg_inc_beta`, legacy 2D Legendre detrending, and the `k < 4` / `k >= 4` / `> 4M` regime paths, replacing them with ONE unified finite product-group `S_6^K` permutation test across all `N >= 2` and all sequence lengths (zero re-encoding, 1D per-sequence degree-3 Legendre `q3`/`qp` detrending, off-diagonal Karlin-Altschul scaling, unified `H = 256` band, zero-frameshift phase-matched domain-seam reset, flat OpenMP `(idx, slot)` parallel schedule, and `double*` stats).
  - Cuts `CladonESM35` negative-control false positives to **0/100** on `unrelated_cath_100` (down from 4/100 in the v1.11.0–v1.14.1 identical-homology-engine baseline), **0/60** on `shuffled_60`, **0/20** on `tandem_20` (down from 14/20 in v1.11.0–v1.14.1), and **0/10** on IID `prot_N1024` & `prot_N64` (3/40 across `N = 64, 256, 512, 1024`; total 3/220 = 1.36% at alpha = 1.0%) while lifting `BAliBASE 3 RV11` homology detection **30/38 to 36/38** at exact 0.0000 SP/TC/ColExp parity (85.73 to 86.74 s on 1x L4; `Mattbench twilight` 2.30 to 5.35 s, `rfam_ncrna` 5.31 to 8.56 s, and homologous `dna_N280`/`N1000`/`N4000` 0.95–1.73 to 1.86–2.64 s trade +1–3 s for exact finite-group calibration).

## [1.14.1] - 2026-12-26

### Added & Changed
- **Accelerated MSA scoring, Pair-HMM, consistency, and traceback kernels (`cladon_msa_core.hpp`, `cladon_native.cpp`):**
  - Replaces scalar log-space Pair-HMM inner loops on `L1 * L2 <= 2.5M` pairs with a runtime-dispatched (portable x86-64 scalar + AVX2) row-scaled binary64 5-state bi-affine Forward-Backward (`run_biaffine_pair_hmm_flat`) storing normalized `[0, 1]` forward rows in binary32 (`float`) with exact IEEE-754 combined vertical+horizontal dynamic-range guards delegating extreme/competing-domain score matrices to exact log-space checkpointed Forward-Backward.
  - Adds runtime-dispatched 4x4 register-blocked AVX2 FP64-accumulated GEMM (`msa_gemm_nt`, 0.0-ULP transpose-commutative, zero FMA), factored profile-profile GEMM, packed `uint16_t` Viterbi traceback, 2-row rolling MEA DP, incremental `delta_eas`, adaptive `L2_r <= 2048` / `O(nnz)` `run_sparse_consistency`, and bounded RAII `thread_local` scratch trimming (`fI1..fD2` released immediately after Gap-EM; `fM`/`tmp_g3`/`tmp_gp` trimmed).
  - **Paired speedups vs. v1.13.0 under default `Cladon().align()` (`run_null_calibration=True`, 8 cores, zero FMA in portable & x86-64-v3, O2 ASan/UBSan clean):** `rfam_ncrna` (20 families, CPU) **3.33x** faster (12.75 to 3.83 s, exact 0.0000 SP/TC/ColExp, +9.7 MB RSS); `rfam69` **2.29x** (251.38 to 109.78 s, +0.19 pp TC, -0.05 pp SP, +77.2 MB RSS); `Mattbench twilight` (`CladonESM35`, L4) **1.55x** (6.37 to 4.11 s, exact 0.0000 SP/TC/ColExp, -2.0 MB RSS); `BAliBASE 3 RV11` (`cpp_lite`, CPU) **1.54x** (59.07 to 38.28 s, +0.004 pp SP, +35.4 MB RSS); `Balifam 100` **1.26x** (1,023.46 to 811.30 s, -0.005 pp SP, +26.1 MB RSS); `Balifam 1000` **1.15x** (680.58 to 592.41 s, +0.001 pp SP, +33.8 MB RSS); IID `prot_N256` (`cpp_lite`) **1.64x** (13.99 to 8.51 s, 701.1 to 698.0 MB RSS; 595.6 MB at 4 threads); `dna_N280`/`N1000`/`N4000` **1.87–2.48x** (+2.6–3.8 MB RSS); small-N `BAliBASE 3 RV11` (`CladonESM35`, L4) 55.23 to 57.32 s (0.96x, -0.005 pp SP, +49.8 MB RSS).
- **Defensive hardening & cleanups (`cladon_cuda.cu`, `cladon_branch_support.hpp`, `build_native.py`):**
  - Widens 32-bit `r * v.p + j` / `j / 16 * 4 + r` index arithmetic in `cladon_cuda.cu` and `c * NCOLS` in `cladon_branch_support.hpp` to `size_t`, cleans stale `libcladon_tree_*.so` libraries on rebuild in `build_native.py`, and preserves `v1.13.0`'s exact log-space `forward_logz_block_perm` homology test unchanged.

## [1.13.0] - 2026-12-25

- **Optional bit-exact CUDA GPU phylogeny acceleration (`cladon build-native --cuda-tree`):** Offloads Gamma-4 ML search and distant-rival branch supports onto NVIDIA GPUs with zero CUDA runtime dependency in the portable CPU wheel and 100% bit-for-bit parity (`loglik`, `gamma_alpha`, topology, branch lengths, and supports) between v1.13.0 CPU and CUDA across all tested empirical alignments (`dna_59`, `dna_150`, `prot_140`, `dna_404`), gap-trimmed scaling/speed fixtures (`ATP-synt_3000`, `aabp_4000`, `ace_4000`, `silva_5000`, `silva_10000`), shuffle/RC/6-seed invariants, and structureless nulls. Achieves 3.6–13.4x speedups on a single L4 GPU vs. v1.12.0 8-core CPU (`ATP-synt_3000` 13.35x: 535.1 -> 40.1 s at 0.66 GiB VRAM; `dna_404` 10.08x: 78.3 -> 7.8 s at 0.56 GiB VRAM; `silva_10000` 9.70x: 1,002.9 -> 103.3 s at 1.39 GiB VRAM and -8.8% host RAM; `silva_5000` 9.34x: 391.4 -> 41.9 s; `silva_20000` 8.62x: 2,582.0 -> 299.5 s at 2.45 GiB VRAM and -18.8% host RAM [1.788 -> 1.452 GB]; `prot_140` 8.12x; `ace_4000` 7.81x; `aabp_4000` 6.02x; `dna_150` 4.19x; `dna_59` 3.63x). Under `device="auto"`, trees with `N * M < 16,384` stay on CPU, and CUDA out-of-memory errors fall back non-stickily to CPU for that call only.
- **Pure-CPU phylogeny acceleration:** Adds runtime-dispatched 8x16 AVX2 `Resampling` GEMM (`resample_gemm_full`, keeping `struct Resampling` 100% ODR-identical between CPU and CUDA without allocating a duplicate integer `counts` array on CPU), derivative-free site likelihood kernels (`move_kernel<false>` / `interchange_kernel<false>`), `near_end_hat` leaf specialization, flat gap-ascent indexing, and narrow-site OpenMP chunking (`split_pass_chunks`), with zero FMA instructions (`portable` and `x86-64-v3`). Measured 8-core CPU wall vs. v1.12.0 across empirical trees and gap-trimmed scaling fixtures: `ATP-synt_1000` 1.27x (-9 MB RSS), `ATP-synt_3000` 1.17x (-52 MB RSS), `silva_10000` 1.12x (+3 MB RSS), `silva_5000` 1.05x (-24 MB RSS), `dna_404` 1.04x (+21 MB RSS from float32 resampling panels vs. v1.12.0's compact integer counts), `ace_4000` 1.00x (-33 MB RSS), `prot_140` 0.99x (+3 MB RSS), `dna_150` 0.98x (+3 MB RSS), and `aabp_4000` 0.90x single-run (-8 MB RSS). Unifying CPU and CUDA masked/gap-tip row sums in sequential binary32 introduces a ~1e-7 rounding shift relative to v1.12.0 (`<= 1.6e-7` LL on `dna_59`, `dna_150`, `prot_140`, `aabp_4000`, `ace_4000`, and symmetric borderline SPR tie-breaks on large trees: `+3.43 LL` `silva_20000`, `+0.93` `silva_5000`, `+0.57` `dna_404`, `-0.60` `silva_10000`, `-4.28` `ATP-synt_3000`, net `+0.04 LL` across 10 trees) while guaranteeing exact v1.13.0 CPU == CUDA bit-identity.
- **Bit-exact per-pair `> 4M`-cell long-protein MSA caching:** Caches exact tiled Jacobi-Sinkhorn EBA duals (`O(L1 + L2)` memory) inside `SharedEdgeChannels` once per `> 4M`-cell protein pair across Gap-EM rounds and scoring passes, speeding long default-encoder proteins 1.30–1.89x (`sim_8x2100` 45.3 -> 34.2 s, 1.33x; `sim_8x3000` 99.2 -> 76.1 s, 1.30x; `sim_2x5000` uncalibrated 33.9 -> 17.9 s, 1.89x) with bit-identical alignments and unchanged peak RAM.
- **Zero new internal constants:** Open tracked constants remain 14 (unchanged from v1.12.0).

## [1.12.0] - 2026-12-24

- **1-Step Symmetric Jacobi Asymmetric-Capacity Log-Sinkhorn EBA & Local 3-Mer Diagonal Shannon EVT Weighting (`_W_EMB = 2.0` retired):** Replaces fixed `_W_EMB = 2.0` with a local per-pair centered 3-mer diagonal extreme-value Shannon channel weight `w_emb* = ln(1 + sum_er/d1 + sum_ec/d2)` over bit-exact transpose-symmetric Jacobi Log-Sinkhorn de-crowded EBA matrices, with exact 64-row tiled `O(M2)`-RAM parity above 4M pairwise cells and exact 64-row-tiled equivalence inside Myers-Miller above 32M cells (18/18 bit-exact dense vs. linear protein parity).
  - **Pure-CPU fallback encoder (`cpp_lite`):** Lifts full `BAliBASE 3` (386) +2.17 pp SP / +4.35 pp TC (`0.8552 -> 0.8769 / 0.5316 -> 0.5751`), `Mattbench 34` +1.63 / +0.96 pp (`0.3082 -> 0.3245`, 1.61x faster), and `Balifam 100` (59) +0.68 / +0.11 pp (`0.8487 -> 0.8555`, `BAliBASE 3` ~4% faster, `Mattbench` 1.61x faster, `Balifam 100` tied in balanced order).
  - **Default `CladonESM35` encoder:** Lifts full `BAliBASE 3` (`0.9107 -> 0.9113`), `HOMSTRAD` (`0.8588 -> 0.8591`), `Balifam 100` (`0.8999 -> 0.9003`), and `Mattbench 34` +0.77 / +0.94 pp (`0.4005 -> 0.4082`), while keeping all 195 large families essentially unchanged overall (+0.10 pp; `ehf5000` +1.29 / +0.88 pp, `ehf10000` +1.51 / +0.83 pp, `balifam1000` +0.19 / +0.62 pp; 8/195 drop > 5 pp vs. 9 gaining > 5 pp). Exact 4-pass tiled scoring above ~2,000 residues (`> 4M` cells) runs ~1.5x longer at default settings (up to 1.9–9.9x with homology calibration off on 2k–34k-aa pairs) while lifting long-pair SP (+0.52 pp `CladonESM35`, +1.94 pp `cpp_lite`) at equal RAM, while tightening `CladonESM35` structureless random null widths across sizes (`N = 32`: `1.656 -> 1.053x`, `N = 1,000`: `1.422 -> 1.294x`, `N = 4,000`: `2.800 -> 1.329x`) in 1.34-1.54x less time with 0 false calls.
- **Adaptive Null-Drift Time & Short-Branch Crossover:** Replaces `(A_dim == 4) ? (0.5 * t_near) : t_near` with universal 1-nat Karlin-Altschul null-drift inversion `D_KL(pi x pi || P_t) = 1.0` across all alphabets (`ctmc_unit_nat_null_drift_time`), and replaces the `0.02f` Taylor-2 short-branch crossover in `RatioEngine::flow` with the derived IEEE-754 binary32 3rd-order Lagrange remainder bound `(6 * eps_f32)^(1/3) = 0.0089431f`. Uses a 3-residue diagonal smoothing window and 1.0-nat KL drift target.
- **Zero-RAM Pure-CPU Acceleration (`cladon_encoder.hpp`, `cladon_ratio_engine.hpp`, `cladon_plan7_kernel.hpp`):** Adds runtime-dispatched AVX2/AVX-512 register-blocked `ResidueMatrix` in `cladon_encoder.hpp` (3.0–3.9x faster pure-CPU `cpp_lite` encoding, 0-bit diff, 0 FMA); adds zero-RAM `Ui[i * L + S]` leaf eigen-projections, quartet leaf `Q` pick, and fused `multiply2` speeding pure-CPU phylogenies ~1.0–1.24x across 140–1,000-taxon alignments (1.06x warmed-up `dna_150`, 1.20x `prot_140`, 1.04x `dna_404`) with identical or better log-likelihood on the measured small/medium alignments and zero extra heap RAM; vectorizes 4x4 `3Di`/`PSSM` Plan-7 projections.
- **Myers-Miller Original-Orientation Acceptance & Code Cleanup:** Runs Step-2 homology acceptance inside `try_bka_merge_linear` in the original `(PA, PB)` orientation while keeping `O(min(m, n))` RAM, removes dead legacy EBA loops in `cladon_msa_core.hpp`, and adds `-O3` bit-exact transpose, shifted `>4M` tiled parity, and `ResidueMatrix` edge-length unit tests.

## [1.11.0] - 2026-12-24

- **Large-N subfamily-kernel Plan-7 MSA & adaptive Karlin-Altschul insert alignment (`cladon_plan7_kernel.hpp`, `cladon_msa_core.hpp`, `cladon_native.cpp`, `engine.py`):** Replaces fixed-backbone Plan-7 projection and the `K_b <= 256` insert-packing ceiling with a coherence-weighted homology-cubed backbone (`L * c_soft^3`, retiring the `0.65 * median_len` length cutoff), empirical-Bayes variance-shrunk subfamily kernels (`sigma0^2 = 1 / D_sk`), and progressive Karlin-Altschul (FWER 0.05 with Gartner-Ellis block-cumulant scaling) insert-bucket alignment across arbitrary `K_b` (using exact Myers-Miller linear-space bi-affine alignment above 32M cells with exact tiled scoring and the shared dense acceptance test, achieving 0.9971 recall on 5,900-bp shared insertions vs. 0.9896 in v1.10.0 and 0.9970 on 2-carrier repeat-bearing inserts vs. 0.9637). Across 177 `N ~ 1,000` protein families (extHomFam 1000 and Balifam 1000), lifts mean SP by +5.82 pp over v1.10.0 (0.7717 to 0.8299, TC 0.5985 to 0.6545; narrower mean width 4.98 to 4.41x) and +6.02 pp over FAMSA2 (0.7697); lifts `ehf5000` (12 families) by +11.93 pp over v1.10.0 (+4.00 pp over FAMSA2, 0.7765 SP), `ehf10000` (6 families) by +8.63 pp (+6.86 pp over FAMSA2, 0.7283 SP), 15% multi-domain carriers (+3.09 pp ESM35, +6.96 pp `cpp_lite`), and 69 Large-N `rfam69` ncRNAs (0.8337/0.2469 to 0.8350/0.2538, narrower mean width 2.65 to 2.60x), while preserving 499/499 bit-exact Small-N alignment parity and keeping polyubiquitin and tandem-repeat protein homology calls intact.
- **Long-genome memory efficiency, concurrency & v1.10.0 polish (`cladon_native.cpp`, `cladon_ratio_engine.hpp`, `encoder.py`):** Cuts 9,700-bp viral genome peak RAM by 29% (7.138 to 5.089 GB) at equal partial-end recall (0.9999) and lifts 5,900-bp shared insertion recall from 0.9896 to 0.9971, synchronizes lazy isotonic seriation inside parallel refinement via `std::call_once`, caps the parallel refinement window to 1 for large `M * N > 65,536` alignments (preventing the 3x refinement memory jump on small sets of long genomes like `12 x 30 kb`, keeping peak RAM near `v1.10.0` at roughly the same wall time (2.05 vs. 1.90 GB on paired runs)), uses stable length sorting in `encoder.py`, deletes 490 dead lines of `cladon_profile_hmm_project`, and normalizes `move_kernel` vectors in `cladon_ratio_engine.hpp` (bit-exact with v1.10.0 on real trees). Fifteen open internal constants are now tracked honestly (`0.65 * median_len` retired; 6 audited sensitive constants added: `MAX_BLK = 12`, merge attempts `>= 3`, `c_soft^3` exponent `3`, `MIN_INS_LEN = 4`, `0.08` diagonal exclusion, and `[0.15, 4.5]` beta limits).

## [1.10.0] - 2026-12-23

- **Unified Gamma-4 ML tree search across every alignment size (`cladon_ratio_engine.hpp`, `cladon_tree_search.hpp`, `cladon_tree_fusion.hpp`, `cladon_pathml.hpp`, `cladon_native.cpp`):** Replaces the legacy size-capped PathML and post-cap `Gamma2`/`CAT20` fallbacks with one single Gamma-4 ML NNI/SPR + subtree-fusion search for all default DNA and protein alignments (`N >= 3`; net -600 lines in `src/`, `--c20` and `--indel` unchanged). Lifts 30 paired small/medium alignments by +67.39 mean IQ-TREE 3 `-te` LL in 2.68x less wall time (2,151.6 to 801.4 s; finishes 3 additional 2,000-taxon protein families that timed out at 900 s in v1.9.0), lifts 15/15 large alignments (`4,000–10,000` taxa) by +689 to +139,037 LL (cutting `SILVA 5k–10k` RAM 1.46–2.50x), and lifts `SILVA 20,000` by +115,781.2 LL (-2,430,838.6 to -2,315,057.3) at 1.94x lower peak RAM (3.443 to 1.773 GB; 483.3 to 1,558.2 s).
- **Bootstrap-calibrated distant-rival branch supports (`cladon_branch_support.hpp`, `cladon_tree_search.hpp`):** Evaluates rival placements within the derived resample-extremum bound `sqrt(2 ln 1112)` (bounded by an `O(N)` per-subtree cap of 64) with coupled branch-length ascent and resampled zero-length slopes. Across 16 full 100-replicate bootstraps (`6,708` splits), high-confidence splits (`>= 0.95`) contradicted by `< 70%` bootstrap drop 99.3% (144 to 1), `< 50%` drop 100% (85 to 0), MAE vs. full bootstrap drops 2.66x (0.1905 to 0.0717), and `>= 90%` bootstrap recall rises (1,942 to 1,985). Across 9 simulated regimes, `sim_10000` nRF improves 0.08543 to 0.07792 (+817 true splits at 0 false), `sim_1000` improves 0.08927 to 0.08325 (ahead of FastTree 2), and every homogeneous structureless null (`N = 16` to `10,000` DNA and `4,000` protein, plus `30–85%` invariant+noise nulls) yields 0 false splits at `>= 0.95` (honestly trading longer wall time on structureless noise and +0.01–0.23 GB RAM on 4k proteins).
- **Numerical & whole-genome hardening:** Exponent-safe, subnormal-safe, dead-rate-gated candidate ratios with out-of-line small-branch Taylor-2 flow (`|r*t*min_lam| <= 0.02`) + clamped `expm1` spectral flow (0/400 negative probabilities on LG at `rt = 1e-7..1e-5`; `0.009` LL mean error on 40x1M-site proteins), length-scaled branch floor `min(1e-7, 0.01 / M)` propagated through `fit`/`round`/`Differences` with dimensionless `orig_slope <= 0` support (preserving exact `1 - exp(-k)` support `[0.6484, 0.8660, 0.9532, 0.9820, 0.9973]` on `L = 10 Mb` & `24 Mb` whole genomes), exact disconnected-forest gap marginalization, projected Gamma `alpha in [0.02, 1e6]`, rejecting impossible `-INFINITY` proposals cleanly instead of aborting, decimal Newick branch formatting down to 10 digits for `< 1e-4` edges, and `CLADON_SUPPORT_SEED`-driven `O(P)` escape resampling (note: changing `--seed` now reseeds search escape as well as support resampling, shifting final LL by 2–36 units on large alignments).
- **Upstream cleanups & community PR #16 (Kevin Rajan / `@kvnloo`):** Preserves PR #16 (`a11e7f09`, keeping `U` in auto-ORF alignments of minus-strand coding RNA), skips unused `setup_internal_indels` when `use_indel_model=False`, deletes dead `Data::count`, deletes magic `tie_gap_open = -1e-4f` from banded MEA DP (altering tie-breaking on a small subset of alignments while maintaining or improving SP/TC across all 9 paired open MSA suites, 1,652 families: Balifam 1000 0.8980/0.6597 to 0.8986/0.6607), and retires the old PathML Phase-0 `0.5 * log(m)` switch.

## [1.9.0] - 2026-12-22

- **PathML Gamma4 DNA admission raised to `N <= 8,000` (`src/cladon/_native/cladon_native.cpp`):** Extends boost-free tiled PathML Gamma4 search from `N <= 6,000` to `N <= 8,000` DNA (replacing legacy Gamma2; `pml_mat_bytes <= 96 MiB` and `pml_work_bytes <= 1,536 MiB` keep protein cleanly bound at `~2,790`), lifting `SILVA 7,000` by +40,992.1 LL (+4,418.3 LL vs. FastTreeMP; pre-PR-#14 -1,039,798; 763.20 s, 1.357 GB) and `SILVA 8,000` by +30,951.1 LL in 547.06 s (single run; earlier pre-PR-#14 run 850.3 s; +4,840.7 LL vs. FastTreeMP, 2.157 GB).
- **Gamma4-refitted 4-arm-cut 5-branch quartet RELL support across all `N` for default models (`cladon_native.cpp`, `cladon_pathml.hpp`):** Releases legacy `PhyloMLEngine` CLVs, copies the tree, clamps lengths to `[1e-4, 5.0]`, runs coarse+fine `fisher_fit` under Gamma4 to refit branch lengths and alpha on the copy, invokes `compute_5branch_rell_supports<S>` (with `N < 4 || M <= 0` guard), and copies only edge supports back (`--c20` and `--indel` keep legacy support; post-cap RELL ignores MSA `col_gamma` weights, matching PathML). Cuts false splits 29.2x on `DNA 6,001` (146 to 5/5,998), 23.5x on `DNA 8,001` (188 to 8/7,998, 5/5 bit-exact across 1t/4t/8t/row/col/RC, lower RAM), 23.6x on `DNA 10,000` (212 to 9/9,997, lower RAM), and to 0/3,997 on `Prot 4,000` (54->0 / 44->0; +0.32 GB RAM). Preserves known-truth power above the cap (`sim_10000taxa` 4,190->4,158/0 at 238.8 to 206.8 s single-run variance [support stage saves ~8 s at 4t] / 1.061 GB; `Prot 2,900` uniform alpha=0.4 864/15->762/11 vs. 480 without refit; `Prot 2,900` LG alpha=0.5 911/3->842/4; `DNA 8,050` alpha=0.3 2,377/423->1,986/349).
- **Derived `1 / A` insert-bucket floor & exact integer half-occupancy (`src/cladon/engine.py`):** Replaces hardcoded `0.05` in Plan-7 insert-bucket packing with exact uniform alphabet random-background identity `1.0 / float(A_dim)` (`0.05` protein bit-exact; `0.25` DNA/RNA), tightening 6 open `N = 406–954` Rfam ncRNAs from `3.194` to `2.965x` (`-7.2%`; `RF00023` 7.319 to 6.100x) while lifting TC (`0.1125` to `0.1132`). Applying `1 / A` at the main Plan-7 match-column floor (`cladon_native.cpp:1612`) lowered large-Rfam SP (`0.7809 -> 0.7088`) and was rejected, keeping that floor at `0.05`. Uses exact integer `2 * w_num < tot_b` for `match_occ_min == 0.5` to prevent floating-point rounding drops.
- **Lazy fallback encoder loading & deduplicated `consume_impl` (`engine.py`, `cladon_pathml.hpp`):** Defers loading the 5 MB `cladon_hybrid.cldn` fallback weights until the first `cpp_lite` / fallback call (saving 0.003–0.023 GB peak RAM across all 11/11 open empirical trees and deferring corrupt-file errors until fallback), and deduplicates `consume` / `consume_linear` into one `consume_impl` template.
- **Community PR #14 (`1d1936d8`, Kevin Rajan / `@kvnloo`):** Canonicalizes missing/ambiguous codes (`-`/`N`/`X`/`?`) in `cladon::pathml::Data<S>` and sets `distinguish_ambig = bool(use_indel_model)` in `infer_tree()`, restoring exact `-`/`N`/`?` invariance (shifts `SILVA 2.5k–6k` by -26 to -174 LL while remaining +1,530 to +3,982 LL ahead of FastTreeMP, and lifts `SILVA 2,500` wide +25.9 LL).
- **Tests & verification:** Added 6 permanent NumPy regression tests in `tests/test_v190_invariants.py` (including post-cap support power and multi-ISA CPU dispatch checks) plus PR #14's 3 tests (`138 passed, 1 skipped`, zero-warning build, ASan + UBSan clean).

## v1.8.0 (2026-12-22)

### Highlights
- **Ordered rate-packet PathML gradient sweep (`Pruner::Sweep`):** Replaces legacy per-rate outward sweeps (`Pruner::outward`, `Buffer::cov`, `present`, `observed`) with column-transposed outer products (`Columns`), 9-byte leaf `TipCodes`, observed-state `RowPlan` reverse contraction, empty-subtree skipping, symmetric `Model::frechet`, cached topology plans (`WirePlan`/`WindowPlan`/`LivePlan`), non-retained per-worker image buffers, and a tree-size- and worker-count-aware storage layout rule (8 MiB/worker, 48 MiB/team; verified within 6.1% (1.0609) of oracle fastest across 12/12 DNA and protein shapes at 8 threads, with 7/7 protein shapes within 0.46%). Default wheel builds are bit-identical to v1.7.0 across 1, 4, and 8 threads; on GCC 13.3 `-march=native` / `-march=x86-64-v3` builds with FMA contraction enabled, protein gradients may differ by up to 6 ULP (7.9e-16 rel).
- **Same-container paired tree speedups & memory reductions (8 threads, vs. v1.7.0):** `SILVA 6,000 (M=1,200)` drops 1.68x from 638.94 s to 379.39 s (under 600 s) with -0.43 GB lower peak RSS (1.639 to 1.210 GB, +4,305.1 LL vs. FastTreeMP; v1.7.0 swung 110.7 LL across two host runs while this single v1.8.0 run sits -6.25 LL vs. published v1.7.0 and +104.5 LL vs. this container's v1.7.0); `SILVA 5,000` drops 1.46x (375.78 to 256.61 s, 1.098 to 1.032 GB, above both v1.7.0 hosts); `SILVA 3,500` drops 1.36x (149.75 to 109.74 s, +0.10 GB RSS); `SILVA 2,500 (M=1,200)` drops 1.26x (78.01 to 62.08 s, faster than FastTreeMP at 68.89 s, +0.05 GB RSS); `SILVA 2,500 (M=1,891)` drops 1.28x (162.13 to 126.67 s, +0.14 GB RSS, -23.78 LL Jacobi shift). Open empirical matrices run faster on 8/11 (`dna 404` 1.34x, `dna 128` 1.25x, `prot 140` 1.16x, `dna 125` 1.15x, `dna 994` 1.14x); isolated large-N PathML nulls run 1.63–2.22x faster, with 1.85–1.90x lower VmHWM on proteins (`P2048` 1.40 to 0.76 GB, `P2500` 1.71 to 0.90 GB, `P2600` 1.74 to 0.93 GB) and 1.28x lower on `DNA 6,000` (1.50 to 1.18 GB; `DNA 5,001` 0.888 to 0.893 GB).
- **Unconditional Plan-7 insert-bucket alignment:** Whenever Plan-7 emits Match states (`M_match > 0`), aligns every inter-Match and terminal insert bucket up to the progressive sub-MSA ceiling (`2 <= K_b <= 256`, `max_bl >= 2`) reusing precomputed residue features (zero extra encoder passes) and insert-slice sketches, then left-packs unsupported columns via residue-weighted occupancy (`w_i = L_i / sum L`) under Plan-7's existing `match_occ_min = 0.50` and `0.05` consistency floor (zero new constants). Lifts `Balifam 1000` (56 families, H100) from 0.8922 / 0.6529 to **0.8980 SP (+0.58 pp) / 0.6597 TC (+0.68 pp)** (`PF00970` +31.62 pp from 0.6590 to 0.9752, beating FAMSA2 and supplying 98.6% of the SP gain and all of the TC gain; other 55 families average +0.008 pp SP / 0.000 TC; families trailing FAMSA2 by > 2 pp SP drop from 7/56 to 6/56 and worst gap halves from -31.0 to -14.7 pp), trading +0.26x column expansion (2.66x to 2.92x vs. 3.16x FAMSA2, 1.08x tighter, with 52/56 families wider and 18/56 wider than FAMSA2 vs. 14/56 in v1.7.0) and container wall time 310.6 to 399.3 s (per-family sum 306.1 to 396.4 s), while keeping 18/18 on the 18-draw random protein suite (`N = 257..1,024`, `L = 40..300`) at 0 false homology calls and bit-identical width.
- **Deterministic cyclic Jacobi eigensolver & dead-code cleanup:** Replaces OpenBLAS/LAPACK `np.linalg.eigh` on 4x4 and 20x20 CTMC rate matrices with a deterministic cyclic Jacobi eigensolver (`_det_eigh`, `_det_mm` in `src/cladon/evo.py`), verifying 7/7 empirical phylogenies bit-identical (`loglik` and Newick) across `Haswell` and `SkylakeX`. Deletes 143 unreachable `use_hub_frame` / `prune_sparse_col` lines from `cladon_native.cpp`.
- **Verification & hygiene:** `129 passed, 1 skipped` in full `pytest`, zero-warning `python3 -W error -m build` + `twine check --strict`, 0 errors under GCC ASan + UBSan + `-D_GLIBCXX_ASSERTIONS` (1 and 4 threads), strict `-Wall -Wextra -Werror` (OpenMP and non-OpenMP), and full invariant regression checks.

## v1.7.0 (2026-12-21)

- **Bounded-memory support scheduling & `O(log N)` root pruning:** Replaced fixed `CHUNK = 128` quartet batching with a 32 MiB cache-budgeted `Quartets::collect` chunk, added cached Ershov `LivePlan` for `O(log N)`-slot `Pruner::roots()` + unified `leaf_transition<S>` & `combine_root_rates()`, and replaced `ECHUNK` in `compute_5branch_rell_supports` with a budget-aware `PortPlan` / `SectorSweep` / outer-chunked `WaveTile` / transposed `VoteCounts` schedule preserving exact 4-arm-cut equilibrium faces and 12th-trial `FourFit::update` (`100%` bit-exact vs. v1.6.0 across `1t/4t/8t`; `SILVA N = 5,000` 563.2 → 389.2 s at lower RAM; `SILVA N = 3,500` 182.3 → 134.7 s; `SILVA M = 1,891` 252.0 → 183.4 s; `N = 2,000` DNA supports 4.38x faster; simulated 32-taxon benchmarks 1.10–1.21x faster across all 5 regimes; synthetic `94 × 270k` AA support RAM 110.6 MiB; analytic `10k × 10k` AA outer-chunked bound 311.0 MiB).
- **Expanded exact Gamma4 PathML admission & disclosed trades:** Raised tiled PathML admission to `N <= 6,000` DNA and `pml_mat_bytes <= 96 MiB` (naturally binding around `N <= ~2,790` protein at 200 patterns under `pml_work_bytes <= 1,536 MiB`, with `use_cat8` routing overflow protein matrices cleanly to `CAT20` `R = 1`). `SILVA N = 6,000` improves +27,720.7 LL over v1.6.0 (+4,248.2 LL ahead of FastTreeMP, trading 71.9 → 668.7 s and 1.09 → 1.42 GB) while cutting large-N structureless false splits 11–40x (`P2048` 24 → 1/2,045; `P2600` 32 → 1/2,597; `P2500` 33 → 3/2,497; `D5001` 120 → 3/4,998; `D6000` 142 → 10/5,997, trading 2–8x longer runtime and 4–13x higher isolated `VmHWM` on those upgraded sizes).
- **Smooth Gamma4 shape rates & exact invariants:** Replaced the 1-term Gaussian `gamma_categories` tail at `alpha >= 10,000` with a closed-form 4-term Cornish–Fisher quartile integral at `alpha >= 1,000` (< 3e-10 vs. SciPy across `[1e-4, 1e8]`, removing the shape-gradient jump across `alpha = 10,000`). Added an exact taxon-ordered sorted column-multiset final tie-breaker in `_should_canonicalize_rc_aligned` for balanced non-palindrome DNA alignments. Fixed `PhyloMLEngine::alloc_clvs` overwriting caller-requested `use_f32_clv = true` when `N <= 2,000`, guarded `WaveTile` `std::clamp(..., std::min(64, I), I)` for hardened `-D_GLIBCXX_ASSERTIONS` builds when `N < 67`, and returned `-1` on direct native MSA calls with `N > 1,000`.
- **Cleanup & verification:** Deleted 332 lines of dead unreachable `megascale_voronoi` code, deduplicated 5x gap-clamp logic, scrubbed stale comments, verified 125/125 unit & invariant tests (123 full suite + 2 new hardened `-D_GLIBCXX_ASSERTIONS` & streamed `WaveTile` tests, 1 skipped), zero ASan/UBSan errors (`1t` & `4t`), and noted that GCC `libgomp` lacks TSan instrumentation (ASan+UBSan and `1t/4t/8t` bit-exactness cover thread safety).

## v1.6.0 (2026-12-21)

### Added
- **4-arm-cut reachable equilibrium-projector rival lifting inside 5-branch quartet RELL (`src/cladon/_native/cladon_pathml.hpp`):** Replaces each of the 4 incident arms around an internal edge by `1 * pi^T` (`r > 0`, exact `r == 0`, transferring `t_e` to the detached arm's sister so both NNI swap rivals attain every face at `t_u -> inf, t_e' -> 0`) inside the existing support tile pass with zero extra tree sweeps and zero new algorithm constants. Cuts 20x32t star false splits `4 -> 1/580` across all 5 seeds, saturated 4-clade 2v2 false splits `7 -> 3/18` (true 4-clade stems `41 -> 21/63` on 4 mutually independent ancestors), and Prot 256 `2 -> 0/253`, while preserving `96/96` long-stem (`t = 0.25..10.0`), `15/15` outgroup, `2x200` clonal (`1.0000`), and `sim32` power (and matching `v1.5.0` deep-32t TPR within 1 split).
- **Exact midpoint-cached incremental Fitch starting tree (`src/cladon/_native/cladon_phylo_core.hpp`):** Preserves exact edge orientations and 64-bit hashes while speeding `build_fitch_mp_tree` `7.3x–12.9x` (`N = 10,000`: `36.37 -> 2.82 s`), with a compile-time `#ifdef CLADON_INSERTION_PROOF` dense twin.
- **Tiled PathML working-set admission & tiled BIC (`src/cladon/_native/cladon_native.cpp`, `cladon_pathml.hpp`):** Replaces the non-tiled `O(N*S*P)` proxy with a tiled (`TILE = 16`, 8-thread reference) working-set proxy up to `N <= 5,000` DNA (`pml_mat_bytes <= 48 MiB`, `pml_work_bytes <= 1,536 MiB`), runs BIC via tiled `Pruner::eval`, and skips dead legacy CLV allocation when PathML runs — cutting peak RAM `2.1x–6.6x` across empirical and wide alignments and gaining `+8,550.1 LL` on SILVA N = 3,500 (`+2,125.7 LL` vs. FastTree2) and `+13,055.2 LL` on SILVA N = 5,000 (`+3,641.8 LL` vs. FastTree2).
- **Memory-bounded tile-sweep batching, thread-independent `BLK` scaling, local 1-hop dirty-edge NNI & legacy GTR EM:** Speeds up paired SILVA M=1,891 `406.2 -> 233.8 s` (`1.74x`, `3.54x` less RAM), SILVA M=1,200 `227.0 -> 99.5 s` (`2.28x`), `sim_1000taxa` `84.6 -> 49.6 s` (`1.71x`), `sim_10000taxa` `357.9 -> 219.9 s` (`1.63x`, nRF `0.0861 -> 0.0854`), P2048/P2600 legacy false splits (`29 -> 15/2,045`, `39 -> 33/2,597`), and legacy DNA 5,001 (`161 -> 108/4,998`, `4.26x` faster); enables `optimize_gtr_em` on legacy DNA above `N = 5,000`.
- **Regression tests (`tests/test_v160_invariants.py`, `tests/test_v150_invariants.py`):** Full suite `120 passed, 1 skipped` including long-stem/outgroup and `FourFit` checks.

### Fixed
- **`FourFit::update` improving 12th-trial drop (`src/cladon/_native/cladon_pathml.hpp`):** Records an improving 12th trial into `z.ll` and `z.t` before returning `false` on `evals >= 12` (and guards `best_dl` copy with `std::isfinite`), eliminating stored-LL vs. resampled-site-vector mismatches.
- **Deterministic fixed-block `edge_loglik` reduction (`src/cladon/_native/cladon_phylo_core.hpp`):** Replaces unordered OpenMP `reduction(+:)` with fixed 64-pattern block sums so legacy `edge_loglik` stays bit-reproducible across runs and thread counts (PathML gap-free `--indel` keeps byte-identical Newick and `loglik` within `1e-12` relative).

## v1.5.0 (2026-12-21)

### Major Architectural Rebuilds
- **Plan-7 Match-State Structural Profile-HMM (`N > 256`, `cladon_profile_hmm_project`):**
  - Replaces legacy Voronoi hub-frame concatenation above `N = 256` with canonical full-length farthest-point medoids (`K_core = 64`, `len >= 0.65 * median`), majority-rule Match classification (`occ >= 0.50` and `col_gamma >= 0.05`), Plan-7 position-specific Dirichlet transitions (`alpha0 = 1/sqrt(K_core)`), near-node CTMC profiles (`t_near` protein, `0.5 * t_near` DNA; KA beta fitted per family via `solve_ka_beta_from_sample`), and OpenMP 5-state bi-affine projection with deterministic left-aligned insert packing.
  - **Balifam 1000 (all 56 families, H100 GPU PLM):** SP **0.7918 -> 0.8922 (+10.04 pp)**, TC **0.4769 -> 0.6529 (+17.60 pp)**, mean width **11.23x -> 2.66x (4.2x narrower)**, and 5.9x faster (362.0 s per-fam sum, 371.9 s across 2 shards vs. 2205.9 s in v1.4.0); resolves tail collapses (`PF00687` 0.159 -> 0.828, `PF00079` 0.260 -> 0.955, `PF02868` 0.261 -> 0.904); 40 families gain >2 pp SP (5 lose >2 pp) and 34 gain >5 pp TC (4 lose >5 pp).
  - **Preserves `N <= 256` progressive consistency:** Balifam 100 SP **0.8999**, width **2.27x**; exact SP/TC parity on Mattbench twilight (`0.4005 / 0.2738`), Mattbench superfamily (`0.6966 / 0.4603`), BAliBASE-DNA auto (`0.8956 / 0.7593`), and Rfam 20 (`0.8938 / 0.6721`, `13.79 s`); N = 1,024 random proteins & distinct DNA collapse to `1.00x` with zero homology-gate veto.
  - **NaN-free homology & gzip FASTA:** Guards `NaN`/`Inf` propagation in forward block-null scoring (`4/100` on unrelated CATH folds, `0` NaNs) and incorporates merged single-open `os.PathLike` / `.fa.gz` FASTA support with lazy `gzip` import.
- **Boost-Free PathML ML Phylogeny Kernel (`cladon_pathml.hpp`) & 5-Branch Quartet Support:**
  - Unified Boost-free C++20/OpenMP Gamma4 ML kernel gated by `N <= 2,500`, `pml_mat_bytes <= 48 MiB`, and `pml_tree_bytes <= 1,536 MiB` (checked after `setup_patterns` and before choosing `eng.R`), covering DNA up to `N = 2,500` (incl. SILVA 2,500) and protein up to `N = 1,966` (incl. `sim_1000taxa`) while keeping over-budget, `--indel` (`N > 2,000`), and larger matrices on the lean FP32/CAT20 or Gamma2 megascale engine with direct C++ path & rate-category telemetry.
  - Implements 4-branch path-conditional SPR profiling, Fréchet-adjoint/Hellinger projected L-BFGS (`m = 16`), linearized + 5-branch quartet NNI polish, bounded-depth rate-stratified Pareto nomination (`2.5 * log2(N)`), Phase 0 BIC stopping (`0.5 * log(m)` per move) + Phase 1 exact ML polish, and monotonic Gamma4 quantiles (`alpha >= 1e4` Gaussian switch, `2,000`-term series cap, `< 4e-5` vs. SciPy over `1e-4..1e8`, measured `3.03e-5` at `10,000`, `0` order violations).
  - **Empirical phylogenies (all 11 open matrices):** Beats v1.4.0 on 11/11 (mean +22.08 LL) at 4.0x–34.9x faster runtime (`dna_994` 1,314.5 s -> 76.9 s, beating RAxML-NG `+FC+G4`); beats FastTree2 by +1,898.7 LL on SILVA 138.2 M=1,200 (+3,013.3 LL vs. v1.4.0) and +1,886.2 LL on M=1,891 (+6,911.7 LL vs. v1.4.0).
  - **Exact 5-branch quartet max-minus-min RELL support & legacy Newton:** Cuts 20x32t star false splits to 4–5/580 (0.69–0.86%), paired P160 from 17/157 to 0/157 (10.5x faster), paired DNA 2,048 from 79/2,045 to 2/2,045 (0.10%), finite-branch stars to 0/145, hard polytomies to 0/125 unplanted (20/20 true clades kept), N = 160/256 i.i.d. DNA (20 draws) to 0.00–0.13%, and N = 256 protein to 2/253 (86.1 s); legacy convergence-stopping Newton cuts P2048 false splits 44 -> 29/2,045 and P2600 56 -> 39/2,597.

### Audit Residuals & Bug Fixes
- Computed site patterns before choosing `eng.R` so over-budget and `--indel` DNA above `N = 2,000` preserve `Gamma2 (R = 2)`, exposed exact executed C++ `tree_scaling_path` and `n_rate_categories` directly to Python, restored monotone best-alpha tracking (`best_a_mon`), added safe `N = 3` Fitch guard, and added `7` regression tests (`112 passed, 1 skipped`).

## v1.4.0 (2026-12-20)

### Fixed
- **Canonical LG and C20 substitution tables (`src/cladon/data/ctmc_tables.npz`):** Corrected 6 published Le & Gascuel (2008) amino-acid exchangeabilities (`C-M`, `I-P`, `K-P`, `L-P`, `M-P`, `L-S`) present since v1.0.0 and regenerated `Q_lg`, its eigensystem, and all 20 empirical 3Di-conditioned `c20` substitution matrices from canonical `R_lg` (verified within <= 5e-5 log-likelihood against fixed-branch `IQ-TREE 3.1.4 -blfix` across `LG`, `WAG`, `JTT`, and `Q.pfam`, with permanent SHA-256 table checksum regression tests).
- **Star-tree polytomy support calibration and collapse level:** Replaced parametric aBayes / column-order-dependent HAC support with an OpenMP pre-drawn RELL 3-NNI max-minus-min range-aLRT contrast (`B = 1,112` resamples derived from target Monte Carlo SE 0.015; exact Vose-Alias multinomial for `M_eff <= 65,536`, Poisson/normal bootstrap for `M_eff > 65,536`, star-polytomy floor `t = BL_MIN`, deterministic canonical-pattern-order RNG with optional `CLADON_SUPPORT_SEED`). On 20 pure i.i.d. 32-taxon star trees (580 internal splits), false splits with support >= 0.95 drop from 217 of 580 (37.4%) to 18-21 of 580 (3.10-3.62%) across 5 seeds, and on an N = 2,048 structureless tree (2,045 splits) from 302 (14.8%) to 43 (2.10%). Aligned `--collapse-polytomies` default to 0.95 with exact 6-decimal Newick support formatting (matches uncollapsed >= 0.95 identically; note power tradeoff: true-split TPR at >= 0.95 on 50 simulated 32-taxon trees is 0.6324 vs. 0.8496 in v1.2.4 and 0.660 for IQ-TREE `-alrt`, at 0.0000 vs. 0.0230 FPR). `PhyloResult.c_hac` is retained at 1.0 for backwards compatibility.
- **Exact column-order, row-order, and reverse-complement symmetry:** Implemented canonical taxon sorting, integer rational Gini BME column ordering (removing `1e-12` comparator tolerances across all 4 comparators), missing-data default gaps (`use_indel_model=False`, with registered opt-in `--indel` CLI flag), exact canonical-strand orientation for unstranded DNA MSA and DNA phylogeny, and 6-frame `detect_coding_orf` auto-ORF detection. Verified byte-identical RF = 0 under column shuffle across all 11 of 11 open empirical matrices, byte-identical RF = 0 under reverse complement across all 10 of 10 empirical DNA matrices, 0 of 741,588 differing pairs across 20 Rfam families as unstranded DNA, and 0 differing characters on the 16.5 kb human-vs-chimp mitogenome pair.
- **Alphabet detection for `X`-masked DNA (`src/cladon/io.py`):** Full-input C-speed `str.count()` scanner (zero row/column truncation) excluding `-`, `.`, `*`, `?`, whitespace, and `X` from the denominator so `X`-masked DNA (e.g. `dna_101.fa`, 15.6% `X`) detects as `'dna'` while peptides lacking `E/F/I/L/P/Q` stay `'protein'`.
- **Iterative `O(N)` Newick writer (`src/cladon/_native/cladon_phylo_core.hpp`):** Replaced recursive `to_newick` with an iterative single-buffer `O(N)` writer (verified on a 2,500-tip comb tree under a 512 KiB stack limit where v1.2.4 stack-overflows) with 6-decimal support formatting.
- **Explicit homology status on unrelated sets:** `MSAResult.stats["homology_status"]` explicitly reports `"homologous"`, `"no_homology_detected"`, or `"not_tested"`.
- **Test suite (`tests/test_v140_invariants.py`, `tests/test_cladon.py`):** Added permanent SHA-256 CTMC table integrity, `--c20` taxon-renaming invariance, full-input `detect_alphabet` (peptides, leading gaps, row order, `X`-mask), 6-decimal collapse parity, asymmetric multi-sequence DNA RC, 6-frame coding DNA RC, symmetric palindromic tie, and divergent 32-taxon SPR invariance tests (replaced `test_msa_large_n_expansion_stays_flat` with `test_msa_structureless_reports_no_homology_detected`; 92 passed, 1 skipped CUDA).

### Changed
- **Empirical and large-scale ML phylogeny search:** Removed `D_ij = 3.5` zero-overlap imputation (replaced with max observed finite distance), removed the `N <= 128` ML-SPR cutoff and 12-round NNI cap, added exact bit-parallel Fitch maximum-parsimony stepwise-addition starting tree compared against BIONJ by ML log-likelihood, added `O(1)` zero-copy 2-hop `spr2_sweep` at every size, self-widening lazy ML-SPR for `N <= 2,000`, and `CAT20` full-tree rate refresh for `N > 2,000` proteins (DNA `N > 2,000` uses `Gamma2 + FP32 + 2-hop SPR`). On the 11 open development empirical matrices (10 unique), beats v1.2.4 on 11 of 11 (mean +806.5 LL), VeryFastTree on 11 of 11, FastTree 2 on 10 of 11, and IQ-TREE 3.1.4 `-fast` on 8 of 11 (tying 2 within 0.2 LL, trailing `dna_59` by -2.0 LL). Improves `sim_1000taxa` nRF 0.0883 -> 0.0812, `sim_10000taxa` nRF 0.0902 -> 0.0861, and `SILVA 138.2` N = 2,500 empirical 16S rRNA by +886.5 LL (0.69 -> 0.50 GB VmHWM peak RAM).
- **CTMC mutual-information quadrature:** Replaced hardcoded `(0.30, 0.90)` / `(0.55, 1.90)` Pair-HMM times with universal CTMC normalized mutual-information inversion I(t)/H(pi) in {e^-1, e^-2}. Under 6-frame auto-ORF detection (`alphabet="auto"`), BAliBASE-DNA (n = 141) shifts from 0.9014 / 0.7683 (105/141 auto-ORF) to 0.8956 / 0.7593 (98/141 auto-ORF) due to the 6-frame union bound on short 360-450 nt coding families.

## v1.2.4 — 2026-12-19

- **Empirical-null spaced-seed long-pair diagonal envelope.** Replaced exact `k = 11` seeds, symmetric `L / 32768` strides, and the `max(4, best_v / 6)` vote cutoff in `estimate_long_diag_envelope` with spaced seeds (`w = 8 / span = 10` DNA exact 65,536 table, `w = 4 / span = 5` protein), coprime asymmetric strides, empirical composition-preserving collision expectation `sum_h c1(h) * c2(h)`, Poisson upper-tail Bonferroni filtering across 32-diagonal bins, and exact weighted colinear tile-chaining DP — fixing dropped 3' flanks (e.g. 382-nt deletion 1,700 nt from the 3' end) and odd-offset stride blindness past 65 kb while keeping tight linear-memory envelopes on repeat-bearing (5'/3' LTR) and circular-rotated genomes.
- **SIMD-specialized CTMC transition kernels.** Added compile-time `S = 20` and `S = 4` SIMD loops in `CTMCEigen::transition_P` and `transition_P_d1_d2` (bit-identical to the generic loops across all tree benchmarks, reducing phylogeny runtime with zero topology or likelihood change).
- **Citation metadata and invariant tests.** Restored `cff-version: 1.2.0` with `version: 1.2.4` in `CITATION.cff`, and added `tests/test_v124_invariants.py` covering row-order permutation invariance (identical alignments, homology calls, and ML tree splits), explicit i.i.d. null false-call counts, and AT-rich 16 kb 3'-deletion long-pair alignment.

## v1.2.3 — 2026-12-19

- **Unified two-scale Pair-HMM scoring at all dataset sizes.** Removed the arbitrary N <= 256 gate in `src/cladon/_native/cladon_native.cpp` so all pairs with Lu * Lv <= 4,000,000 use the unified two-scale log-evidence Pair-HMM mixture (reusing shared edge channels across both passes). Eliminates the scoring discontinuity above N = 256 (DNA half-length fragments at N = 262 improve from 0.9809 to 1.0000 with 33% fewer columns; N = 600 DNA indels gain +9.08 percentage points with 41% fewer columns; N = 1,000 protein recall gains +14.24 percentage points; N <= 256 remains bit-identical). Tradeoff: roughly 1.7–1.8x Step-2 runtime on N > 256 full pairs. Added regression test for N > 256 scoring continuity.
- **Empty FASTA headers.** Handled bare and whitespace-only FASTA headers in `parse_fasta` (#5, @birnayt).
- **Citation metadata.** Restored `cff-version: 1.2.0` and updated package version/date in `CITATION.cff`.

## v1.2.2 — 2026-12-19

- Separated explicit alignment gaps (`-`, `.` -> `S`) from ambiguous/missing characters (`N`, `X`, `?`, IUPAC -> `S + 1`) so indel CTMC scoring treats sequencing-dropout masks as missing rather than biological deletions (#3, @birnayt).
- Filtered untestable sequences (`< 5` canonical residues or homopolymers) before disjoint homology pairing with a 64-sequence early stop and exact Python/C++ `is_untestable` parity (#4, @birnayt).

## v1.2.1 — 2026-12-18

- Extended `compute_ml_distance_matrix` log-grid to `geomspace(1e-5, 4.5, 64)` (and log guard `1e-12 -> 1e-15`) so distinct short DNA and protein distances below `0.005` are resolved before BIONJ (#2, @Ruheng-W).
- Replaced fixed `-0.01` downward trust bound and `1e-5` stop check in 1D branch optimization (`eval_edge_opt_bl`, `optimize_branch`, `spr_sweep`) with scale-relative `-0.75 * t` and `min(1e-5, 0.05 * t)` (#2).

## v1.2.0 — 2026-12-17

- **Calibrated divergence mixture and cached edge channels.** Cached divergence-independent bidirectional embedding (EBA) and PSSM matrices once per edge (capped at 256 MB across EM edges) and weighted two-scale Pair-HMM posteriors by Karlin-Altschul-scaled `logZ(t)` instead of per-residue `exp_score_per_res / beta_ka`. Cached long-pair k-mer anchor envelopes once per edge, fixed reversed-sequence anchoring, and prevented double-counting clipped EM transitions on band retries.
- **Associative hub-frame consistency and lazy seriation.** For alignments with N > 1,000 sequences, aligned up to 64 canonical farthest-point Voronoi hubs into a consensus frame and projected every sequence associatively into that frame with balanced guide-tree weights at all N and shift-invariant exponential-tilt centering on fallback merges. Made isotonic seriation lazy (and banded megascale merges on weighted hub-column indices), cutting 30,000-nt viral genome peak RAM from 0.949 GB to 0.172 GB and lifting synthetic large-N core SP/TC substantially.
- **Phylogeny upgrades.** Moved BIC protein model selection ahead of BME-SPR refinement, switched BME column selection from top-Gini (most saturated) to Gini-quantile-stratified parsimony-informative columns, replaced global variance subtraction with exact site-wise Euclidean profile distance and continuous-Gamma spectral CTMC distance inversion, replaced Yang-median with Yang-mean discrete Gamma rates, added continuous-Gamma(alpha=1) BIONJ distance initialization (raising 32-taxon dev LG recovery from 57/80 to 79/80), added Hobolth-Jensen (2005) spectral-integral EM with branch-length rescaling for DNA GTR, replaced the O(N·M) indel run-length table with streaming O(M) accumulation plus pattern compression (including all-present sites), saved/restored the two local edge CLVs on rejected NNI swaps, widened SPR screening to -15.0, fixed HAC column inclusion to >= 0.1, and added stack-allocated CAT8 (R = 1) for protein trees with N > 2,000 (10,000-taxon peak RAM 1.118 GB -> 0.583 GB, nRF 0.0915 -> 0.0892).
- **Orientation-preserving forward homology test.** Reused already-encoded forward features (zero extra encoder passes) on residue-level channels (sequence, 3Di, PSSM; omitting the contextual embedding channel whose local correlations break block-permutation exchangeability), with pLM terminal trimming, 2D non-constant degree-3 Legendre score-matrix detrending, canonical SHA-256-ordered disjoint pairing (removing k-NN selection bias past N = 36), and B = 5 forward block permutations.
- **Deferred optional encoder import.** Deferred `from .encoder import encode_proteins_esm35` inside `Cladon._encode_proteins()` so DNA and `cpp_lite` runs do not import `cladon.encoder` or `torch` (preserving PR #1).

## v1.1.0 — 2026-12-15

- **Production scaling.** Added 64-bit sequence offsets, memory-mapped FP16 embeddings for corpora over 500,000 residues, bounded recursive Voronoi spanner partitioning, lazy leaf profiles, adaptive banded checkpointed Pair-HMM DP, and lean uint8-tip / FP32 internal CLVs for large trees.
- **Direct 3Di input, incremental `--add`, and auto-ORF codon mode.** Added `struct_3di` support, `add_to_alignment()` / `cladon add`, and automatic non-coding ORF detection for `alphabet="auto"` nucleotide inputs.
- **Phylogeny model selection.** Added BIC selection over LG, WAG, JTT, and Q.pfam (with and without +F), plus telescoping CTMC-similarity BME-NNI/SPR for N > 128.

## v1.0.1 — 2026-12-15

- **Precompiled wheels.** Universal `py3-none` platform wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64) bundle the multi-core C++20 library, so `pip install cladon` needs no compiler.
- **Identical-sequence inputs.** Sets of identical sequences no longer produce a NaN homology result; they go through the same dual internal-decoy Student-t test (self-pair vs 12 salted shuffles plus reversal).
- **RNA alphabet.** `U` is preserved in RNA input and output, with results matching the equivalent DNA input.
- **Accuracy unchanged.** BAliBASE 3 RV11 stays bit-identical at 0.8037 SP / 0.5807 TC.

## v1.0.0

First release: structure-aware multiple sequence alignment and maximum-likelihood tree inference in one C++20/OpenMP engine with the `CladonESM35` encoder.

- +11.8 pp SP / +14.6 pp TC over MUSCLE 5.3 on BAliBASE 3 RV11, and +14.7 / +17.6 pp on held-out SABRE (+16.0 / +18.4 pp on its sequence-disjoint families).
- Trees 15–40× faster than single-threaded IQ-TREE 3.1.4 on protein data.
- 10,000-sequence protein MSA in 46.57s.
- Byte-identical output under any input sequence order.

---

## Historical Release Notes and Paired Benchmark Tables

*(Moved out of `README.md` so `README.md` stays focused on the latest release.)*

## What's new in v1.12.0

- **1-step symmetric Jacobi Log-Sinkhorn EBA & local 3-mer Shannon EVT channel weighting (`_W_EMB = 2.0` retired):** Replaces fixed `w_emb = 2.0` with a local per-pair centered 3-mer diagonal extreme-value Shannon capacity weight `w_emb* = ln(1 + sum_er/d1 + sum_ec/d2)` over bit-exact transpose-symmetric Jacobi Log-Sinkhorn EBA matrices (with exact 64-row-tiled `O(M2)`-RAM parity above 4M cells and inside Myers-Miller above 32M cells). Lifts the pure-CPU `cpp_lite` fallback encoder across all small/medium protein suites (`BAliBASE 3` 386: +2.17 pp SP / +4.35 pp TC at ~4% less wall time, `Mattbench 34`: +1.63 / +0.96 pp ~1.6x faster, `Balifam 100`: +0.68 / +0.11 pp at equal speed under balanced order), keeps default `CladonESM35` essentially unchanged overall across all 195 large families (+0.10 pp; `ehf5000` +1.29 / +0.88 pp, `ehf10000` +1.51 / +0.83 pp, `balifam1000` +0.19 / +0.62 pp) while lifting `Mattbench 34` (+0.77 / +0.94 pp), full `BAliBASE 3` (`0.9107 -> 0.9113`), `HOMSTRAD` (`0.8588 -> 0.8591`), and `Balifam 100` (`0.8999 -> 0.9003`), and tightens `CladonESM35` random null widths at N = 32 (1.656 to 1.053x), N = 1,000 (1.422 to 1.294x), and N = 4,000 (2.800 to 1.329x) in 1.34–1.54x less time with 0 false calls.
- **Adaptive null-drift time & short-branch crossover:** Replaces `(A_dim == 4) ? (0.5 * t_near) : t_near` in Plan-7 with universal 1-nat Karlin-Altschul null-drift inversion `D_KL(pi x pi || P_t) = 1.0` across all alphabets, and replaces the `0.02f` Taylor-2 short-branch crossover in `RatioEngine::flow` with the derived IEEE-754 binary32 3rd-order Lagrange remainder bound `(6 * eps_f32)^(1/3) = 0.0089431f`.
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
- **PR #16 & cleaner codebase:** Preserves `U` in auto-ORF alignments of minus-strand coding RNA (`#16`), skips unused indel prep when `--indel` is off, deletes magic `tie_gap_open = -1e-4f`, and retires the old PathML `0.5 * log(m)` switch.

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


### Independent blind evaluations (v1.8.0 vs. v1.7.0 and v1.6.0, second-generation suite, aggregate-only)
- **Large-N protein MSA (24 unseen families, ~1,000–2,500 sequences, paired vs. v1.7.0):** Mean SP rises from 0.7666 to **0.7855** (**+0.0189**, 95% CI [+0.0074, +0.0330], **17W / 2T / 5L** — 3.26× the open Balifam 1000 gain) and mean TC rises from 0.6108 to **0.6279** (**+0.0171**, 95% CI [+0.0013, +0.0366], **10W / 10T / 4L**), with column-width expansion moving from 2.35× to 2.52× (still tighter than FAMSA at 2.54× and MAFFT at 3.00×; ClustalO 1.99×; 0/24 non-homologous flags; mean wall 10.55 to 11.19 s).
- **3D structural protein MSA (40 unseen families) & structural ncRNA MSA (30 unseen families):** 3D structural protein holds exact 0.0000 parity at **0.8151** SP and **0.6517** TC (leading FAMSA, MAFFT, and ClustalO by at least +0.0780 SP). Structural ncRNA holds **0.8347** SP (-0.0004 vs. v1.7.0, +0.0924 vs. MAFFT) and exact **0.2579** TC, with a disclosed secondary column-width tradeoff from 1.07× to **1.14×** (+0.0769, 0W / 14T / 16L, slightly wider than MAFFT at 1.13×; queued for v1.9.0).
- **Large empirical phylogenies (10 unseen alignments, 5 DNA + 5 protein, 10/10 under 600 s):** Mean ML log-likelihood moves +32.56 LL over same-container v1.7.0 (+2,233.68 LL over v1.6.0, holding **6W / 0T / 4L** vs. FastTree 2, VeryFastTree, and IQ-TREE 3 fast; mean delta-LL remains negative vs. incumbents due to larger trees above the PathML cutoff). Mean peak VmHWM RSS drops 11% from 0.83 GB to **0.74 GB**, with an honest single-order mean wall tradeoff of 1.11× (168.71 to 187.26 s, comparing a Debian source build against the PyPI manylinux wheel).
- **Large simulated trees (3 unseen alignments, same-container):** Exact **0.0519** mean nRF parity vs. v1.7.0 (-0.0065 vs. v1.6.0, ahead of FastTree 0.0555, VeryFastTree 0.0577, and IQ-TREE 3 fast 0.0546) while running **1.11× faster** (128.96 to 116.40 s).
- **Benchmark & null verification:** Independently verified across 3,051 open MSA families (paired Balifam 1000 wall ratio 1.03×), exact 0.00 LL cross-vendor determinism on all 5/5 SILVA trees across AMD Zen 3 and Intel AVX-512 (SILVA 6,000 runs 1.35× faster at 315.8 s and 1.21 GB), 1.86–1.89× lower protein PathML null peak RAM, and 0 null regressions across all 5 null classes (0/4,057,601 Plan-7 DNA RC diffs). 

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

Measured in fresh 8-core Linux containers (`OMP_NUM_THREADS=8`; peak child RAM via `/proc/self/status` `VmHWM`; protein MSA suites on 1x H100 GPU with CUDA warmed up prior to timing; `div_indel_n270` paired at 8 threads on a standing 8-core workspace). These 11 empirical matrices are the open development tier (see the Independent blind evaluations section above for v1.8.0 sealed results; v1.9.0 is queued for second-generation blind evaluations; the 94 x 270,580 matrix `prot_94` is omitted here).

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
