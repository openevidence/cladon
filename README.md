# CLADON

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

https://github.com/user-attachments/assets/4937bf23-dbb5-40a0-aa81-c444e52279b3

**CLADON aligns protein, DNA, RNA, and coding sequences and builds maximum-likelihood phylogenetic trees from one fast native engine with no dataset-specific tuning.**

`pip install cladon` is all it takes on Linux and macOS (CPU and NVIDIA GPU `sm_80`–`sm_120`), with no PyTorch or CUDA toolkit needed at runtime. The first protein alignment downloads the 64 MB structure encoder once, checks it, and keeps it in `~/.cache/cladon`. On machines without a network, copy `cladon_esm35.pt` from the [weights release](https://github.com/openevidence/cladon/releases/tag/weights-esm35-v1) and set `CLADON_WEIGHTS_PATH` to it.

## Install and quick start

```bash
pip install cladon
# Optional: rebuild the native library tuned for this CPU
cladon build-native
```

```python
from cladon import align, add_to_alignment, infer_tree, align_and_tree

# Align sequences (protein, DNA, RNA, or auto-detected coding) and build a tree
msa, tree = align_and_tree("family.fasta")
print(f"Homologous: {msa.homologous} (z={msa.homology_z:.2f}, p={msa.homology_p:.2e})")
msa.to_fasta("aligned.fasta")

# Optional direct Foldseek 3Di structures or adding sequences to an existing MSA
msa_3di = align("family.fasta", struct_3di="family_3di.fasta")
expanded = add_to_alignment(msa, "new_seqs.fasta")

# Infer a maximum-likelihood tree directly from an alignment
tree = infer_tree("aligned.fasta")
```

```bash
cladon align family.fasta -o aligned.fasta [--alphabet auto|protein|dna|rna|codon]
cladon add aligned.fasta new_seqs.fasta -o combined.fasta
cladon tree aligned.fasta -o tree.nwk [--device auto|cpu|cuda] [--threads 16] [--c20] [--indel]
cladon tree supermatrix.phy -p partitions.nex --outgroup OutgroupTaxon -o rooted.nwk
cladon tree atlas.pbx -o clusters.nwk [--pbx-group-by cluster]
cladon align genes.fasta --pbx-filter atlas.pbx -o aligned.fasta
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
python3 benchmarks/reproduce.py --quick
```

**Practical tips:**

- For RNA sequences written with `T` instead of `U`, pass `--alphabet rna` so CLADON uses its base-pair helix model instead of treating them as DNA.
- For very long ribosomal RNAs (such as 16S) when speed matters more than base-pair covariation, pass `--alphabet dna` for faster sequence-only alignment.
- Alignments read and write FASTA (plain or `.gz`), PHYLIP, NEXUS, Stockholm (with RNA consensus secondary structure), Clustal, A3M, and `-` stdin/stdout streams, with exact IUPAC ambiguity likelihoods, partitioned and codon-position models (`-p`, `--alphabet codon`), rooting (`--outgroup`, `--midpoint`), starting/constraint trees (`-t`, `-g`), and `--threads` control.
- `--indel` and `--c20` cannot be combined with `-p`, `-t`, `-g`, or `--alphabet codon`; such a call stops with an error.
- Passing a `.pbx` single-cell atlas to `cladon tree` clusters cell groups by gene-expression similarity using zero external dependencies (local path or HTTP URL), not by evolutionary ancestry.

## Headline results

- **Protein, coding-DNA, and ncRNA alignment against established aligners:** Achieves the highest mean accuracy against MUSCLE 5.3, MAFFT 7.526, FAMSA 2.4, and Clustal Omega 1.2 across six open structural and coding benchmarks (including +17.7 percentage points SP on Mattbench twilight, +10.5 points on Mattbench superfamily, +10.3 points on BAliBASE 3 RV11, and +10.1 points on coding DNA) and leads Rfam ncRNA while cutting excess gap width on large RNA families.
- **Empirical accuracy and 100,000-taxon ML phylogenetics:** Outperforms FastTree 2.2 (11/11), VeryFastTree 4.0.5 (11/11), IQ-TREE 3.1 `-fast` (7 clear wins and 2 ties within 2 units of 10), and RAxML-NG 2.0.4 (4/6 completed) in fixed-topology ML log-likelihood across 11 empirical benchmarks, builds 50k–100k DNA trees 4–10x faster than VeryFastTree and FastTree 2 on 16 CPU vCPUs, finishes 100k × 1,200 aa protein trees under 3.5 GiB host RAM (2.77 GiB with windowed storage; both incumbents time out past 20 min), and handles 100k × 4,800 aa (480 million residues) in 31.2 min at 3.43 GiB host RAM on 8 threads.
- **Negative-control calibration and bare-driver GPU parity:** Returns 0/100 false homology calls on unrelated CATH folds, 0/60 on shuffled sequences, 0/20 on distinct tandem repeats, and 0/580 false high-confidence branches on 32-taxon star trees (vs. 14/580 for IQ-TREE 3 `-alrt 1000`), with exact invariance under row order, column order (default and `--indel`), DNA reverse complement, and CPU-versus-GPU execution.

![Protein, coding-DNA, and non-coding RNA alignment accuracy versus MUSCLE 5, MAFFT, FAMSA 2, and Clustal Omega](https://raw.githubusercontent.com/openevidence/cladon/main/figures/fig1_structural_msa_benchmarks.png)

![Empirical ML phylogenetic accuracy and 50,000-100,000-taxon CPU scaling versus FastTree 2, VeryFastTree, IQ-TREE 3, and RAxML-NG](https://raw.githubusercontent.com/openevidence/cladon/main/figures/fig2_phylo_accuracy_speed.png)

![Negative-control calibration versus IQ-TREE 3 and bare-driver NVIDIA L4 GPU wall time](https://raw.githubusercontent.com/openevidence/cladon/main/figures/fig3_nulls_ablation_scale.png)

## How it works

For protein families, CLADON predicts local Foldseek 3Di structural states (van Kempen et al., *Nature Biotechnology* 2024) and residue embeddings using a fine-tuned 33.5M-parameter Meta FAIR ESM-2 backbone (`facebook/esm2_t12_35M_UR50D`, Lin et al., *Science* 2023) running natively in C++20 on CPU or via precompiled GPU kernels. It aligns every family size through one unified recursive Pair-HMM and consistency-profile engine, and tests whether sequences share true homology before building a joint tree. For non-coding RNA, CLADON folds local base-pair probabilities with a partition function and scores compensatory helix substitutions alongside single-nucleotide matches. For phylogenetic inference, CLADON searches maximum-likelihood Gamma-4 trees with windowed likelihood arenas and 64-bit parsimony, then scores branch confidence deterministically against competing local and distant rearrangements.

## Limitations and trade-offs

- **CPU protein alignment speed vs. FAMSA 2:** Running ESM-2 35M and Pair-HMM on CPU trades runtime for remote-homology accuracy (e.g., 56 Balifam 1000 families take ~24 min on CPU vs. ~4 s for FAMSA 2, or ~4 min on an L4 GPU).
- **GPU vs. multi-core CPU trees:** A single L4 GPU matches CPU trees identically and runs 1.1–2.1x faster than 8 CPU threads on 140–5,000 taxa, whereas 16 CPU vCPUs outperform a single L4 on 100,000-taxon DNA (139 s vs. 253 s) and use no VRAM.
- **Relatedness call and null stars:** The call is made at a 1% level, but is wrong for about 3% of families of random proteins with natural amino-acid composition, and equal-length unrelated tandem repeats cross the 1% homology cutoff in 4 of 120 sets (3.3%, 95% CI 1.3–8.3%); when `align_and_tree()` detects no significant homology, it returns an unresolved star tree (pass the aligned sequences to `infer_tree()` as a file or list to build a tree regardless).
- **Polytomy-rich alignments, long RNAs, and `--c20`:** Shallow polytomy-rich alignments expand rival-support search runtime; RNA folding covers base pairs at any distance, which adds compute on long RNAs (use `--alphabet dna` when speed matters); and `--c20` site profiles depend on column order because 3Di states are predicted from sequence order.
- **Gaps as evidence (`--indel`):** Rearrangements to try are proposed from substitutions alone, so on alignments with many gaps the likelihood reached can depend on the starting tree.

## Citation and license

Full release notes live in [CHANGELOG.md](https://github.com/openevidence/cladon/blob/main/CHANGELOG.md), public verification scripts in [benchmarks/reproduce_public.py](https://github.com/openevidence/cladon/blob/main/benchmarks/reproduce_public.py), and third-party license notices (including Meta Platforms, Inc.'s MIT notice for ESM-2) in [THIRD_PARTY_NOTICES.md](https://github.com/openevidence/cladon/blob/main/THIRD_PARTY_NOTICES.md).

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  version = {1.22.0},
  url     = {https://github.com/openevidence/cladon},
  license = {MIT},
  note    = {Corresponding author: OpenEvidence}
}
```

See also [CITATION.cff](https://github.com/openevidence/cladon/blob/main/CITATION.cff). Released under the MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](https://github.com/openevidence/cladon/blob/main/LICENSE).
