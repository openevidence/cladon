# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)

https://github.com/user-attachments/assets/4937bf23-dbb5-40a0-aa81-c444e52279b3

**CLADON aligns protein, DNA, RNA, and coding sequences and builds maximum-likelihood phylogenetic trees from one fast native engine with no dataset-specific tuning.**

Everything ships inside `pip install cladon` for both CPU and NVIDIA GPU (`sm_80` through `sm_120`), with no PyTorch or CUDA toolkit needed at runtime.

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
cladon tree aligned.fasta -o tree.nwk [--device auto|cpu|cuda] [--c20] [--indel]
cladon tree atlas.pbx -o clusters.nwk [--pbx-group-by cluster]
cladon align genes.fasta --pbx-filter atlas.pbx -o aligned.fasta
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
```

**Practical tips:**

- For RNA sequences written with `T` instead of `U`, pass `--alphabet rna` so CLADON uses its RNA helix model instead of treating them as DNA.
- For very long ribosomal RNAs (such as 16S) when speed matters more than base-pair covariation, pass `--alphabet dna` for faster sequence-only alignment.
- Passing a `.pbx` single-cell atlas to `cladon tree` clusters cell groups by gene-expression similarity using zero external dependencies (local path or HTTP URL), not by evolutionary ancestry.

## Headline results

- **Structure-aware protein alignment and base-pair RNA covariation:** Combines amino-acid substitutions, predicted 3Di structural states, profiles, and bundled protein language model features in one unified recursive aligner for proteins, and adds a 16-state base-pair helix covariance model for non-coding RNA that raises total-column accuracy on Rfam families while cutting excess gap columns by more than half.
- **Large-scale maximum-likelihood phylogenetics up to 100,000 taxa and 480M symbols:** Windowed likelihood arenas and 64-bit parsimony build 50,000- and 100,000-taxon trees (up to 480 million amino-acid sites) in minutes on CPU under 3.5 GB of RAM, with identical results on a single NVIDIA L4 GPU and no PyTorch or CUDA compiler installed.
- **Calibrated homology and branch-support controls:** Returns zero false homology calls across 180 unrelated fold, shuffled, and tandem-repeat decoys, zero false high-confidence branches across 145 star-tree controls (with 1 of 40 random protein sets and 4 of 120 equal-length tandem-repeat sets crossing the 1% cutoff), and exact invariance under sequence order, column order, and DNA reverse complement.

![Protein, large-scale, and non-coding RNA alignment benchmarks](figures/fig1_structural_msa_benchmarks.png)

![Ultra-scale maximum-likelihood phylogenetics up to 100,000 taxa](figures/fig2_phylo_accuracy_speed.png)

![Negative-control calibration and zero-PyTorch GPU footprint](figures/fig3_nulls_ablation_scale.png)

## How it works

For protein families, CLADON predicts local 3Di structural states and residue embeddings with a bundled 33.5M-parameter encoder running natively in C++20 on CPU or via precompiled GPU kernels. It aligns every family size through one unified recursive Pair-HMM and consistency-profile engine, and tests whether sequences share true homology before building a joint tree. For non-coding RNA, CLADON folds local base-pair probabilities with a partition function and scores compensatory helix substitutions alongside single-nucleotide matches. For phylogenetic inference, CLADON searches maximum-likelihood Gamma-4 trees with fast single-traversal parsimony and likelihood arenas, then scores branch confidence deterministically against competing local and distant rearrangements.

## Current limitations

- **Long non-coding RNAs:** Local base-pair folding adds runtime and memory on long structured RNAs (and caps pairing span at 400 nucleotides); pass `--alphabet dna` when speed matters more than secondary-structure accuracy.
- **Composition shifts and short alignments:** Strong compositional heterogeneity across clades can still challenge single-matrix substitution models, and alignments shorter than about ten columns have limited phylogenetic signal.
- **Null-star tree behavior:** When `align_and_tree()` detects no significant homology, it returns an unresolved star tree to avoid fabricating clades; call `infer_tree()` directly when you want a tree regardless.

## Citation and license

Full release notes and historical benchmark tables live in [CHANGELOG.md](CHANGELOG.md).

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  url     = {https://github.com/openevidence/cladon},
  note    = {Corresponding author: OpenEvidence}
}
```

See also [CITATION.cff](CITATION.cff). Released under the MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
