"""Command-line interface for CLADON (`cladon align`, `cladon add`, `cladon tree`, `cladon run`, `cladon build-native`)."""
from __future__ import annotations
import argparse
import json
import sys
from .engine import Cladon
from .build_native import build_cuda_tree, build_native


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="cladon",
        description="CLADON: Structure-Aware (No Dataset-Specific Tuning) Multiple Sequence Alignment & Phylogenetic Tree Inference",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_aln = sub.add_parser("align", help="Align unaligned protein, DNA, RNA, or coding sequences (FASTA)")
    p_aln.add_argument("input", help="Input unaligned FASTA file")
    p_aln.add_argument("-o", "--output", required=True, help="Output aligned FASTA file")
    p_aln.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna", "codon"], default="auto")
    p_aln.add_argument("--struct-3di", default=None, help="Optional FASTA file of experimental/AlphaFold 3Di sequences")
    p_aln.add_argument("--device", default="auto", help="auto | cpu | cuda | cpp_lite")
    p_aln.add_argument("--no-null-check", action="store_true", help="Skip paired feature-reversed homology test")
    p_aln.add_argument("--pbx-filter", default=None, help="Optional .pbx file/URL to filter input FASTA sequences to expressed genes")
    p_aln.add_argument("--pbx-min-cells", type=int, default=1, help="Minimum expressing cells required when --pbx-filter is set")
    p_aln.add_argument("--stats-json", default=None, help="Optional JSON path for alignment statistics")

    p_add = sub.add_parser("add", help="Incrementally add new sequences onto an existing aligned MSA (FASTA)")
    p_add.add_argument("existing", help="Existing aligned FASTA file")
    p_add.add_argument("new_seqs", help="New unaligned sequences FASTA file")
    p_add.add_argument("-o", "--output", required=True, help="Output combined aligned FASTA file")
    p_add.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna"], default="auto")
    p_add.add_argument("--device", default="auto", help="auto | cpu | cuda | cpp_lite")

    p_tr = sub.add_parser("tree", help="Infer phylogenetic tree from an aligned FASTA or .pbx file")
    p_tr.add_argument("input", help="Input aligned FASTA or .pbx file/URL")
    p_tr.add_argument("--pbx-group-by", default="cluster", help="Cell grouping column when input is a .pbx file (default: cluster)")
    p_tr.add_argument("-o", "--output", required=True, help="Output Newick treefile")
    p_tr.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna"], default="auto")
    p_tr.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Use the optional CUDA tree library if built and available")
    p_tr.add_argument("--collapse-polytomies", action="store_true", help="Collapse unsupported branches to polytomies")
    p_tr.add_argument("--indel", action="store_true", help="Enable column-order-invariant auxiliary binary indel channel (default: gaps treated as missing data)")
    p_tr.add_argument("--no-indel", action="store_true", help="Disable internal run-length-conserved indel model")
    p_tr.add_argument("--c20", action="store_true", help="Enable observed-structure C20 conditional AA matrices")
    p_tr.add_argument("--stats-json", default=None, help="Optional JSON path for tree statistics")

    p_run = sub.add_parser("run", help="Jointly align unaligned sequences and infer phylogenetic tree")
    p_run.add_argument("input", help="Input unaligned FASTA file")
    p_run.add_argument("--aln-out", required=True, help="Output aligned FASTA file")
    p_run.add_argument("--tree-out", required=True, help="Output Newick treefile")
    p_run.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna", "codon"], default="auto")
    p_run.add_argument("--struct-3di", default=None, help="Optional FASTA file of experimental/AlphaFold 3Di sequences")
    p_run.add_argument("--pbx-filter", default=None, help="Optional .pbx file/URL to filter input FASTA sequences to expressed genes")
    p_run.add_argument("--pbx-min-cells", type=int, default=1, help="Minimum expressing cells required when --pbx-filter is set")
    p_run.add_argument("--device", default="auto", help="auto | cpu | cuda | cpp_lite")
    p_run.add_argument("--stats-json", default=None, help="Optional JSON path for combined statistics")

    p_bld = sub.add_parser("build-native", help="Compile the native C++20/OpenMP library on this machine")
    builders = p_bld.add_mutually_exclusive_group()
    builders.add_argument("--cuda-tree", action="store_true", help="Build the optional CUDA tree library instead (Linux with nvcc)")
    builders.add_argument("--portable", action="store_true", help="Compile without -march=native")

    args = parser.parse_args(argv)
    if args.cmd == "build-native":
        if args.cuda_tree:
            build_cuda_tree()
        else:
            build_native(portable=args.portable, verbose=True)
        return 0

    try:
        if args.cmd == "align":
            cl = Cladon(device=args.device)
            res = cl.align(args.input, alphabet=args.alphabet, run_null_calibration=not args.no_null_check, struct_3di=args.struct_3di, pbx_filter=args.pbx_filter, pbx_min_cells=args.pbx_min_cells)
            res.to_fasta(args.output)
            if args.stats_json:
                with open(args.stats_json, "w") as f:
                    json.dump({"homologous": res.homologous, "homology_z": res.homology_z, "homology_p": res.homology_p, **res.stats}, f, indent=2)
            return 0

        if args.cmd == "add":
            cl = Cladon(device=args.device)
            res = cl.add_to_alignment(args.existing, args.new_seqs, alphabet=args.alphabet)
            res.to_fasta(args.output)
            return 0

        if args.cmd == "tree":
            cl = Cladon(device=args.device)
            tr = cl.infer_tree(args.input, alphabet=args.alphabet, use_indel_model=bool(getattr(args, 'indel', False) and not args.no_indel),
                               use_c20_model=args.c20, collapse_polytomies=args.collapse_polytomies, pbx_group_by=args.pbx_group_by)
            with open(args.output, "w") as f:
                f.write(tr.newick + "\n")
            if args.stats_json:
                with open(args.stats_json, "w") as f:
                    json.dump({"loglik": tr.loglik, "c_hac": tr.c_hac, "gamma_alpha": tr.gamma_alpha, **tr.stats}, f, indent=2)
            return 0

        if args.cmd == "run":
            cl = Cladon(device=args.device)
            msa, tr = cl.align_and_tree(args.input, alphabet=args.alphabet, struct_3di=args.struct_3di, pbx_filter=args.pbx_filter, pbx_min_cells=args.pbx_min_cells)
            msa.to_fasta(args.aln_out)
            with open(args.tree_out, "w") as f:
                f.write(tr.newick + "\n")
            if args.stats_json:
                with open(args.stats_json, "w") as f:
                    json.dump({"msa": {"homologous": msa.homologous, "homology_z": msa.homology_z, **msa.stats},
                               "tree": {"loglik": tr.loglik, "c_hac": tr.c_hac, "gamma_alpha": tr.gamma_alpha, **tr.stats}}, f, indent=2)
            return 0
    except ValueError as exc:
        print(f"cladon: error: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
