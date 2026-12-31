"""Command-line interface for CLADON (`cladon align`, `cladon add`, `cladon tree`, `cladon run`, `cladon build-native`)."""
from __future__ import annotations
import argparse
import os
import sys
import zlib


def _apply_cli_thread_env(argv) -> None:
    """Pass -T/--threads on to OpenMP and BLAS, before the native library is loaded and to every process started from here."""
    toks = list(sys.argv[1:] if argv is None else argv)
    tv = None
    for i, tok in enumerate(toks):
        if tok in ("--threads", "-T") and i + 1 < len(toks):
            tv = toks[i + 1]
        elif tok.startswith("--threads="):
            tv = tok.split("=", 1)[1]
        elif tok.startswith("-T") and len(tok) > 2 and tok[2:].isdigit():
            tv = tok[2:]
    if tv is not None and tv.isdigit() and int(tv) > 0:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = tv


def _get_version() -> str:
    from . import __version__
    return __version__


def _device(text: str) -> str:
    from .io import check_device
    try:
        return check_device(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def main(argv=None) -> int:
    _apply_cli_thread_env(argv)
    from .engine import Cladon
    from .build_native import build_cuda_tree, build_native
    from .io import write_json, write_text
    parser = argparse.ArgumentParser(
        prog="cladon",
        description="CLADON: Structure-Aware (No Dataset-Specific Tuning) Multiple Sequence Alignment & Phylogenetic Tree Inference",
    )
    parser.add_argument("--version", "-V", action="version", version=f"cladon {_get_version()}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    fmt_choices = ["auto", "fasta", "phylip", "nexus", "stockholm", "clustal", "a3m"]

    p_aln = sub.add_parser("align", help="Align unaligned protein, DNA, RNA, or coding sequences (FASTA/PHYLIP/NEXUS/Stockholm/Clustal/A3M, .gz, or '-')")
    p_aln.add_argument("input", help="Input sequence file (or '-' for stdin)")
    p_aln.add_argument("-o", "--output", required=True, help="Output aligned file (*.gz writes real gzip; '-' writes to stdout)")
    p_aln.add_argument("--format", choices=fmt_choices, default="auto", help="Output alignment format (default: infer from extension)")
    p_aln.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna", "codon"], default="auto")
    p_aln.add_argument("--struct-3di", default=None, help="Optional FASTA file of experimental/AlphaFold 3Di sequences")
    p_aln.add_argument("--device", type=_device, default="auto", help="auto | cpu | cuda | cuda:<index> | cpp_lite")
    p_aln.add_argument("-T", "--threads", type=int, default=None, help="Maximum OpenMP worker threads (default: OpenMP environment)")
    p_aln.add_argument("--no-null-check", action="store_true", help="Skip paired feature-reversed homology test")
    p_aln.add_argument("--pbx-filter", default=None, help="Optional .pbx file/URL to filter input sequences to expressed genes")
    p_aln.add_argument("--pbx-min-cells", type=int, default=1, help="Minimum expressing cells required when --pbx-filter is set")
    p_aln.add_argument("--stats-json", default=None, help="Optional JSON path for alignment statistics")

    p_add = sub.add_parser("add", help="Incrementally add new sequences onto an existing aligned MSA")
    p_add.add_argument("existing", help="Existing aligned file (FASTA/PHYLIP/NEXUS/Stockholm/Clustal/A3M, .gz, or '-')")
    p_add.add_argument("new_seqs", help="New unaligned sequences file (or '-' for stdin)")
    p_add.add_argument("-o", "--output", required=True, help="Output combined aligned file (*.gz or '-' for stdout)")
    p_add.add_argument("--format", choices=fmt_choices, default="auto", help="Output alignment format (default: infer from extension)")
    p_add.add_argument("--keep-length", action="store_true", help="Preserve exact reference alignment length and column coordinates")
    p_add.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna"], default="auto")
    p_add.add_argument("--device", type=_device, default="auto", help="auto | cpu | cuda | cuda:<index> | cpp_lite")
    p_add.add_argument("-T", "--threads", type=int, default=None, help="Maximum OpenMP worker threads")

    p_tr = sub.add_parser("tree", help="Infer phylogenetic tree from an aligned file (FASTA/PHYLIP/NEXUS/Stockholm/Clustal/A3M/.pbx, .gz, or '-')")
    p_tr.add_argument("input", help="Input alignment or .pbx file/URL (or '-' for stdin)")
    p_tr.add_argument("--pbx-group-by", default="cluster", help="Cell grouping column when input is a .pbx file (default: cluster)")
    p_tr.add_argument("-o", "--output", required=True, help="Output Newick tree (*.gz writes real gzip; '-' writes to stdout)")
    p_tr.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna", "codon"], default="auto")
    p_tr.add_argument("--device", type=_device, default="auto", help="auto | cpu | cuda (an NVIDIA GPU where there is one)")
    p_tr.add_argument("-T", "--threads", type=int, default=None, help="Maximum OpenMP worker threads")
    p_tr.add_argument("--collapse-polytomies", action="store_true", help="Collapse unsupported branches to polytomies")
    indel_grp = p_tr.add_mutually_exclusive_group()
    indel_grp.add_argument("--indel", action="store_true", help="Enable column-order-invariant auxiliary binary indel channel")
    indel_grp.add_argument("--no-indel", action="store_true", help="Disable internal run-length-conserved indel model (default)")
    p_tr.add_argument("--c20", action="store_true", help="Enable observed-structure C20 conditional AA matrices")
    p_tr.add_argument("-p", "--partitions", default=None, help="Partition file (NEXUS SETS or RAxML/IQ-TREE format) for edge-proportional partitioned ML")
    p_tr.add_argument("-t", "--start-tree", default=None, help="User starting Newick treefile")
    p_tr.add_argument("-g", "--constraint", default=None, help="Topological constraint Newick treefile (full or partial taxon backbone)")
    root_grp = p_tr.add_mutually_exclusive_group()
    root_grp.add_argument("--outgroup", default=None, help="Outgroup taxon or comma-separated monophyletic clade for rooting")
    root_grp.add_argument("--midpoint", action="store_true", help="Midpoint-root the output tree")
    p_tr.add_argument("--support-scale", type=int, choices=[1, 100], default=1, help="Branch support scale in output Newick: 1 ([0,1]) or 100 ([0,100])")
    p_tr.add_argument("--report", default=None, help="Optional path for an IQ-TREE-style model/AIC/BIC/tree-length report")
    p_tr.add_argument("--stats-json", default=None, help="Optional JSON path for tree statistics")

    p_run = sub.add_parser("run", help="Jointly align unaligned sequences and infer phylogenetic tree")
    p_run.add_argument("input", help="Input unaligned sequences file (or '-' for stdin)")
    p_run.add_argument("--aln-out", required=True, help="Output aligned file (*.gz or '-' for stdout)")
    p_run.add_argument("--tree-out", required=True, help="Output Newick tree (*.gz writes real gzip; '-' writes to stdout)")
    p_run.add_argument("--format", choices=fmt_choices, default="auto", help="Output alignment format")
    p_run.add_argument("--alphabet", choices=["auto", "protein", "dna", "rna", "codon"], default="auto")
    p_run.add_argument("--struct-3di", default=None, help="Optional FASTA file of experimental/AlphaFold 3Di sequences")
    p_run.add_argument("--pbx-filter", default=None, help="Optional .pbx file/URL to filter input sequences to expressed genes")
    p_run.add_argument("--pbx-min-cells", type=int, default=1, help="Minimum expressing cells required when --pbx-filter is set")
    p_run.add_argument("--device", type=_device, default="auto", help="auto | cpu | cuda | cuda:<index> | cpp_lite")
    p_run.add_argument("-T", "--threads", type=int, default=None, help="Maximum OpenMP worker threads")
    p_run.add_argument("-p", "--partitions", default=None, help="Optional partition file (NEXUS SETS or RAxML format)")
    p_run.add_argument("-t", "--start-tree", default=None, help="Optional starting Newick treefile")
    p_run.add_argument("-g", "--constraint", default=None, help="Optional topological constraint Newick treefile")
    run_root_grp = p_run.add_mutually_exclusive_group()
    run_root_grp.add_argument("--outgroup", default=None, help="Outgroup taxon or comma-separated clade for rooting")
    run_root_grp.add_argument("--midpoint", action="store_true", help="Midpoint-root the output tree")
    p_run.add_argument("--support-scale", type=int, choices=[1, 100], default=1, help="Branch support scale: 1 or 100")
    p_run.add_argument("--report", default=None, help="Optional path for an IQ-TREE-style model/AIC/BIC/tree-length report")
    p_run.add_argument("--stats-json", default=None, help="Optional JSON path for combined statistics")

    p_bld = sub.add_parser("build-native", help="Compile the native C++20/OpenMP library on this machine")
    builders = p_bld.add_mutually_exclusive_group()
    builders.add_argument("--cuda-tree", action="store_true", help="Build the GPU tree library instead (Linux)")
    builders.add_argument("--portable", action="store_true", help="Compile without -march=native")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "build-native":
            if args.cuda_tree:
                build_cuda_tree()
            else:
                build_native(portable=args.portable, verbose=True)
            return 0

        if args.cmd == "align":
            cl = Cladon(device=args.device, threads=args.threads)
            res = cl.align(args.input, alphabet=args.alphabet, run_null_calibration=not args.no_null_check, struct_3di=args.struct_3di, pbx_filter=args.pbx_filter, pbx_min_cells=args.pbx_min_cells)
            res.to_alignment(args.output, fmt=args.format)
            if args.stats_json:
                write_json(args.stats_json, {"homologous": res.homologous, "homology_z": res.homology_z, "homology_p": res.homology_p, **res.stats})
            return 0

        if args.cmd == "add":
            cl = Cladon(device=args.device, threads=args.threads)
            res = cl.add_to_alignment(args.existing, args.new_seqs, alphabet=args.alphabet, keep_length=args.keep_length)
            res.to_alignment(args.output, fmt=args.format)
            return 0

        if args.cmd == "tree":
            cl = Cladon(device=args.device, threads=args.threads)
            tr = cl.infer_tree(
                args.input, alphabet=args.alphabet,
                use_indel_model=bool(getattr(args, "indel", False) and not getattr(args, "no_indel", False)),
                use_c20_model=args.c20, collapse_polytomies=args.collapse_polytomies,
                pbx_group_by=args.pbx_group_by, support_scale=args.support_scale, report_path=args.report,
                partitions=args.partitions, outgroup=args.outgroup, midpoint=args.midpoint,
                start_tree=args.start_tree, constraint=args.constraint,
            )
            write_text(args.output, tr.newick + "\n")
            if args.stats_json:
                write_json(args.stats_json, {"loglik": tr.loglik, "c_hac": tr.c_hac, "gamma_alpha": tr.gamma_alpha, **tr.stats})
            return 0

        if args.cmd == "run":
            cl = Cladon(device=args.device, threads=args.threads)
            msa, tr = cl.align_and_tree(
                args.input, alphabet=args.alphabet, struct_3di=args.struct_3di,
                pbx_filter=args.pbx_filter, pbx_min_cells=args.pbx_min_cells,
                support_scale=args.support_scale, report_path=args.report,
                partitions=args.partitions, outgroup=args.outgroup, midpoint=args.midpoint,
                start_tree=args.start_tree, constraint=args.constraint,
            )
            msa.to_alignment(args.aln_out, fmt=args.format)
            write_text(args.tree_out, tr.newick + "\n")
            if args.stats_json:
                write_json(args.stats_json, {"msa": {"homologous": msa.homologous, "homology_z": msa.homology_z, **msa.stats},
                           "tree": {"loglik": tr.loglik, "c_hac": tr.c_hac, "gamma_alpha": tr.gamma_alpha, **tr.stats}})
            return 0
    except (ValueError, OSError, EOFError, RuntimeError, zlib.error) as exc:
        print(f"cladon: error: {exc or type(exc).__name__}", file=sys.stderr)
        return 2 if isinstance(exc, ValueError) else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
