#!/usr/bin/env python3
"""Public one-command reproducibility harness for CLADON benchmarks and null controls.

Usage:
  # Fast self-contained verification (< 60 s, zero downloads):
  python3 benchmarks/reproduce.py --quick

  # Full public open-benchmark suite (downloads official open datasets into ./data):
  python3 benchmarks/reproduce.py --all --data-dir ./data
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


PUBLIC_DATASETS = {
    "rfam_seed_gz": {
        "url": "http://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/Rfam.seed.gz",
        "filename": "Rfam.seed.gz",
        "description": "Official EBI Rfam curated non-coding RNA seed alignments (Stockholm)",
    },
    "stamatakis_dna_125": {
        "url": "https://raw.githubusercontent.com/stamatak/test-Datasets/master/DNA-Data/125/125.phy",
        "filename": "dna_125.phy",
        "description": "Empirical 125-taxon DNA alignment (Stamatakis public test-Datasets)",
    },
    "stamatakis_dna_150": {
        "url": "https://raw.githubusercontent.com/stamatak/test-Datasets/master/DNA-Data/150/150.phy",
        "filename": "dna_150.phy",
        "description": "Empirical 150-taxon DNA alignment (Stamatakis public test-Datasets)",
    },
    "stamatakis_prot_140": {
        "url": "https://raw.githubusercontent.com/stamatak/test-Datasets/master/Protein-Data/140/140.phy",
        "filename": "prot_140.phy",
        "description": "Empirical 140-taxon protein alignment (Stamatakis public test-Datasets)",
    },
}

OPTIONAL_TOOLS = {
    "mafft": "conda install -c bioconda mafft  (or apt install mafft)",
    "muscle": "conda install -c bioconda muscle",
    "famsa": "conda install -c bioconda famsa",
    "VeryFastTree": "conda install -c bioconda veryfasttree",
    "FastTreeMP": "conda install -c bioconda fasttree",
    "iqtree2": "conda install -c bioconda iqtree",
}


def _revcomp_dna(seq: str) -> str:
    tr = str.maketrans("ACGTUacgtuRYSWKMBDHVryswkmbdhv", "TGCAAtgcaaYRSWMKVHDByrswmkvhdb")
    return seq.translate(tr)[::-1]


def _make_yule_alignment(
    n_taxa: int, length: int, alphabet: str, seed: int, mut_prob: float = 0.02
) -> List[Tuple[str, str]]:
    rng = np.random.default_rng(seed)
    chars = np.array(list("ACGT" if alphabet == "dna" else "ACDEFGHIKLMNPQRSTVWY"))
    S = len(chars)
    root = rng.integers(0, S, size=length, dtype=np.uint8)
    seqs = [root]
    for i in range(1, n_taxa):
        parent = seqs[int(rng.integers(0, i))].copy()
        mask = rng.random(length) < mut_prob
        k = int(mask.sum())
        if k:
            parent[mask] = (parent[mask] + rng.integers(1, S, size=k, dtype=np.uint8)) % S
        seqs.append(parent)
    return [(f"t{i:06d}", "".join(chars[s])) for i, s in enumerate(seqs)]


def _extract_internal_supports(newick: str) -> List[float]:
    import re
    out: List[float] = []
    for m in re.finditer(r"\)([0-9]+(?:\.[0-9]+)?)(?=:)", newick):
        out.append(float(m.group(1)))
    return out


def _peak_rss_mb() -> float:
    hwm_kb = 0
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    hwm_kb = int(line.split()[1])
                    break
    except OSError:
        pass
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(max(hwm_kb, ru_kb) / 1024.0, 2)


def run_null_suite(device: str = "cpu", threads: Optional[int] = None) -> Dict[str, Any]:
    """Run all 5 mandatory null & invariance control classes."""
    import cladon

    cl = cladon.Cladon(device=device, threads=threads)
    results: Dict[str, Any] = {}

    # Class 1: Depth / missing-data gradient on a star tree (must not create false >=95% clades)
    rng = np.random.default_rng(202601)
    dna_chars = np.array(list("ACGT"))
    fp95_star = 0
    total_internal = 0
    for rep in range(3):
        root = rng.integers(0, 4, size=300, dtype=np.uint8)
        aln = []
        for u in range(16):
            row = root.copy()
            m = rng.random(300) < 0.12
            row[m] = (row[m] + rng.integers(1, 4, size=int(m.sum()), dtype=np.uint8)) % 4
            arr = dna_chars[row]
            # Monotone missingness gradient across taxa (0% -> 40% N)
            drop = rng.random(300) < (0.40 * u / 15.0)
            arr[drop] = "N"
            aln.append((f"s{u:02d}", "".join(arr)))
        tr = cl.infer_tree(aln, alphabet="dna", use_indel_model=False)
        sups = _extract_internal_supports(tr.newick)
        total_internal += len(sups)
        fp95_star += sum(1 for s in sups if s >= 0.95)
    results["class1_star_missingness_gradient"] = {
        "fp_ge95": fp95_star,
        "n_internal": total_internal,
        "passed": fp95_star == 0,
    }

    # Class 2: Row shuffle, column shuffle, and DNA reverse-complement invariance
    y16 = _make_yule_alignment(16, 240, "dna", seed=202602, mut_prob=0.04)
    t_ref = cl.infer_tree(y16, alphabet="dna", use_indel_model=False)
    perm_r = np.random.default_rng(11).permutation(len(y16))
    perm_c = np.random.default_rng(12).permutation(len(y16[0][1]))
    y16_r = [y16[int(i)] for i in perm_r]
    y16_c = [(n, "".join(s[int(j)] for j in perm_c)) for n, s in y16]
    y16_rc = [(n, _revcomp_dna(s)) for n, s in y16]
    t_r = cl.infer_tree(y16_r, alphabet="dna", use_indel_model=False)
    t_c = cl.infer_tree(y16_c, alphabet="dna", use_indel_model=False)
    t_rc = cl.infer_tree(y16_rc, alphabet="dna", use_indel_model=False)
    inv_ok = (
        t_ref.newick == t_r.newick == t_c.newick == t_rc.newick
        and math.isclose(t_ref.loglik, t_r.loglik, abs_tol=1e-6)
        and math.isclose(t_ref.loglik, t_c.loglik, abs_tol=1e-6)
        and math.isclose(t_ref.loglik, t_rc.loglik, abs_tol=1e-6)
    )
    results["class2_shuffle_and_rc_invariance"] = {
        "row_exact": t_ref.newick == t_r.newick,
        "col_exact": t_ref.newick == t_c.newick,
        "rc_exact": t_ref.newick == t_rc.newick,
        "passed": inv_ok,
    }

    # Class 3: 5-seed determinism (0 split flips across 5 runs)
    nwks = [cl.infer_tree(y16, alphabet="dna", use_indel_model=False).newick for _ in range(5)]
    n_unique = len(set(nwks))
    results["class3_5seed_determinism"] = {
        "n_runs": 5,
        "n_unique_trees": n_unique,
        "flip_share": 0.0 if n_unique == 1 else 1.0,
        "passed": n_unique == 1,
    }

    # Class 4: Pairwise role-swap order invariance (A, B) == (B, A)
    p_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE"
    p_b = "MKTAYVAKQRQISFVKSYFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQLAAALE"
    r_ab = cl.align([("A", p_a), ("B", p_b)], alphabet="protein", run_null_calibration=False)
    r_ba = cl.align([("B", p_b), ("A", p_a)], alphabet="protein", run_null_calibration=False)
    swap_ok = (dict(zip(r_ab.names, r_ab.aligned_seqs)) == dict(zip(r_ba.names, r_ba.aligned_seqs)))
    results["class4_role_swap_symmetry"] = {
        "exact_match": swap_ok,
        "passed": swap_ok,
    }

    # Class 5: Structureless IID protein alignments across 3 sizes (must report homologous=False)
    aa_chars = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    iid_fps = 0
    iid_details: Dict[str, bool] = {}
    for n_seq in (16, 48, 96):
        rng_i = np.random.default_rng(202605 + n_seq)
        seqs = [(f"r{u}", "".join(aa_chars[rng_i.integers(0, 20, size=60)])) for u in range(n_seq)]
        msa = cl.align(seqs, alphabet="protein", run_null_calibration=True)
        iid_details[f"N={n_seq}"] = bool(msa.homologous)
        if msa.homologous:
            iid_fps += 1
    results["class5_structureless_iid_msa"] = {
        "false_positives": iid_fps,
        "by_size": iid_details,
        "passed": iid_fps == 0,
    }

    return results


def run_iupac_and_micro_benchmarks(device: str = "cpu", threads: Optional[int] = None) -> Dict[str, Any]:
    """Verify exact IUPAC ambiguity modeling, micro protein MSA, and Yule ML tree."""
    import cladon

    cl = cladon.Cladon(device=device, threads=threads)

    # A letter for several bases is compatible with each of them: across a branch with changes, N costs nothing, R excludes changes to C and T,
    # and Y needs a change from A.
    turn = {"A": "C", "C": "G", "G": "T", "T": "A"}

    def change(seq: str, every: int, first: int) -> str:
        return "".join(turn[ch] if i % every == first else ch for i, ch in enumerate(seq))

    core_a = "ACGTACGTACGTACGTACGTACGTACGTACGT" * 3
    core_b = change(core_a, 4, 0)
    cores = [core_a, change(core_a, 16, 1), core_b, change(core_b, 16, 2)]
    t_n, t_r, t_y = (
        cl.infer_tree([(f"t{k}", cores[k] + (letter if k > 1 else "A") * 16) for k in range(4)], alphabet="dna") for letter in "NRY"
    )
    iupac_ok = (t_n.loglik > t_r.loglik + 1.0) and (t_r.loglik > t_y.loglik + 1.0)

    # Micro protein MSA + homology detection
    t0 = time.perf_counter()
    prot_aln = _make_yule_alignment(12, 120, "protein", seed=202610, mut_prob=0.08)
    prot_unaligned = [(n, s.replace("-", "")) for n, s in prot_aln]
    msa_res = cl.align(prot_unaligned, alphabet="protein", run_null_calibration=True)
    msa_s = round(time.perf_counter() - t0, 3)

    # Synthetic 128-taxon Yule DNA ML tree
    t0 = time.perf_counter()
    y128 = _make_yule_alignment(128, 400, "dna", seed=202611, mut_prob=0.02)
    tree_res = cl.infer_tree(y128, alphabet="dna")
    tree_s = round(time.perf_counter() - t0, 3)

    return {
        "iupac_partial_ll": {
            "ll_N": round(float(t_n.loglik), 4),
            "ll_R": round(float(t_r.loglik), 4),
            "ll_Y": round(float(t_y.loglik), 4),
            "passed": iupac_ok,
        },
        "micro_protein_msa_12x120": {
            "wall_s": msa_s,
            "homologous": bool(msa_res.homologous),
            "homology_z": round(float(msa_res.homology_z), 3),
            "passed": bool(msa_res.homologous),
        },
        "yule_128x400_dna_tree": {
            "wall_s": tree_s,
            "loglik": round(float(tree_res.loglik), 4),
            "passed": math.isfinite(tree_res.loglik) and tree_res.newick.endswith(";"),
        },
    }


def _download_if_missing(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dst} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, str(dst))
        return dst.exists() and dst.stat().st_size > 0
    except Exception as exc:
        print(f"  [warn] Download failed for {url}: {exc}", flush=True)
        return False


def run_all_open_benchmarks(
    data_dir: Path, device: str = "cpu", threads: Optional[int] = None, include_megascale: bool = True
) -> Dict[str, Any]:
    """Download public open benchmarks into data_dir and benchmark CLADON + installed incumbents."""
    import cladon

    data_dir.mkdir(parents=True, exist_ok=True)
    cl = cladon.Cladon(device=device, threads=threads)
    out: Dict[str, Any] = {"data_dir": str(data_dir), "installed_incumbents": {}, "benchmarks": {}}

    for tool, hint in OPTIONAL_TOOLS.items():
        path = shutil.which(tool)
        out["installed_incumbents"][tool] = path if path else f"not installed ({hint})"

    # 1. Empirical Stamatakis alignments (public GitHub test-Datasets)
    for key, alpha in (
        ("stamatakis_dna_125", "dna"),
        ("stamatakis_dna_150", "dna"),
        ("stamatakis_prot_140", "protein"),
    ):
        meta = PUBLIC_DATASETS[key]
        fp = data_dir / meta["filename"]
        if _download_if_missing(meta["url"], fp):
            t0 = time.perf_counter()
            tr = cl.infer_tree(str(fp), alphabet=alpha)
            dt = round(time.perf_counter() - t0, 3)
            entry: Dict[str, Any] = {
                "cladon_wall_s": dt,
                "cladon_ll": round(float(tr.loglik), 4),
            }
            # Optional VeryFastTree / FastTreeMP head-to-head comparison when installed
            vft = shutil.which("VeryFastTree") or shutil.which("FastTreeMP")
            if vft:
                with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as tf:
                    recs = cladon.read_alignment(str(fp))
                    for nm, sq in recs:
                        tf.write(f">{nm}\n{sq}\n")
                    fa_tmp = tf.name
                try:
                    cmd = [vft] + (["-nt", "-gtr"] if alpha == "dna" else ["-lg"]) + [fa_tmp]
                    t0 = time.perf_counter()
                    p = subprocess.run(cmd, capture_output=True, text=True)
                    if p.returncode == 0:
                        entry[f"{Path(vft).name}_wall_s"] = round(time.perf_counter() - t0, 3)
                finally:
                    Path(fa_tmp).unlink(missing_ok=True)
            out["benchmarks"][key] = entry

    # 2. Public EBI Rfam non-coding RNA sample (first 10 moderate families from Rfam.seed.gz)
    rfam_gz = data_dir / PUBLIC_DATASETS["rfam_seed_gz"]["filename"]
    if _download_if_missing(PUBLIC_DATASETS["rfam_seed_gz"]["url"], rfam_gz):
        fams: List[Tuple[str, List[Tuple[str, str]]]] = []
        cur_id = ""
        cur_seqs: Dict[str, List[str]] = {}
        with gzip.open(rfam_gz, "rt", encoding="latin-1") as fh:
            for line in fh:
                if line.startswith("#=GF AC"):
                    cur_id = line.split()[-1]
                elif line.startswith("//"):
                    if 8 <= len(cur_seqs) <= 40:
                        recs = [(k, "".join(v).replace(".", "").replace("-", "")) for k, v in cur_seqs.items()]
                        if all(40 <= len(s) <= 300 for _, s in recs):
                            fams.append((cur_id, recs))
                    cur_id = ""
                    cur_seqs = {}
                    if len(fams) >= 10:
                        break
                elif line and not line.startswith("#"):
                    parts = line.split()
                    if len(parts) == 2:
                        cur_seqs.setdefault(parts[0], []).append(parts[1])
        t0 = time.perf_counter()
        hom_n = 0
        for _, recs in fams:
            r = cl.align(recs, alphabet="rna", run_null_calibration=True)
            if r.homologous:
                hom_n += 1
        out["benchmarks"]["rfam_public_ncrna_sample"] = {
            "n_families": len(fams),
            "homologous_detected": hom_n,
            "cladon_wall_s": round(time.perf_counter() - t0, 3),
        }

    # 3. Deterministic large-scale 50,000-taxon Yule DNA tree benchmark
    if include_megascale:
        y50_path = data_dir / "yule_50k_dna_400.fa"
        if not y50_path.exists():
            recs = _make_yule_alignment(50000, 400, "dna", seed=20261228, mut_prob=0.015)
            cladon.write_fasta(str(y50_path), recs)
            del recs
        t0 = time.perf_counter()
        tr50 = cl.infer_tree(str(y50_path), alphabet="dna")
        out["benchmarks"]["yule_50k_dna_400"] = {
            "cladon_wall_s": round(time.perf_counter() - t0, 3),
            "cladon_ll": round(float(tr50.loglik), 4),
            "peak_rss_mb": _peak_rss_mb(),
        }

    return out


def _print_summary(report: Dict[str, Any]) -> None:
    print("\n=== CLADON Reproducibility Summary ===")
    print(f"Version: {report['cladon_version']} | Mode: {report['mode']} | Wall: {report['total_wall_s']} s | Peak RSS: {report['peak_rss_mb']} MB")
    print("\n5-Class Null & Invariance Controls:")
    for k, v in report["nulls"].items():
        status = "PASS" if v.get("passed") else "FAIL"
        print(f"  [{status}] {k}: {v}")
    if "micro_benchmarks" in report:
        print("\nQuick Benchmarks:")
        for k, v in report["micro_benchmarks"].items():
            status = "PASS" if v.get("passed") else "FAIL"
            print(f"  [{status}] {k}: {v}")
    if "open_benchmarks" in report:
        print("\nOpen Benchmarks:")
        for k, v in report["open_benchmarks"]["benchmarks"].items():
            print(f"  {k}: {v}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce CLADON benchmarks and 5-class null controls.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="Fast self-contained verification (< 60 s, zero downloads).")
    mode.add_argument("--all", action="store_true", help="Download public open benchmarks and run full suite.")
    parser.add_argument("--data-dir", default="./data", help="Directory for downloaded public benchmark data (--all).")
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"], help="Execution device.")
    parser.add_argument("--threads", "-T", type=int, default=None, help="CPU thread count.")
    parser.add_argument("--skip-megascale", action="store_true", help="Skip 50k-taxon tree in --all mode.")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON results.")
    args = parser.parse_args(argv)

    import cladon

    t_start = time.perf_counter()
    nulls = run_null_suite(device=args.device, threads=args.threads)
    report: Dict[str, Any] = {
        "cladon_version": getattr(cladon, "__version__", "unknown"),
        "mode": "quick" if args.quick else "all",
        "device": args.device,
        "threads": args.threads,
        "nulls": nulls,
    }
    all_passed = all(v.get("passed", False) for v in nulls.values())

    if args.quick:
        micro = run_iupac_and_micro_benchmarks(device=args.device, threads=args.threads)
        report["micro_benchmarks"] = micro
        all_passed = all_passed and all(v.get("passed", False) for v in micro.values())
    else:
        report["open_benchmarks"] = run_all_open_benchmarks(
            Path(args.data_dir), device=args.device, threads=args.threads, include_megascale=not args.skip_megascale
        )

    report["total_wall_s"] = round(time.perf_counter() - t_start, 3)
    report["peak_rss_mb"] = _peak_rss_mb()
    report["all_passed"] = all_passed

    _print_summary(report)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON summary -> {args.json_out}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
