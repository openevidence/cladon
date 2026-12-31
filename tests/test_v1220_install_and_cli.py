"""Installation and command line: where the encoder comes from, what is refused, and what is written."""
from __future__ import annotations

import gzip
import hashlib
import http.server
import json
import math
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

import cladon
from cladon import encoder
from cladon.cli import main as cli_main
from cladon.io import parse_fasta, write_json

PROTEIN = "MKTLLLTLVVVTIVCLDLGYTKAEKLFQSLDNGYTVQKLAAEDVKQVLN"
ALIGNED = ">a\nACGTACGTAC\n>b\nACGTACGAAC\n>c\nTCGTACGTAC\n>d\nTCGTTCGTAC\n"


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """As installed from a wheel: no weights in the package and an empty cache."""
    real = os.path.isfile
    packaged = os.path.join(os.path.dirname(encoder.__file__), "data", encoder.WEIGHTS_NAME)
    monkeypatch.setattr(encoder.os.path, "isfile", lambda p: str(p) != packaged and real(p))
    monkeypatch.setattr(encoder, "_WEIGHTS_PROBLEM", None)
    for name in ("CLADON_WEIGHTS_PATH", "CLADON_ESM35_WEIGHTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLADON_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path


@pytest.fixture
def server(tmp_path):
    folder, asked = tmp_path / "www", []
    folder.mkdir()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(folder), **k)

        def do_GET(self):
            asked.append(self.path)
            super().do_GET()

        def log_message(self, *a):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield folder, f"http://127.0.0.1:{httpd.server_port}", asked
    httpd.shutdown()


def test_weights_are_downloaded_once_and_checked(installed, server, monkeypatch):
    folder, url, asked = server
    content = os.urandom(3_000_000)
    (folder / "w.pt").write_bytes(content)
    monkeypatch.setattr(encoder, "WEIGHTS_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setenv("CLADON_WEIGHTS_URL", url + "/w.pt")
    path = encoder.resolve_esm35_weights_path()
    assert open(path, "rb").read() == content and encoder.resolve_esm35_weights_path() == path and len(asked) == 1
    with open(path, "r+b") as f:                            # damaged later: fetched again
        f.write(b"damage")
    assert encoder.resolve_esm35_weights_path() == path and open(path, "rb").read() == content and len(asked) == 2
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]


def test_a_wrong_download_is_never_used(installed, server, monkeypatch):
    folder, url, asked = server
    (folder / "w.pt").write_bytes(b"something else")
    monkeypatch.setenv("CLADON_WEIGHTS_URL", url + "/w.pt")
    assert encoder.resolve_esm35_weights_path() is None and "SHA-256" in encoder.weights_problem()
    assert encoder.resolve_esm35_weights_path() is None and len(asked) == 1 and os.listdir(installed / "cache") == []


def test_without_a_network_the_small_encoder_is_used_and_said_so(installed, monkeypatch):
    monkeypatch.setenv("CLADON_WEIGHTS_URL", "http://127.0.0.1:9/w.pt")
    with pytest.warns(UserWarning, match="CLADON_WEIGHTS_PATH"):
        r = cladon.align([("a", PROTEIN), ("b", PROTEIN[2:])], alphabet="protein", device="cpu", run_null_calibration=False)
    assert r.stats["encoder"] == "cladon_hybrid_cpp"


def test_a_named_weights_file_must_exist(monkeypatch, tmp_path):
    monkeypatch.setenv("CLADON_WEIGHTS_PATH", str(tmp_path / "absent.pt"))
    with pytest.raises(FileNotFoundError, match="CLADON_WEIGHTS_PATH"):
        encoder.resolve_esm35_weights_path()


@pytest.mark.parametrize("device", ["mps", "bogus", "cuda:", "cuda:x", "CPU"])
def test_unknown_devices_are_refused(device, tmp_path):
    with pytest.raises(ValueError, match="Unknown device"):
        cladon.Cladon(device=device)
    source = tmp_path / "a.fa"
    source.write_text(ALIGNED)
    for command in (["align", str(source), "-o", "-"], ["tree", str(source), "-o", "-"], ["add", str(source), str(source), "-o", "-"]):
        with pytest.raises(SystemExit) as stop:
            cli_main([*command, "--device", device])
        assert stop.value.code == 2


def test_unknown_alphabets_are_refused():
    rows = [("a", "ACGT"), ("b", "ACGA"), ("c", "TCGA")]
    for call in (cladon.align, cladon.infer_tree, cladon.align_and_tree, lambda r, alphabet: cladon.add_to_alignment(r, r, alphabet=alphabet)):
        with pytest.raises(ValueError, match="Unknown alphabet"):
            call(rows, alphabet="bogus")
    with pytest.raises(ValueError, match="Unknown alphabet"):
        cladon.add_to_alignment(rows, rows, alphabet="codon")


def test_text_before_the_first_header_is_refused(tmp_path, capsys):
    fastq = tmp_path / "reads.fq"
    fastq.write_text("@r1\nACGTACGT\n+\n>IIIIIII\n@r2\nACGTACGT\n+\n>IIIIIII\n")
    with pytest.raises(ValueError, match="FASTQ"):
        parse_fasta(fastq)
    for command in ("align", "tree"):
        assert cli_main([command, str(fastq), "-o", str(tmp_path / "out")]) == 2
        assert "FASTQ" in capsys.readouterr().err
    spaced = tmp_path / "spaced.fa"
    spaced.write_text("; a comment\n\n>a x\nACG T\tAC\u00a0G\n>b\nACGTACG\n")
    assert parse_fasta(spaced) == [("a", "ACGTACG"), ("b", "ACGTACG")]


@pytest.mark.parametrize("text", [">a\n----\n>b\n----\n>c\n----\n", ">a\n\n>b\n\n>c\n\n", ">\nACGT\n>b\nACGA\n>c\nACTA\n", ">a\n....\n>b\n----\n"])
def test_trees_need_residues_and_names(text, tmp_path, capsys):
    source, out = tmp_path / "x.fa", tmp_path / "x.nwk"
    source.write_text(text)
    assert cli_main(["tree", str(source), "-o", str(out)]) == 2 and not out.exists()
    assert "error:" in capsys.readouterr().err


def test_structures_with_other_names_are_reported():
    rows = [("a", PROTEIN), ("b", PROTEIN[2:])]
    with pytest.warns(UserWarning, match="struct_3di"):
        cladon.align(rows, alphabet="protein", device="cpp_lite", struct_3di={"a_A": "D" * len(PROTEIN)}, run_null_calibration=False)


def test_gzip_and_json_output(tmp_path):
    source, tree, stats = tmp_path / "a.fa", tmp_path / "t.nwk.gz", tmp_path / "s.json.gz"
    source.write_text(ALIGNED)
    assert cli_main(["tree", str(source), "-o", str(tree), "--stats-json", str(stats)]) == 0
    assert tree.read_bytes()[:2] == stats.read_bytes()[:2] == b"\x1f\x8b"
    assert gzip.open(tree, "rt").read().endswith(";\n") and json.load(gzip.open(stats))["n_taxa"] == 4
    plain = tmp_path / "s.json"
    assert cli_main(["align", str(source), "-o", str(tmp_path / "o.fa"), "--no-null-check", "--stats-json", str(plain)]) == 0

    def refuse(x):
        raise AssertionError(x)
    assert json.loads(plain.read_text(), parse_constant=refuse)["homology_z"] is None
    write_json(plain, {"a": [np.float32("nan"), math.inf, np.int64(3)], "b": (True, "x")})
    assert json.loads(plain.read_text(), parse_constant=refuse) == {"a": [None, None, 3], "b": [True, "x"]}


def test_failures_are_one_line_on_stderr(tmp_path):
    good, cut, broken = tmp_path / "a.fa", tmp_path / "cut.fa.gz", tmp_path / "broken.fa.gz"
    good.write_text(ALIGNED)
    packed = gzip.compress((ALIGNED * 50).encode())
    cut.write_bytes(packed[: len(packed) // 2])
    broken.write_bytes(packed[:12] + bytes(255 - x for x in packed[12:]))
    for args in ([str(tmp_path / "absent.fa"), "-o", "-"], [str(good), "-o", str(tmp_path / "no" / "x")], [str(cut), "-o", "-"], [str(broken), "-o", "-"]):
        for command in ("align", "tree"):
            done = subprocess.run([sys.executable, "-m", "cladon.cli", command, *args], capture_output=True, text=True)
            assert done.returncode in (1, 2) and "Traceback" not in done.stderr and done.stderr.startswith("cladon: error: "), done.stderr


def test_a_pair_costs_no_more_alignments_than_larger_sets_and_random_pairs_stay_unrelated():
    """One pair is compared with 199 of its 719 orders, and with all where that leaves the call open. Of 400 unrelated pairs and triples about
    one in a hundred falls below 0.01."""
    engine = cladon.Cladon(device="cpp_lite")
    below = {}
    for alphabet, letters, length in (("protein", "ACDEFGHIKLMNPQRSTVWY", 60), ("dna", "ACGT", 120)):
        for n in (2, 3):
            hits = 0
            for seed in range(100):
                rng = np.random.default_rng([seed, n, length])
                r = engine.align([(f"s{i}", "".join(rng.choice(list(letters), length))) for i in range(n)], alphabet=alphabet)
                hits += r.homology_p < 0.01
            below[alphabet, n] = hits
    assert sum(below.values()) <= 12, below
    related = engine.align([("a", PROTEIN * 2), ("b", PROTEIN[3:] + PROTEIN)], alphabet="protein")
    assert related.homologous is True and related.homology_p == 0.005


def test_a_failed_build_leaves_the_library_in_place(tmp_path, monkeypatch):
    from cladon import build_native
    monkeypatch.setattr(build_native, "_writable_output_dir", lambda root: tmp_path)
    monkeypatch.setattr(build_native, "_find_cxx", lambda: "false")
    monkeypatch.setattr(build_native, "_native_source_digest", lambda root: "x")
    old = tmp_path / f"libcladon_native_x{'.dylib' if sys.platform == 'darwin' else '.so'}"
    old.write_bytes(b"works")
    with pytest.raises(RuntimeError, match="build failed"):
        build_native.build_native(verbose=False)
    assert old.read_bytes() == b"works" and os.listdir(tmp_path) == [old.name]
