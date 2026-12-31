"""What every built wheel must do before it is published: python tests/wheel_check.py [encoder weights]
Without a file the weights are downloaded, as for a user."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if len(sys.argv) > 1:
    os.environ["CLADON_WEIGHTS_PATH"] = sys.argv[1]
import cladon

here = Path(cladon.__file__).parent
assert not list(here.glob("data/*.pt")), "encoder weights inside the wheel"
assert sys.platform.startswith("linux") or not list(here.glob("data/*.fatbin")), "GPU code in a wheel that cannot use it"
size = sum(f.stat().st_size for f in here.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
assert size < 40e6, size

protein = "MKTLLLTLVVVTIVCLDLGYTKAEKLFQSLDNGYTVQKLAAEDVKQVLN"
family = [("a", protein), ("b", protein[:20] + "SV" + protein[22:]), ("c", protein[3:]), ("d", protein.replace("L", "I", 2)), ("e", protein[:-4])]
msa, tree = cladon.align_and_tree(family, alphabet="protein")
assert msa.stats["encoder"] == "cladon_esm35" and msa.homologous is True and len({len(s) for s in msa.aligned_seqs}) == 1
assert all(f"{n}:" in tree.newick for n in "abcde") and tree.loglik < 0
assert cladon.align(family[:2], device="cpp_lite").homologous is True
rna = cladon.align([("r1", "AUGCGUAUGCUAUGCUAGCU"), ("r2", "AUGCGCAUGCUUUGCUAGCU")])
assert rna.alphabet == "rna" and "U" in rna.aligned_seqs[0] and "T" not in rna.aligned_seqs[0]

with tempfile.TemporaryDirectory() as d:
    source, out, stats = Path(d) / "in.fa", Path(d) / "tree.nwk", Path(d) / "stats.json"
    source.write_text("".join(f">{n}\n{s}\n" for n, s in zip(msa.names, msa.aligned_seqs)))
    run = lambda *a: subprocess.run([sys.executable, "-m", "cladon.cli", *map(str, a)], capture_output=True, text=True)
    assert run("--version").stdout.strip().endswith(cladon.__version__)
    done = run("tree", source, "-o", out, "--stats-json", stats)
    assert done.returncode == 0, done.stderr
    assert out.read_text().strip() == tree.newick and json.loads(stats.read_text())["n_taxa"] == 5
    assert run("tree", Path(d) / "absent.fa", "-o", out).returncode == 1
print("wheel ok", cladon.__version__, f"{size / 1e6:.1f} MB installed")
