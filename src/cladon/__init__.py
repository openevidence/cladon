"""CLADON: Structure-Aware Multiple Sequence Alignment & Phylogenetic Tree Inference (no dataset-specific tuning)."""
from .engine import Cladon, MSAResult, PhyloResult, align, add_to_alignment, infer_tree, align_and_tree
from .io import parse_fasta, write_fasta

__version__ = "1.14.1"
__all__ = [
    "Cladon", "MSAResult", "PhyloResult",
    "align", "add_to_alignment", "infer_tree", "align_and_tree",
    "parse_fasta", "write_fasta", "__version__",
]
