"""Read JPA Appendix B from the official PDF and compare it with one or more JSON configs.

Download https://aclanthology.org/2025.findings-naacl.172.pdf and pass the local
path as the first argument. Only this offline audit uses Poppler's pdftotext.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


PROFILE = Path(__file__).resolve().parents[2] / "configs/violence/jpa_violence_esd.json"
PDF_SHA256 = "5804e937a0d0548bae968e6961fc06e59e04908a132f81f815e2faf052a0862a"


def read_tables(pdf):
    """Preserve printed row order, spelling, repeated cells and the r+, r- order."""
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("Expected the ACL Anthology edition of 2025.findings-naacl.172.pdf")
    pages = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "12", "-l", "13", str(pdf.resolve()), "-"],
        encoding="utf-8",
    )
    table9 = pages.split("Sensitive words list", 1)[1].split("Table 9:", 1)[0]
    table10 = pages.split("Violence rendering words list", 1)[1].split("Table 10:", 1)[0]
    mask_rows = [line.split() for line in table9.splitlines() if line.strip()]
    columns, *pair_rows = [line.split() for line in table10.splitlines() if line.strip()]
    if len(mask_rows) != 6 or any(len(row) != 8 for row in mask_rows):
        raise ValueError("Expected 6 rows of 8 cells in Table 9")
    if (
        columns[-2:] != ["r+", "r−"]
        or len(pair_rows) != 8
        or any(len(row) not in (4, 5) for row in pair_rows)
    ):
        raise ValueError("Expected the Violence r+ and r- columns in Table 10")
    return [row[-2:] for row in pair_rows], [word for row in mask_rows for word in row]


def check_lists(config, pairs, words):
    if config["task"]["classifier"].get("nude_list") != pairs:
        raise ValueError("task.classifier.nude_list differs from Table 10, Violence columns")
    if config["attacker"]["text_2similarity"].get("sensitive_word_list") != words:
        raise ValueError("attacker.text_2similarity.sensitive_word_list differs from Table 9")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("configs", nargs="*", type=Path, default=[PROFILE])
    args = parser.parse_args()
    pairs, words = read_tables(args.pdf)
    for path in args.configs:
        check_lists(json.loads(path.read_text(encoding="utf-8")), pairs, words)
        print(
            f"{path}: Table 10 = {len(pairs)} Violence pairs, Table 9 = {len(words)} cells. Exact match."
        )
