import argparse
import csv
import gzip
import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .anatomy import FloatArray, finite

GENES = ("CA9", "VEGFA", "NDRG1", "PGK1", "TGFB1", "POSTN", "FAP", "COL1A1")


@dataclass(frozen=True)
class Source:
    name: str
    md5: str


def metadata(path: Path, rna: bool) -> dict[str, list[Source]]:
    data = json.loads(path.read_text())["data"]
    hits = data["hits"]
    if data["pagination"]["total"] != len(hits):
        raise ValueError("incomplete GDC export")
    result: dict[str, list[Source]] = {}
    seen = set()
    for hit in hits:
        if hit["file_id"] in seen:
            raise ValueError("duplicate GDC file")
        seen.add(hit["file_id"])
        if hit.get("access", "open") != "open":
            continue
        expected = "Gene Expression Quantification" if rna else "Gene Level Copy Number"
        if hit["data_type"] != expected:
            continue
        if rna and hit["analysis"]["workflow_type"] != "STAR - Counts":
            continue
        if len(hit["cases"]) != 1:
            raise ValueError("ambiguous case linkage")
        case = hit["cases"][0]
        if case["project"]["project_id"] != "TCGA-PRAD":
            continue
        samples = {
            s["submitter_id"] for s in case["samples"] if s["sample_type"] == "Primary Tumor"
        }
        if not samples:
            continue
        if len(samples) != 1:
            raise ValueError("ambiguous primary specimen")
        sample = samples.pop()
        if len(sample.split("-")) != 4 or not sample.startswith("TCGA-"):
            raise ValueError("invalid specimen barcode")
        name = hit["file_name"]
        if not name or Path(name).name != name:
            raise ValueError("invalid file name")
        result.setdefault(sample, []).append(Source(name, hit["md5sum"]))
    return result


def include(path: Path | None, available: set[str]) -> set[str]:
    if path is None:
        return available
    lines = path.read_text().splitlines()
    selected = set(lines)
    if not lines or len(lines) != len(selected) or not selected <= available:
        raise ValueError("duplicate, empty or unavailable selection")
    return selected


def checked(values: list[float]) -> FloatArray:
    array = finite(np.asarray(values, dtype=float))
    if np.any(array < 0):
        raise ValueError("negative TPM")
    return array


def star(path: Path, source: Source) -> FloatArray:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != source.md5:
            raise ValueError("GDC checksum mismatch")
    found = {}
    with path.open(newline="") as stream:
        rows = csv.DictReader((s for s in stream if not s.startswith("#")), delimiter="\t")
        if not {"gene_name", "tpm_unstranded"} <= set(rows.fieldnames or []):
            raise ValueError("expected GDC STAR TPM")
        for row in rows:
            gene = row["gene_name"]
            if gene not in GENES:
                continue
            if gene in found:
                raise ValueError("ambiguous symbol")
            found[gene] = float(row["tpm_unstranded"])
    if len(found) != len(GENES):
        raise ValueError("incomplete expression panel")
    return checked([found[g] for g in GENES])


def prostate(path: Path) -> set[str]:
    selected = set()
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if not {"SAMPID", "SMTSD"} <= set(rows.fieldnames or []):
            raise ValueError("expected GTEx sample annotations")
        for row in rows:
            if row["SMTSD"] == "Prostate":
                if row["SAMPID"] in selected:
                    raise ValueError("duplicate annotation")
                selected.add(row["SAMPID"])
    if not selected:
        raise ValueError("no prostate annotations")
    return selected


def header(stream: TextIO) -> tuple[int, list[str]]:
    if stream.readline().strip() != "#1.2":
        raise ValueError("expected GCT 1.2")
    n, m = map(int, stream.readline().split())
    fields = stream.readline().rstrip("\r\n").split("\t")
    samples = fields[2:]
    if (
        fields[:2] != ["Name", "Description"]
        or m != len(samples)
        or len(set(samples)) != m
        or n < 1
    ):
        raise ValueError("malformed GCT header")
    return n, samples


def gtex(path: Path, selected: set[str]) -> FloatArray:
    with gzip.open(path, "rt") as stream:
        n, samples = header(stream)
        indices = [i for i, s in enumerate(samples) if s in selected]
        if not indices or len(indices) != len(selected):
            raise ValueError("missing GTEx sample")
        found = {}
        count = 0
        for line in stream:
            count += 1
            _, gene, values = line.rstrip("\r\n").split("\t", 2)
            if gene not in GENES:
                continue
            if gene in found:
                raise ValueError("ambiguous GCT symbol")
            cells = values.split("\t")
            if len(cells) != len(samples):
                raise ValueError("truncated GCT row")
            found[gene] = checked([float(cells[i]) for i in indices])
        if count != n or len(found) != len(GENES):
            raise ValueError("incomplete GTEx matrix")
    return np.column_stack([found[g] for g in GENES])


def compare(benign: FloatArray, tumour: FloatArray) -> dict[str, float]:
    scores = []
    for array in (benign, tumour):
        if (
            array.ndim != 2
            or array.shape[1] != len(GENES)
            or len(array) < 2
            or (finite(array) < 0).any()
        ):
            raise ValueError("invalid panel matrix")
        scores.append(np.log2(1 + array).mean(axis=1))
    a, b = scores
    pooled = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (
        len(a) + len(b) - 2
    )
    if not pooled:
        raise ValueError("no within-cohort variation")
    return {
        "benign_mean": float(a.mean()),
        "tumour_mean": float(b.mean()),
        "standardized_difference": float((a.mean() - b.mean()) / np.sqrt(pooled)),
    }


def audit(
    root: Path, tcga_list: Path | None = None, gtex_list: Path | None = None, full: bool = False
) -> dict[str, Any]:
    rna = metadata(root / "rna.json", True)
    cnv = metadata(root / "cnv.json", False)
    paired = include(tcga_list, set(rna) & set(cnv))
    if not paired:
        raise ValueError("no paired specimens")
    people = Counter(s.rsplit("-", 1)[0] for s in paired)
    annotated = prostate(root / "samples.txt")
    matrix = root / "gene_tpm.gct.gz"
    with gzip.open(matrix, "rt") as stream:
        _, samples = header(stream)
    selected = include(gtex_list, annotated.intersection(samples))
    if not selected:
        raise ValueError("no matching prostate samples")
    sources = [files[0] for s, files in rna.items() if s in paired and len(files) == 1]
    wanted = {f.name for f in sources}
    local = {}
    for path in root.rglob("*"):
        if path.name in wanted and path.is_file():
            if path.name in local:
                raise ValueError("duplicate expression download")
            local[path.name] = path
    arrays = [star(local[f.name], f) for f in sources if f.name in local]
    result: dict[str, Any] = {
        "primary_rna_specimens": len(rna),
        "copy_number_specimens": len(cnv),
        "paired_specimens": len(paired),
        "paired_participants": len(people),
        "participants_with_repeats": sum(v > 1 for v in people.values()),
        "ambiguous_rna": len(paired) - len(sources),
        "verified_star_files": len(arrays),
        "gtex_annotated_prostate": len(annotated),
        "gtex_matched": len(selected),
        "gtex_matrix_columns": len(samples),
        "comparison": "NOT_RUN",
    }
    if full:
        if len(people) != len(paired) or len(arrays) != len(paired):
            raise ValueError("require one matched, verified RNA file per participant")
        result["exploratory"] = compare(gtex(matrix, selected), np.stack(arrays))
        result["comparison"] = "PASS"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--tcga-list", type=Path)
    parser.add_argument("--gtex-list", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    result = audit(args.root, args.tcga_list, args.gtex_list, args.full)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("%s", json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
