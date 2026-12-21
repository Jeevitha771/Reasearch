"""Reconstruct the frozen primary AP contrast using aggregate records only."""

import argparse
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from zipfile import ZipFile


PANEL = "results/evaluation/0cb581a12fb5e83c8e76890d"


def reconstruct(read_bytes, panel=PANEL):
    def verified_json(name, expected):
        raw = read_bytes(f"{panel}/{name}")
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"hash mismatch for {name}")
        return json.loads(raw)

    lock = json.loads(read_bytes(f"{panel}/primary/completion-lock.json"))
    protocol = verified_json("protocol.json", lock["protocol_sha256"])
    plan = protocol["plan"]
    planned = plan["shards"]["primary"]
    contrast = plan["evaluation"]["primary"]
    left, right = contrast["contrast"]
    key = contrast["metric"]
    hashes = lock["shard_file_hashes"]
    summary = verified_json("primary/summary.json", hashes["summary.json"])
    if summary["status"] != "complete" or summary["completed_cells"] != len(planned["seeds"]) * len(planned["methods"]):
        raise ValueError("no completed paired evaluation")
    differences = {}
    for seed in planned["seeds"]:
        name = f"test-results/seed-{seed}.json"
        one = verified_json(f"primary/{name}", hashes[name])
        if (one["seed"] != seed or set(one["arms"]) != set(planned["methods"])
                or one["evaluation_seed"] != plan["evaluation_seeds"][str(seed)]):
            raise ValueError("unpaired, incomplete or misidentified test result")
        arms = one["arms"]
        differences[str(seed)] = arms[left]["metrics"][key] - arms[right]["metrics"][key]
    recorded = summary["paired_guarded_minus_baseline"][right]
    effect = fsum(differences.values()) / len(differences)
    if (differences != {seed: row[key] for seed, row in recorded["by_seed"].items()}
            or not isclose(effect, recorded["intervals"][key]["mean_difference"], abs_tol=1e-15)):
        raise ValueError("reconstructed contrast disagrees with the locked report")
    return {"metric": key, "contrast": [left, right], "pairs": len(differences),
            "mean_difference": effect, "by_seed": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="read aggregate records directly from this ZIP")
    args = parser.parse_args()
    if args.archive:
        with ZipFile(args.archive) as archive:
            result = reconstruct(archive.read)
    else:
        result = reconstruct(lambda name: Path(name).read_bytes())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
