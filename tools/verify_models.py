#!/usr/bin/env python3
# Copyright (c) 2026 Black Sesame Technologies. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Verify the complete NX-7100-D032-M YOLOv13 package inventory and SHA256 manifest.

This checks package completeness and provenance only.  It never labels a model
as board-validated; that status belongs to the evaluation evidence in the
manifest.
"""
import argparse
import hashlib
import os
import sys

FILES = ("metadata.bin", "weight_0.bin", "weight_1.bin", "low_level_dag_0.bin", "rvv_lib.bin")
CHIPS = ("a2000l",)
VARIANTS = ("yolov13n", "yolov13s", "yolov13l", "yolov13x")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(root):
    out = {}
    for chip in CHIPS:
        directory = os.path.join(root, "model", chip)
        if not os.path.isdir(directory):
            raise FileNotFoundError(directory)
        names = sorted(name for name in os.listdir(directory)
                       if os.path.isdir(os.path.join(directory, name)))
        unexpected = sorted(set(names) - set(VARIANTS))
        missing = sorted(set(VARIANTS) - set(names))
        if unexpected or missing:
            raise ValueError(f"{chip}: missing variants={missing}, unexpected variants={unexpected}")
        for name in names:
            package = os.path.join(directory, name)
            regular = {f for f in os.listdir(package)
                       if os.path.isfile(os.path.join(package, f))}
            extra = sorted(regular - set(FILES))
            absent = sorted(set(FILES) - regular)
            if absent or extra:
                raise ValueError(f"{chip}/{name}: missing={absent}, extra={extra}")
            out[f"{chip}/{name}"] = {
                f: {"size": os.path.getsize(os.path.join(package, f)),
                    "sha256": sha256(os.path.join(package, f))}
                for f in FILES
            }
    return out


def manifest_entries(path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for manifest verification") from exc
    with open(path, encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    chips = document.get("task", {}).get("chips", {}) or {}
    entries = {}
    for chip, variants in chips.items():
        for variant in variants or []:
            name = variant.get("variant")
            if not name:
                raise ValueError(f"manifest entry under {chip} has no variant")
            for filename, meta in (variant.get("files") or {}).items():
                entries[f"{chip}/{name}/{filename}"] = meta
    return document, entries


def update_manifest(path, packages):
    import yaml
    document, _ = manifest_entries(path) if os.path.isfile(path) else ({}, {})
    task = document.setdefault("task", {})
    chips = task.setdefault("chips", {})
    variants = chips.setdefault("a2000l", [])
    by_name = {v.get("variant"): v for v in variants}
    for key, files in packages.items():
        chip, name = key.split("/", 1)
        entry = by_name.setdefault(name, {"variant": name})
        entry["files"] = files
    chips["a2000l"] = [by_name[name] for name in VARIANTS]
    with open(path, "w", encoding="utf-8") as stream:
        yaml.safe_dump(document, stream, sort_keys=False, allow_unicode=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
    ap.add_argument("--update", action="store_true", help="update package file hashes in manifest.yaml")
    args = ap.parse_args()
    try:
        packages = scan(args.repo)
        manifest = os.path.join(args.repo, "manifest.yaml")
        if args.update:
            update_manifest(manifest, packages)
            print(f"updated {manifest} with {len(packages)} packages")
            return 0
        if not os.path.isfile(manifest):
            raise FileNotFoundError(manifest)
        _, expected = manifest_entries(manifest)
        mismatches = []
        for package, files in packages.items():
            for filename, meta in files.items():
                key = f"{package}/{filename}"
                if key not in expected:
                    mismatches.append(f"{key}: not listed in manifest")
                    continue
                if int(meta["size"]) != int(expected[key].get("size", -1)) or \
                        meta["sha256"] != expected[key].get("sha256"):
                    mismatches.append(f"{key}: size/sha256 mismatch")
        listed = {key.rsplit("/", 1)[0] for key in expected}
        found = set(packages)
        for package in sorted(listed - found):
            mismatches.append(f"{package}: listed in manifest but package is absent")
        if mismatches:
            print("\n".join(mismatches))
            return 1
        print(f"all {len(packages)} packages complete, exact inventory and SHA256 match manifest.yaml")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"verify_models: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
