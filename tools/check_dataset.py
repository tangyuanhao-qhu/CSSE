#!/usr/bin/env python3
"""Check that one of the public CSSE dataset layouts is complete."""

import argparse
import json
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_config(name_or_path):
    path = name_or_path
    if not os.path.isfile(path):
        path = os.path.join(ROOT, "configs", name_or_path + ".json")
    with open(path, "r") as handle:
        return json.load(handle)


def require(path, errors):
    if not os.path.isdir(path):
        errors.append("missing directory: {}".format(path))


def check_loveda(root, cfg):
    for split in ("Train", cfg["val_split"]):
        for domain in cfg["domains"]:
            require(os.path.join(root, split, domain, cfg["image_dir"]), errors)
            if split != cfg["test_split"]:
                require(os.path.join(root, split, domain, cfg["mask_dir"]), errors)


def check_isprs(root, cfg):
    for split in (cfg["train_split"], cfg["test_split"]):
        require(os.path.join(root, split, cfg["image_dir"]), errors)
        require(os.path.join(root, split, cfg["mask_dir"]), errors)


def check_grasscloud(root, cfg):
    for split in (cfg["train_split"], cfg["val_split"]):
        require(os.path.join(root, cfg["image_dir"], split), errors)
        require(os.path.join(root, cfg["mask_dir"], split), errors)
    if cfg.get("test_split"):
        require(os.path.join(root, cfg["image_dir"], cfg["test_split"]), errors)
        require(os.path.join(root, cfg["mask_dir"], cfg["test_split"]), errors)


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=[
    "loveda", "potsdam", "vaihingen", "grass", "cloud"])
parser.add_argument("--root", required=True)
args = parser.parse_args()
cfg = load_config(args.dataset)
errors = []
if cfg["layout"] == "loveda":
    check_loveda(args.root, cfg)
elif cfg["layout"] == "isprs_processed":
    check_isprs(args.root, cfg)
else:
    check_grasscloud(args.root, cfg)
if errors:
    print("dataset check failed for {}:".format(args.dataset))
    print("\n".join("- " + item for item in errors))
    raise SystemExit(1)
print("dataset layout OK:", args.dataset, args.root)
