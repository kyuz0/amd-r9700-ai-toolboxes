#!/usr/bin/python3
"""Project Maya DeepSeek 1214 on four Radeon AI PRO R9700 GPUs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path("/opt/maya")


def prepare():
    parser = argparse.ArgumentParser(description="Index a Maya-XS bundle in place.")
    parser.add_argument("--family", choices=["deepseek"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drafter", type=Path, required=True)
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    vision = model.parent / "vision"
    for part in ("vision.json", "vision.bin"):
        if not (vision / part).is_file():
            parser.error(f"Missing {vision / part}")
    subprocess.run([sys.executable, str(ROOT / "tools/ds4/pack_gguf.py"),
                    "--model", str(model), "--out", str(args.output.resolve()),
                    "--vision", str(vision), "--drafter", str(args.drafter.resolve(strict=True))],
                   cwd=ROOT, check=True)


def serve():
    parser = argparse.ArgumentParser(description="Serve Maya-XS on four R9700 GPUs.")
    parser.add_argument("--family", choices=["deepseek"], required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--model-name", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--mode", choices=["baseline", "dspark"], default="baseline")
    parser.add_argument("--draft-tokens", type=int)
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.context <= 0 or not 1 <= args.port <= 65535:
        parser.error("Expected a positive context and valid TCP port")
    pack = args.pack.resolve(strict=True)
    env = {"MAYA_VRAM_RESERVE_SETUP_MB": "3072"}
    if args.draft_tokens is not None:
        if args.mode != "dspark" or args.draft_tokens < 1:
            parser.error("Draft tokens require DSpark and a positive count")
        env["DS4_DSPARK_MAX"] = str(args.draft_tokens)
    native = ["--pack", str(pack), "--max-context", str(args.context),
              "--tp", "1", "--reserve-mib", "3072", "--gpus", "0,1,2,3",
              "--dspark", "on" if args.mode == "dspark" else "none"]
    if args.no_vision:
        native.extend(["--vision", "off"])
    config = {
        "exe": str(ROOT / "build-hip/maya-ds4"), "args": native, "cwd": str(ROOT),
        "tokenizer": str(pack / "tokenizer"), "model_name": args.model_name,
        "backend": "hip", "gpu": [0, 1, 2, 3], "gpus_asked": True, "parallel": 1,
        "open_browser": False, "prevent_sleep": False, "env": env, "log": "/dev/stderr",
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "reasoning_effort": "high"
    }
    path = Path(tempfile.mkdtemp(prefix="maya-")) / "config.json"
    path.write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)
    os.execv(sys.executable, [sys.executable, str(ROOT / "serve/server.py"),
                             "--engine", "maya", "--config", str(path),
                             "--host", args.host, "--port", str(args.port)])


if __name__ == "__main__":
    name = Path(sys.argv[0]).name
    if name == "maya-version":
        print((ROOT / "toolbox-provenance.json").read_text())
    elif name == "maya-prepare":
        prepare()
    else:
        serve()
