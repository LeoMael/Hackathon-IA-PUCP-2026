"""Export the PyTorch checkpoints in models/*.pt to ONNX for a light, torch-free server.

    python -m models.export_onnx

Writes, for each checkpoint, models/onnx/<name>.onnx (the network) and models/onnx/<name>.npz
(normalization statistics and feature settings), plus models/st_features.py: the numpy feature
builders copied verbatim from train/st_unet.py so inference does not import torch.
Run it again whenever the .pt files change.
"""
import ast
import json
from pathlib import Path

import numpy as np
import torch

from models.inference import load_checkpoints

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FEATURES = ["abs_hours", "saturation_vapor_pressure", "build_period_context", "assemble_features",
            "build_synoptic_base", "build_static_terrain"]


def write_features():
    src = (REPO / "train" / "st_unet.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    parts = ['"""Numpy feature builders, copied verbatim from train/st_unet.py by models/export_onnx.py.',
             'Do not edit by hand: change train/st_unet.py and run `python -m models.export_onnx` again."""',
             "import math", "from datetime import datetime", "", "import numpy as np",
             "from scipy.ndimage import uniform_filter", ""]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in ("LOCAL_OFFSETS", "SYN_OFFSETS")
                                                for t in node.targets):
            parts.append(ast.get_source_segment(src, node))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FEATURES:
            parts += ["", "", ast.get_source_segment(src, node)]
    (HERE / "st_features.py").write_text("\n".join(parts) + "\n", encoding="utf-8")


def main():
    out = HERE / "onnx"
    out.mkdir(exist_ok=True)
    for item in load_checkpoints(device="cpu"):
        m, meta, name = item["model"], item["meta"], item["path"].stem
        xl = torch.zeros(2, int(meta["c_local"]), 70, 35)
        xs = torch.zeros(2, int(meta["c_syn"]), 17, 13)
        torch.onnx.export(m, (xl, xs), out / f"{name}.onnx", input_names=["xl", "xs"], output_names=["y"],
                          dynamic_axes={"xl": {0: "n"}, "xs": {0: "n"}, "y": {0: "n"}},
                          opset_version=17, dynamo=False)
        arrays = {f"stats_{k}": np.asarray(v) for k, v in meta["stats"].items()}
        arrays["rsd"] = np.asarray(meta["rsd"])
        if meta.get("extra_stats") is not None:
            arrays.update({f"extra_{k}": np.asarray(v) for k, v in meta["extra_stats"].items()})
        cfg = {k: meta[k] for k in ("arch", "seed", "local_offsets", "mean_windows")}
        cfg.update(advection=bool(meta.get("advection", False)), add_solar=bool(meta.get("add_solar", False)),
                   wind_anchor=float(meta.get("wind_anchor", 1.0)), source=item["path"].name)
        arrays["config"] = np.array(json.dumps(cfg))
        np.savez(out / f"{name}.npz", **arrays)
        print("exported", name)
    write_features()
    print("wrote", HERE / "st_features.py")


if __name__ == "__main__":
    main()
