"""Fold batch-norm and export the trained CNN to a small ONNX file.

Dynamic int8 is preferred. If quantization disagrees with the float model on
the test subset, the float32 network is what gets shipped instead.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

from categories import CATEGORIES, write_labels
from model import DoodleCNN

ROOT = Path(__file__).resolve().parent


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    if conv.bias is not None:
        raise ValueError("conv should not have bias before batch-norm")
    weight = conv.weight.detach()
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    scale = gamma / torch.sqrt(var + bn.eps)
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        fused.weight.copy_(weight * scale.reshape(-1, 1, 1, 1))
        fused.bias.copy_(beta - mean * scale)
    return fused


class DoodleCNNExport(nn.Module):
    """Eval-mode network with batch-norm folded into convolutions."""

    def __init__(self, source: DoodleCNN) -> None:
        super().__init__()
        self.conv1 = fuse_conv_bn(source.conv1, source.bn1)
        self.conv2 = fuse_conv_bn(source.conv2, source.bn2)
        self.conv3 = fuse_conv_bn(source.conv3, source.bn3)
        self.conv4 = fuse_conv_bn(source.conv4, source.bn4)
        self.fc = nn.Linear(source.fc.in_features, source.fc.out_features)
        self.fc.load_state_dict(source.fc.state_dict())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = F.relu(self.conv1(x))
        hidden = F.max_pool2d(features, 2)
        hidden = F.max_pool2d(F.relu(self.conv2(hidden)), 2)
        hidden = F.max_pool2d(F.relu(self.conv3(hidden)), 2)
        hidden = F.relu(self.conv4(hidden))
        pooled = F.adaptive_avg_pool2d(hidden, 1).flatten(1)
        return self.fc(pooled), features


def export_fp32(model: nn.Module, path: Path) -> None:
    dummy = torch.zeros(1, 1, 28, 28)
    model.eval()
    try:
        torch.onnx.export(
            model,
            dummy,
            str(path),
            input_names=["input"],
            output_names=["logits", "conv1"],
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            str(path),
            input_names=["input"],
            output_names=["logits", "conv1"],
            opset_version=17,
        )


def session_outputs(path: Path, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [output.name for output in session.get_outputs()]
    logits_parts: list[np.ndarray] = []
    map_parts: list[np.ndarray] = []
    for row in inputs:
        result = session.run(names, {"input": row[None].astype(np.float32)})
        by_name = dict(zip(names, result))
        logits_name = "logits" if "logits" in by_name else names[0]
        conv_name = "conv1" if "conv1" in by_name else names[1]
        logits_parts.append(by_name[logits_name])
        map_parts.append(by_name[conv_name])
    return np.concatenate(logits_parts, axis=0), np.concatenate(map_parts, axis=0)


def agreement(left: np.ndarray, right: np.ndarray) -> float:
    return float((left.argmax(axis=1) == right.argmax(axis=1)).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the doodle CNN to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "doodle_cnn.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "quickdraw.npz")
    parser.add_argument("--metrics", type=Path, default=ROOT / "artifacts" / "metrics.json")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "model.onnx")
    parser.add_argument(
        "--web-dir",
        type=Path,
        default=ROOT.parent / "web" / "public",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_classes = checkpoint.get("classes")
    expected = [category.slug for category in CATEGORIES]
    if saved_classes != expected:
        raise SystemExit("checkpoint classes do not match categories.py")

    source = DoodleCNN(num_classes=len(CATEGORIES))
    source.load_state_dict(checkpoint["state_dict"])
    source.eval()
    exported = DoodleCNNExport(source).eval()

    probe = torch.rand(4, 1, 28, 28)
    with torch.no_grad():
        source_logits, source_maps = source(probe)
        export_logits, export_maps = exported(probe)
    if not torch.allclose(source_logits, export_logits, atol=1e-4, rtol=1e-4):
        raise SystemExit("folded network logits do not match the trained network")
    if not torch.allclose(source_maps, export_maps, atol=1e-4, rtol=1e-4):
        raise SystemExit("folded feature maps do not match the trained network")

    fp32_path = args.out.with_name("model_fp32.onnx")
    export_fp32(exported, fp32_path)

    data = np.load(args.data)
    test_images = data["images"][data["split"] == 2][:256]
    sample = np.ascontiguousarray(test_images[:, None, :, :]).astype(np.float32) / 255.0
    fp32_logits, fp32_maps = session_outputs(fp32_path, sample)

    int8_path = args.out.with_name("model_int8.onnx")
    class_agreement = 0.0
    map_correlation = 0.0
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        )
        int8_logits, int8_maps = session_outputs(int8_path, sample)
        class_agreement = agreement(fp32_logits, int8_logits)
        map_correlation = float(np.corrcoef(fp32_maps.reshape(-1), int8_maps.reshape(-1))[0, 1])
        print(
            f"int8 agreement={class_agreement:.4f} conv1 corr={map_correlation:.4f}",
            flush=True,
        )
    except Exception as error:  # quantization is optional; fp32 remains valid
        print(f"int8 quantization skipped: {error}", flush=True)

    use_int8 = class_agreement >= 0.98 and map_correlation >= 0.9 and int8_path.exists()
    chosen = int8_path if use_int8 else fp32_path
    quantization = "dynamic-int8" if use_int8 else "fp32"
    shutil.copyfile(chosen, args.out)
    args.web_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(chosen, args.web_dir / "model.onnx")
    write_labels(args.web_dir / "labels.json")

    metrics: dict[str, object] = {}
    if args.metrics.exists():
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    metrics.update(
        {
            "quantization": quantization,
            "onnx_bytes": args.out.stat().st_size,
            "onnx_opset": 17,
            "int8_agreement": class_agreement,
            "int8_conv1_correlation": map_correlation,
            "input_name": "input",
            "outputs": ["logits", "conv1"],
        }
    )
    args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(args.metrics, args.web_dir / "metrics.json")
    fp32_path.unlink(missing_ok=True)
    if use_int8:
        int8_path.unlink(missing_ok=True)
    else:
        int8_path.unlink(missing_ok=True)
    print(f"shipped {quantization} {args.out} ({args.out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
