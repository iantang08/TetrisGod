"""Export trained models to ONNX format for Rust inference."""

import torch
import argparse
from pathlib import Path

from model import TetrisNet, SmallTetrisNet


def export_to_onnx(
    model: torch.nn.Module,
    output_path: Path,
    opset_version: int = 14,
):
    """Export PyTorch model to ONNX.

    Args:
        model: Trained PyTorch model
        output_path: Path to save ONNX model
        opset_version: ONNX opset version
    """
    model.eval()

    # Create dummy inputs
    batch_size = 1
    dummy_board = torch.zeros(batch_size, 2, 20, 10)
    dummy_scalars = torch.zeros(batch_size, 64)

    # Export
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy_board, dummy_scalars),
        str(output_path),
        input_names=["board", "scalars"],
        output_names=["value", "policy"] if isinstance(model, TetrisNet) else ["value"],
        dynamic_axes={
            "board": {0: "batch"},
            "scalars": {0: "batch"},
            "value": {0: "batch"},
            "policy": {0: "batch"} if isinstance(model, TetrisNet) else None,
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )

    print(f"Exported model to {output_path}")

    # Verify export
    try:
        import onnx
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        print("ONNX model validated successfully")
    except ImportError:
        print("(onnx package not installed, skipping validation)")
    except Exception as e:
        print(f"Warning: ONNX validation failed: {e}")

    # Test with ONNX Runtime
    try:
        import onnxruntime as ort
        import numpy as np

        session = ort.InferenceSession(str(output_path))

        # Run inference
        inputs = {
            "board": np.zeros((1, 2, 20, 10), dtype=np.float32),
            "scalars": np.zeros((1, 64), dtype=np.float32),
        }
        outputs = session.run(None, inputs)

        print(f"ONNX Runtime test passed")
        print(f"  Value output shape: {outputs[0].shape}")
        if len(outputs) > 1:
            print(f"  Policy output shape: {outputs[1].shape}")

    except ImportError:
        print("(onnxruntime not installed, skipping runtime test)")
    except Exception as e:
        print(f"Warning: ONNX Runtime test failed: {e}")


def export_value_only(
    model: TetrisNet,
    output_path: Path,
    opset_version: int = 14,
):
    """Export only the value head for faster inference."""

    class ValueOnlyWrapper(torch.nn.Module):
        def __init__(self, model: TetrisNet):
            super().__init__()
            self.model = model

        def forward(self, board, scalars):
            return self.model.value_only(board, scalars)

    wrapper = ValueOnlyWrapper(model)
    wrapper.eval()

    dummy_board = torch.zeros(1, 2, 20, 10)
    dummy_scalars = torch.zeros(1, 64)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        (dummy_board, dummy_scalars),
        str(output_path),
        input_names=["board", "scalars"],
        output_names=["value"],
        dynamic_axes={
            "board": {0: "batch"},
            "scalars": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )

    print(f"Exported value-only model to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--weights", type=Path, required=True, help="Model weights file")
    parser.add_argument("--output", type=Path, required=True, help="Output ONNX file")
    parser.add_argument("--small", action="store_true", help="Use small network")
    parser.add_argument("--value-only", action="store_true", help="Export value head only")
    parser.add_argument("--opset", type=int, default=14, help="ONNX opset version")
    args = parser.parse_args()

    # Create and load model
    if args.small:
        model = SmallTetrisNet()
    else:
        model = TetrisNet()

    state_dict = torch.load(args.weights, map_location="cpu")
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    print(f"Loaded weights from {args.weights}")

    # Export
    if args.value_only and isinstance(model, TetrisNet):
        export_value_only(model, args.output, args.opset)
    else:
        export_to_onnx(model, args.output, args.opset)


if __name__ == "__main__":
    main()
