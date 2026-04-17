"""
Export trained model to ONNX format for inference optimization.
"""

import torch
import sys
from pathlib import Path

from config import InferenceConfig
from models import create_model


def export_to_onnx(
    model_path: str,
    output_path: str = "weights/model_best.onnx",
    input_size: int = 1024,
):
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model_path: Path to PyTorch checkpoint
        output_path: Path to save ONNX model
        input_size: Input image size
    """
    print(f"Loading model from {model_path}")
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_model(num_classes=2, pretrained=False, device=device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded successfully")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, input_size, input_size, device=device)
    
    print(f"Exporting to ONNX...")
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['image'],
        output_names=['mask', 'boundary', 'distance'],
        opset_version=14,
        do_constant_folding=True,
        verbose=False,
    )
    
    print(f"✓ Model exported to {output_path}")
    
    # Verify
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX model verification passed")
    except ImportError:
        print("⚠ ONNX not installed, skipping verification")
    except Exception as e:
        print(f"✗ ONNX verification failed: {e}")


def quantize_onnx(model_path: str, output_path: str = "weights/model_best_quantized.onnx"):
    """
    Quantize ONNX model to INT8 for even faster inference.
    
    Args:
        model_path: Path to ONNX model
        output_path: Path to save quantized model
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        print(f"Quantizing ONNX model...")
        
        quantize_dynamic(
            model_path,
            output_path,
            optimize_model=True,
            per_channel=False,
            reduce_range=False,
            weight_type=QuantType.QInt8,
        )
        
        print(f"✓ Quantized model saved to {output_path}")
    
    except ImportError:
        print("⚠ ONNX Runtime not installed, skipping quantization")
    except Exception as e:
        print(f"✗ Quantization failed: {e}")


if __name__ == "__main__":
    # Check if model exists
    model_path = InferenceConfig.model_path
    
    if not Path(model_path).exists():
        print(f"Error: Model not found at {model_path}")
        print("Run training first: python training/train.py")
        sys.exit(1)
    
    # Export to ONNX
    export_to_onnx(
        str(model_path),
        output_path="weights/model_best.onnx",
        input_size=1024,
    )
    
    # Optional: Quantize
    # quantize_onnx("weights/model_best.onnx", "weights/model_best_quantized.onnx")
    
    print("\n✓ Export complete!")
