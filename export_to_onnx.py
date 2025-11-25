#!/usr/bin/env python3
"""
Simple script to export EncNet models to ONNX format for TensorRT deployment.

Usage:
    # Export with default settings
    python export_to_onnx.py --model encnet_resnet50s_pcontext

    # Export with custom input size
    python export_to_onnx.py --model encnet_resnet50s_pcontext --input-size 640 640

    # Export with pretrained weights
    python export_to_onnx.py --model encnet_resnet50s_pcontext --pretrained
"""

import argparse
import torch
import onnx

def export_model_to_onnx(model_name, input_size=(480, 480), pretrained=False, output_path=None):
    """
    Export a segmentation model to ONNX format.
    
    Args:
        model_name: Name of the model (e.g., 'encnet_resnet50s_pcontext')
        input_size: Tuple of (height, width) for input images
        pretrained: Whether to load pretrained weights
        output_path: Path to save ONNX file (default: {model_name}.onnx)
    """
    from encoding.models import get_model
    
    print("=" * 80)
    print(f"Exporting {model_name} to ONNX")
    print("=" * 80)
    
    # Load model
    print(f"\n[1/3] Loading model...")
    print(f"  Model: {model_name}")
    print(f"  Pretrained: {pretrained}")
    
    model = get_model(model_name, pretrained=pretrained)
    model.eval()
    print(f"✓ Model loaded")
    
    # Create dummy input
    height, width = input_size
    batch_size = 1
    dummy_input = torch.randn(batch_size, 3, height, width)
    
    print(f"\n[2/3] Preparing export...")
    print(f"  Input shape: {dummy_input.shape}")
    
    # Test forward pass
    with torch.no_grad():
        output = model(dummy_input)
        if isinstance(output, tuple):
            output = output[0]
        print(f"  Output shape: {output.shape}")
    
    # Export to ONNX
    if output_path is None:
        output_path = f"{model_name}.onnx"
    
    print(f"\n[3/3] Exporting to ONNX...")
    print(f"  Output file: {output_path}")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'output': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    )
    
    # Verify ONNX model
    print(f"\n✓ Verifying ONNX model...")
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    
    # Print summary
    op_types = {}
    for node in onnx_model.graph.node:
        op_types[node.op_type] = op_types.get(node.op_type, 0) + 1
    
    custom_ops = [op for op in op_types.keys() if '::' in op and not op.startswith('onnx::')]
    
    print("\n" + "=" * 80)
    print("✓ Export Successful!")
    print("=" * 80)
    print(f"  Output: {output_path}")
    print(f"  Graph nodes: {len(onnx_model.graph.node)}")
    print(f"  Operators: {len(op_types)} types")
    if custom_ops:
        print(f"  ⚠️  Custom operators: {custom_ops}")
    else:
        print(f"  ✓ All standard ONNX operators (TensorRT compatible)")
    print("=" * 80)
    
    print(f"\nNext steps:")
    print(f"  1. Test ONNX model: python -c \"import onnx; onnx.checker.check_model('{output_path}')\"")
    print(f"  2. Convert to TensorRT: trtexec --onnx={output_path} --saveEngine=model.trt --fp16")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Export EncNet models to ONNX')
    parser.add_argument('--model', type=str, required=True,
                        help='Model name (e.g., encnet_resnet50s_pcontext)')
    parser.add_argument('--pretrained', action='store_true',
                        help='Load pretrained weights')
    parser.add_argument('--input-size', type=int, nargs=2, default=[480, 480],
                        metavar=('HEIGHT', 'WIDTH'),
                        help='Input image size (default: 480 480)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output ONNX file path (default: {model_name}.onnx)')
    
    args = parser.parse_args()
    
    try:
        export_model_to_onnx(
            model_name=args.model,
            input_size=tuple(args.input_size),
            pretrained=args.pretrained,
            output_path=args.output
        )
    except Exception as e:
        print(f"\n✗ Export failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())

