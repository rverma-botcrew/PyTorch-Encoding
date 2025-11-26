#!/usr/bin/env python3
"""
Export a trained checkpoint to ONNX format.

Usage:
    python export_checkpoint_to_onnx.py \
        --checkpoint runs/pcontext/encnet/resnet50/default/model_best.pth.tar \
        --dataset pcontext \
        --model encnet \
        --backbone resnet50 \
        --aux --se-loss

    # With custom input size
    python export_checkpoint_to_onnx.py \
        --checkpoint runs/pcontext/encnet/resnet50/default/model_best.pth.tar \
        --dataset pcontext \
        --model encnet \
        --backbone resnet50 \
        --aux --se-loss \
        --input-size 640 640
"""

import argparse
import torch
import onnx
import os


def export_checkpoint_to_onnx(
    checkpoint_path,
    dataset,
    model_name,
    backbone='resnet50',
    aux=False,
    se_loss=False,
    input_size=(480, 480),
    output_path=None,
    base_size=520,
    crop_size=480
):
    """
    Export a trained checkpoint to ONNX format.
    
    Args:
        checkpoint_path: Path to the checkpoint file (.pth.tar)
        dataset: Dataset name (e.g., 'pcontext', 'ade20k')
        model_name: Model architecture (e.g., 'encnet')
        backbone: Backbone network (default: 'resnet50')
        aux: Whether model uses auxiliary loss
        se_loss: Whether model uses SE loss
        input_size: Tuple of (height, width) for input images
        output_path: Path to save ONNX file
        base_size: Base size used during training
        crop_size: Crop size used during training
    """
    from encoding.models import get_segmentation_model
    from encoding.nn import SyncBatchNorm
    
    print("=" * 80)
    print("Exporting Trained Checkpoint to ONNX")
    print("=" * 80)
    
    # Check checkpoint exists
    if not os.path.isfile(checkpoint_path):
        raise RuntimeError(f"Checkpoint not found at '{checkpoint_path}'")
    
    print(f"\n[1/4] Loading checkpoint...")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Dataset: {dataset}")
    print(f"  Model: {model_name}")
    print(f"  Backbone: {backbone}")
    print(f"  Aux loss: {aux}")
    print(f"  SE loss: {se_loss}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    print(f"✓ Checkpoint loaded (epoch {checkpoint.get('epoch', 'unknown')})")
    if 'best_pred' in checkpoint:
        print(f"  Best prediction score: {checkpoint['best_pred']:.4f}")
    
    # Create model with same architecture as training
    print(f"\n[2/4] Creating model architecture...")
    model = get_segmentation_model(
        model_name,
        dataset=dataset,
        backbone=backbone,
        aux=aux,
        se_loss=se_loss,
        norm_layer=SyncBatchNorm,
        base_size=base_size,
        crop_size=crop_size
    )
    
    # Load trained weights
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    print(f"✓ Model created and weights loaded")
    
    # Create dummy input
    height, width = input_size
    batch_size = 1
    dummy_input = torch.randn(batch_size, 3, height, width)
    
    print(f"\n[3/4] Testing model...")
    print(f"  Input shape: {dummy_input.shape}")
    
    # Test forward pass
    with torch.no_grad():
        outputs = model(dummy_input)
        # Model returns tuple: (pred, [se_pred], [aux])
        if isinstance(outputs, (list, tuple)):
            output = outputs[0]
            print(f"  Output shape: {output.shape}")
            if len(outputs) > 1:
                print(f"  Note: Model has {len(outputs)} outputs, exporting only main prediction")
        else:
            output = outputs
            print(f"  Output shape: {output.shape}")
    
    # Determine output path
    if output_path is None:
        checkpoint_dir = os.path.dirname(checkpoint_path)
        output_path = os.path.join(checkpoint_dir, f"{model_name}_{backbone}_{dataset}.onnx")
    
    print(f"\n[4/4] Exporting to ONNX...")
    print(f"  Output file: {output_path}")
    
    # Wrapper to return only main output
    class ExportWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        
        def forward(self, x):
            outputs = self.model(x)
            if isinstance(outputs, (list, tuple)):
                return outputs[0]  # Return only main prediction
            return outputs
    
    export_model = ExportWrapper(model)
    export_model.eval()
    
    try:
        torch.onnx.export(
            export_model,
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
            print(f"     Note: TensorRT may require plugins for custom ops")
        else:
            print(f"  ✓ All standard ONNX operators (TensorRT compatible)")
        print("=" * 80)
        
        print(f"\nNext steps:")
        print(f"  1. Test ONNX model: python -c \"import onnx; onnx.checker.check_model('{output_path}')\"")
        print(f"  2. Verify inference: python verify_onnx.py --onnx {output_path}")
        print(f"  3. Convert to TensorRT: trtexec --onnx={output_path} --saveEngine=model.trt --fp16")
        print()
        
        return output_path
        
    except Exception as e:
        print(f"\n✗ Export failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def main():
    parser = argparse.ArgumentParser(description='Export trained checkpoint to ONNX')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file (.pth.tar)')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name (e.g., pcontext, ade20k)')
    parser.add_argument('--model', type=str, required=True,
                        help='Model name (e.g., encnet)')
    parser.add_argument('--backbone', type=str, default='resnet50',
                        help='Backbone name (default: resnet50)')
    parser.add_argument('--aux', action='store_true', default=False,
                        help='Auxiliary loss (must match training)')
    parser.add_argument('--se-loss', action='store_true', default=False,
                        help='SE loss (must match training)')
    parser.add_argument('--base-size', type=int, default=520,
                        help='Base image size (must match training, default: 520)')
    parser.add_argument('--crop-size', type=int, default=480,
                        help='Crop image size (must match training, default: 480)')
    parser.add_argument('--input-size', type=int, nargs=2, default=[480, 480],
                        metavar=('HEIGHT', 'WIDTH'),
                        help='Input size for ONNX export (default: 480 480)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output ONNX file path (default: auto-generated)')
    
    args = parser.parse_args()
    
    try:
        export_checkpoint_to_onnx(
            checkpoint_path=args.checkpoint,
            dataset=args.dataset,
            model_name=args.model,
            backbone=args.backbone,
            aux=args.aux,
            se_loss=args.se_loss,
            input_size=tuple(args.input_size),
            output_path=args.output,
            base_size=args.base_size,
            crop_size=args.crop_size
        )
        return 0
    except Exception as e:
        print(f"\n✗ Export failed: {e}")
        return 1


if __name__ == '__main__':
    exit(main())

