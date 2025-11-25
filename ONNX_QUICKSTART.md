# ONNX Export - Quick Reference

## Export Your Model

```bash
# Export trained model
python export_to_onnx.py --model encnet_resnet50s_pcontext

# Export with pretrained weights  
python export_to_onnx.py --model encnet_resnet50s_pcontext --pretrained

# Custom input size
python export_to_onnx.py --model encnet_resnet50s_pcontext --input-size 640 640
```

## Convert to TensorRT

```bash
trtexec --onnx=encnet_resnet50s_pcontext.onnx \
        --saveEngine=encnet_resnet50s_pcontext.trt \
        --fp16 \
        --workspace=4096
```

## Key Features

✅ No custom TensorRT plugins required  
✅ All standard ONNX operators  
✅ GPU training still uses fast CUDA kernels  
✅ Dynamic batch size and image dimensions  

## Available Models

- `encnet_resnet50s_pcontext` - ResNet50 on Pascal Context
- `encnet_resnet101s_pcontext` - ResNet101 on Pascal Context  
- `encnet_resnet50s_ade` - ResNet50 on ADE20K
- `encnet_resnet101s_ade` - ResNet101 on ADE20K

See `ONNX_EXPORT_GUIDE.md` for detailed documentation.

