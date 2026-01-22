"""
GPU環境診断スクリプト
"""

import torch
import sys

print("=" * 80)
print("GPU環境診断")
print("=" * 80)

# PyTorchのバージョン
print(f"\nPyTorchバージョン: {torch.__version__}")

# CUDA利用可否
print(f"CUDA利用可能: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA バージョン: {torch.version.cuda}")
    print(f"GPU数: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}:")
        print(f"  名前: {torch.cuda.get_device_name(i)}")
        print(f"  メモリ容量: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
        print(f"  計算能力: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
else:
    print("\n⚠️ CUDAが利用できません。")
    print("\n考えられる原因:")
    print("1. NVIDIA GPUが搭載されていない")
    print("2. NVIDIA GPUドライバがインストールされていない")
    print("3. CUDA Toolkitがインストールされていない")
    print("4. PyTorchがCPU版でインストールされている")
    
    print("\n解決方法:")
    print("PyTorchをGPU対応版に再インストールしてください:")
    print("\n  pip uninstall torch torchvision")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
    print("\n※ CUDA 12.1対応版の例です。お使いのCUDAバージョンに合わせてください。")

print("\n" + "=" * 80)
