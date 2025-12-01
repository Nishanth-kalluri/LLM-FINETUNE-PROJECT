"""Check GPU/CUDA availability"""
import torch

print("=" * 50)
print("GPU/CUDA Check")
print("=" * 50)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"cuDNN version: {torch.backends.cudnn.version() if torch.cuda.is_available() else 'N/A'}")
print(f"GPU count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"   Memory: {props.total_memory / 1e9:.1f} GB")
        print(f"   Compute capability: {props.major}.{props.minor}")
else:
    print("\n❌ CUDA is NOT available!")
    print("\nPossible reasons:")
    print("1. PyTorch was installed without CUDA support")
    print("2. NVIDIA drivers not installed or outdated")
    print("3. CUDA toolkit not installed")
    print("\nTo fix, reinstall PyTorch with CUDA:")
    print("   pip uninstall torch")
    print("   pip install torch --index-url https://download.pytorch.org/whl/cu121")
