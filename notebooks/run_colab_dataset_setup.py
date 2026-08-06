"""
NeuroPriority — Colab Data Setup & Verification Script (CPU Mode)
"""
import os
import glob
import torch
import kagglehub

def setup_colab_dataset():
    print("=" * 60)
    print("NeuroPriority: Downloading BraTS2024 via KaggleHub (CPU Mode)")
    print("=" * 60)
    
    # 1. Download Dataset
    path = kagglehub.dataset_download("nguyenthanhkhanh/brats2024-small-dataset")
    print(f"\n✅ Dataset successfully downloaded to: {path}")

    # 2. Inspect Patient Folders
    patient_dirs = [d for d in glob.glob(os.path.join(path, "*")) if os.path.isdir(d)]
    print(f"📁 Total patient directories: {len(patient_dirs)}")
    
    if patient_dirs:
        sample_patient = patient_dirs[0]
        print(f"\nSample Patient: {os.path.basename(sample_patient)}")
        for f in os.listdir(sample_patient):
            print(f"  └── {f}")

    # 3. CPU Device Confirmation
    device = torch.device("cpu")
    print(f"\n🖥️ Configured execution device: {device}")
    return path, patient_dirs

if __name__ == "__main__":
    setup_colab_dataset()
