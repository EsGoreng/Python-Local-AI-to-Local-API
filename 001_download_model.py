import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

# 1. Load variabel dari file .env
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    print("Error: HF_TOKEN tidak ditemukan di file .env!")
    exit()

# 2. Konfigurasi Model
repo_id = "TechxGenus/gemma-1.1-2b-it-GPTQ"
local_dir = "./gemma-model-local"

print(f"Mulai mendownload {repo_id}...")
print(f"Menggunakan Token: {hf_token[:5]}***{hf_token[-3:]}")

try:
    # 3. Proses Download
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        token=hf_token,                # Menggunakan token dari .env
        max_workers=8                  # Menggunakan multiple threads agar lebih cepat
    )
    print("\n" + "="*30)
    print(f"DOWNLOAD SELESAI!")
    print(f"Model tersimpan di: {path}")
    print("="*30)

except Exception as e:
    print(f"\nTerjadi kesalahan: {e}")
