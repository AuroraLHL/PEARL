import os
from huggingface_hub import snapshot_download

model_name = ""
local_dir = ""

mirror_url = "https://hf-mirror.com"

os.environ["HF_ENDPOINT"] = mirror_url

print(f"Starting to download model {model_name} from {mirror_url} ...")
try:
    snapshot_download(
        repo_id=model_name,
        local_dir=local_dir,
        local_dir_use_symlinks=False,  # Copy files directly without using symbolic links
        resume_download=True,  # Support resume download
    )
    print(f"Model successfully downloaded to: {local_dir}")
except Exception as e:
    print(f"Download failed: {e}")
