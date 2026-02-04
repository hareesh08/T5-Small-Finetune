import kagglehub

# Download latest version
path = kagglehub.dataset_download("dariocioni/c4200m")

print("Path to dataset files:", path)

import shutil

target_path = "/root/p1/dataset"
shutil.copytree(path, target_path, dirs_exist_ok=True)

print("Dataset copied to:", target_path)
