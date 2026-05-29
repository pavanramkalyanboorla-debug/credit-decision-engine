# deploy.py
from huggingface_hub import HfApi

api = HfApi()
repo = "PavanBoorla/credit-decision-engine"

# Upload folders (preserving structure)
api.upload_folder(folder_path="src", path_in_repo="src", repo_id=repo, repo_type="space")
api.upload_folder(folder_path="artifacts", path_in_repo="artifacts", repo_id=repo, repo_type="space")

# Upload root files (Dockerfile, dependencies, README)
for file_name in ["pyproject.toml", "uv.lock", "Dockerfile", "README.md"]:
    api.upload_file(path_or_fileobj=file_name, path_in_repo=file_name, repo_id=repo, repo_type="space")

print("All files uploaded. Space will rebuild automatically.")