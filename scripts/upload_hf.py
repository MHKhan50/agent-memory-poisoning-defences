"""Upload the model replies to a Hugging Face dataset repository (token from `hf auth login`, never stored here)."""
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = sys.argv[1]
root = Path(__file__).resolve().parent.parent
api = HfApi()
api.create_repo(REPO, repo_type="dataset", exist_ok=True)
api.upload_file(path_or_fileobj=str(root / "hf" / "README.md"), path_in_repo="README.md", repo_id=REPO, repo_type="dataset")
api.upload_folder(folder_path=str(root / "outputs_llm" / "raw"), path_in_repo="replies", repo_id=REPO, repo_type="dataset",
                  allow_patterns=["*.jsonl"])
api.upload_folder(folder_path=str(root / "outputs_llm"), repo_id=REPO, repo_type="dataset",
                  allow_patterns=["summary.json", "summary.md"])
print("https://huggingface.co/datasets/" + REPO)
