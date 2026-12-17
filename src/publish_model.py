"""Upload the saved fine-tuned DistilBERT model folder to Hugging Face Hub for cloud deployment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def publish_model_to_hub(
    repo_id: str,
    model_dir: Path,
    private: bool = False,
    token: str | None = None,
) -> str:
    """Create (if needed) and upload `models/distilbert_sentiment` to Hugging Face Hub."""
    if not model_dir.is_dir() or not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Saved model not found at '{model_dir}'. Run training first (`python -m src.train`)."
        )

    from huggingface_hub import HfApi

    resolved_token = (token or os.getenv("HF_TOKEN", "")).strip() or None
    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload fine-tuned DistilBERT 3-class livestream sentiment model",
    )
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Upload fine-tuned DistilBERT model to Hugging Face Hub.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face model repo, e.g. 'your-username/distilbert-livestream-sentiment'.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=project_root / "models" / "distilbert_sentiment",
        help="Local saved model directory.",
    )
    parser.add_argument("--private", action="store_true", help="Create a private model repository.")
    args = parser.parse_args()

    url = publish_model_to_hub(repo_id=args.repo_id, model_dir=args.model_dir, private=args.private)
    print(f"Model uploaded successfully: {url}")
    print(f"Set SENTIMENT_MODEL_SOURCE={args.repo_id} in your deployment environment variables/secrets.")


if __name__ == "__main__":
    main()
