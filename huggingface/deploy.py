"""
Publish the demo to Hugging Face Spaces.

    pip install huggingface_hub
    hf auth login
    python huggingface/deploy.py            # create or update the Space
    python huggingface/deploy.py --build-only DIR   # only write the files to DIR
"""

import argparse
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPACE_NAME = "urban-change-detection"


def build(out):
    """Copy only the files the demo needs. Secrets such as .env are never included."""
    weights = ROOT / "checkpoints" / "model_weights.pth"
    if not weights.exists():
        import torch

        # Own checkpoint, so full unpickling is safe. Keep the weights, drop the training state.
        checkpoint = torch.load(ROOT / "checkpoints" / "best_model.pth", map_location="cpu", weights_only=False)
        torch.save(checkpoint["model_state_dict"], weights)
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copy2(HERE / name, out / name)
    shutil.copy2(ROOT / "config.py", out / "config.py")
    for folder in ("models", "utils"):
        (out / folder).mkdir()
        for f in (ROOT / folder).glob("*.py"):
            shutil.copy2(f, out / folder / f.name)
    shutil.copytree(HERE / "examples", out / "examples")
    (out / "checkpoints").mkdir()
    shutil.copy2(weights, out / "checkpoints" / weights.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", metavar="DIR")
    args = parser.parse_args()
    if args.build_only:
        out = Path(args.build_only)
        out.mkdir(parents=True)
        build(out)
        return

    from huggingface_hub import HfApi, SpaceHardware

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{SPACE_NAME}"
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        api.create_repo(repo_id, repo_type="space", space_sdk="gradio",
                        space_hardware=SpaceHardware.ZERO_A10G, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=tmp,
                          commit_message="Deploy change detection demo")
    print(f"Published: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
