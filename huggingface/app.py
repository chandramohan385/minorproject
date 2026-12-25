"""
Hugging Face Spaces demo for Urban Change Detection.

Run locally from the project root:  python huggingface/app.py
Publish it:                         python huggingface/deploy.py
"""

import sys
from pathlib import Path

try:
    import spaces  # must be imported before torch on ZeroGPU
    gpu = spaces.GPU(duration=15)
except ImportError:  # running locally
    def gpu(fn):
        return fn

import gradio as gr
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
# On the Space everything sits in one folder; in the project the code is one level up.
ROOT = HERE if (HERE / "models").is_dir() else HERE.parent
sys.path.insert(0, str(ROOT))

import config
from models.change_detector import build_model
from utils.transforms import get_inference_transforms
from utils.visualization import create_change_map_overlay

WEIGHTS = ROOT / "checkpoints" / "model_weights.pth"
MAX_SIDE = 1024
STRIDE = 32  # the encoder halves the image five times

config.PRETRAINED = False  # the trained weights below replace the ImageNet ones
model = build_model(config)
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
model.to(config.DEVICE).eval()
transform = get_inference_transforms(config)


@gpu
def predict_probabilities(before, after):
    """Return the change probability of every pixel."""
    t = transform(image=before, image2=after)
    with torch.inference_mode():
        out = model(t["image"][None].to(config.DEVICE), t["image2"][None].to(config.DEVICE))
    return torch.sigmoid(out["main"])[0, 0].float().cpu().numpy()


def working_size(image):
    """Size the model sees: at most MAX_SIDE, with sides that are multiples of STRIDE."""
    scale = min(1.0, MAX_SIDE / max(image.size))
    return tuple(max(STRIDE, round(s * scale / STRIDE) * STRIDE) for s in image.size)


def analyse(before, after):
    if before is None or after is None:
        raise gr.Error("Add both a before image and an after image.")
    size = working_size(after)
    before, after = (np.array(i.convert("RGB").resize(size, Image.BILINEAR)) for i in (before, after))
    return predict_probabilities(before, after), after


def render(result, threshold):
    if result is None:
        return None, None, ""
    probabilities, after = result
    changed = probabilities > threshold
    overlay = create_change_map_overlay(after / 255.0, changed.astype(np.float32), alpha=0.6)
    return (
        (overlay * 255).astype(np.uint8),
        (changed * 255).astype(np.uint8),
        f"### {changed.mean():.1%} of the area changed",
    )


with gr.Blocks(title="Urban Change Detection", delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        "# Urban Change Detection\n"
        "Finds new buildings between two satellite images of the same place. "
        "Pick an example below, or upload two aligned images taken at different times."
    )
    result = gr.State()
    with gr.Row():
        before = gr.Image(type="pil", label="Before", height=340)
        after = gr.Image(type="pil", label="After", height=340)
    with gr.Row():
        threshold = gr.Slider(0.1, 0.9, value=config.THRESHOLD, step=0.05, label="Threshold",
                              info="Higher shows only the changes the model is most sure about")
        button = gr.Button("Find changes", variant="primary")
    summary = gr.Markdown()
    with gr.Row():
        overlay = gr.Image(label="Changes in red", height=340)
        change_map = gr.Image(label="Change map", height=340)
    examples = sorted((HERE / "examples").glob("*_before.jpg"))
    gr.Examples([[str(p), str(p).replace("_before", "_after")] for p in examples], [before, after])
    gr.Markdown(
        "Siamese ResNet-18 trained on LEVIR-CD+. On 348 unseen test pairs it scores **0.71 F1** and "
        "**0.55 IoU**, so expect some missed or extra buildings. It works best on images of about "
        "0.5 m per pixel, like the examples. "
        "[Code on GitHub](https://github.com/chandramohan385/minorproject)"
    )

    outputs = [overlay, change_map, summary]
    button.click(analyse, [before, after], result).success(render, [result, threshold], outputs)
    threshold.release(render, [result, threshold], outputs)

if __name__ == "__main__":
    demo.launch()
