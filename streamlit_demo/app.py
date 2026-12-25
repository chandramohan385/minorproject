"""
Streamlit demo for Urban Change Detection.

Run locally from the project root:  streamlit run streamlit_demo/app.py
"""

import sys
import threading
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import config
from models.change_detector import build_model

EXAMPLES = ROOT / "huggingface" / "examples"
UPLOAD = "Upload my own"
MAX_SIDE = 1024
STRIDE = 32  # the encoder halves the image five times


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    """Load the model once and share it. The lock keeps memory use down to one prediction at a time."""
    torch.set_num_threads(2)
    config.PRETRAINED = False  # the trained weights below replace the ImageNet ones
    model = build_model(config)
    # Stored as 16-bit to keep the file small; copied into the 32-bit model here.
    model.load_state_dict(torch.load(HERE / "model_weights_fp16.pth", map_location="cpu", weights_only=True))
    return model.eval(), threading.Lock()


def prepare(before, after):
    """Give both images the same size: at most MAX_SIDE, with sides that are multiples of STRIDE."""
    scale = min(1.0, MAX_SIDE / max(after.size))
    size = tuple(max(STRIDE, round(s * scale / STRIDE) * STRIDE) for s in after.size)
    return tuple(np.array(i.convert("RGB").resize(size, Image.BILINEAR)) for i in (before, after))


def to_tensor(image):
    x = (image.astype(np.float32) / 255.0 - np.float32(config.MEAN)) / np.float32(config.STD)
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def predict(before, after):
    """
    Return the change probability of every pixel.

    Works through 256x256 tiles, the size the model was trained on, to keep memory use low.
    """
    model, lock = load_model()
    a, b = to_tensor(before), to_tensor(after)
    height, width = a.shape[2:]
    out = np.zeros((height, width), dtype=np.float32)
    with lock, torch.inference_mode():
        for y in range(0, height, config.IMG_SIZE):
            for x in range(0, width, config.IMG_SIZE):
                tile = (slice(y, y + config.IMG_SIZE), slice(x, x + config.IMG_SIZE))
                logits = model(a[(..., *tile)], b[(..., *tile)])["main"]
                out[tile] = torch.sigmoid(logits)[0, 0].numpy()
    return out


def draw_overlay(image, changed):
    """Tint the changed pixels red."""
    out = image.copy()
    out[changed] = (0.35 * image[changed] + 0.65 * np.array([255, 40, 40])).astype(np.uint8)
    return out


def main():
    st.set_page_config(page_title="Urban Change Detection", page_icon="🛰️", layout="wide")
    st.title("Urban Change Detection")
    st.write("Finds new buildings between two satellite images of the same place.")

    names = [f"Example {p.name.split('_')[0]}" for p in sorted(EXAMPLES.glob("*_before.jpg"))]
    choice = st.radio("Images", names + [UPLOAD], horizontal=True)

    if choice == UPLOAD:
        left, right = st.columns(2)
        types = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
        files = (left.file_uploader("Before", types), right.file_uploader("After", types))
        if not all(files):
            st.info("Add two aligned images of the same place, taken at different times.")
            return
        key = tuple(f.file_id for f in files)
    else:
        number = choice.split()[-1]
        files = key = (str(EXAMPLES / f"{number}_before.jpg"), str(EXAMPLES / f"{number}_after.jpg"))

    if st.session_state.get("key") != key:
        try:
            before, after = prepare(*(Image.open(f) for f in files))
        except (OSError, Image.DecompressionBombError):
            st.error("One of these files could not be read as an image. Try a PNG or JPG.")
            return
        with st.spinner("Looking for changes..."):
            st.session_state.result = before, after, predict(before, after)
        st.session_state.key = key
    before, after, probabilities = st.session_state.result

    threshold = st.slider("Threshold", 0.1, 0.9, config.THRESHOLD, 0.05,
                          help="Higher shows only the changes the model is most sure about.")
    changed = probabilities > threshold
    st.subheader(f"{changed.mean():.1%} of the area changed")

    columns = st.columns(3)
    columns[0].image(before, caption="Before", width="stretch")
    columns[1].image(after, caption="After", width="stretch")
    columns[2].image(draw_overlay(after, changed), caption="Changes in red", width="stretch")

    st.caption(
        "Siamese ResNet-18 trained on LEVIR-CD+. On 348 unseen test pairs it scores 0.71 F1 and 0.55 IoU, "
        "so expect some missed or extra buildings. It works best on images of about 0.5 m per pixel, "
        "like the examples. [Code on GitHub](https://github.com/chandramohan385/minorproject)"
    )


if __name__ == "__main__":
    main()
