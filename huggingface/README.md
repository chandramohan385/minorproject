---
title: Urban Change Detection
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
pinned: false
short_description: Finds new buildings between two satellite images
---

# Urban Change Detection

Finds new buildings between two satellite images of the same place, using a Siamese ResNet-18 with attention and multiscale fusion.

On the 348 LEVIR-CD+ test pairs it scores 0.709 F1 and 0.550 IoU.

Code, training and evaluation: https://github.com/chandramohan385/minorproject

The example images come from the [LEVIR-CD+](https://github.com/S2Looking/Dataset) test set.
