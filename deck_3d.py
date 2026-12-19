import sys
import numpy as np
from PIL import Image
import torch
from transformers import pipeline


def image_to_relief_obj(input_path: str, output_path: str, depth_scale: float = 40.0, max_size: int = 256):
    img = Image.open(input_path).convert("RGB")
    img.thumbnail((max_size, max_size))

    device = 0 if torch.cuda.is_available() else -1
    depth_estimator = pipeline("depth-estimation", model="Intel/dpt-hybrid-midas", device=device)
    depth_img = depth_estimator(img)["depth"].resize(img.size)

    rgb = np.asarray(img, dtype=np.float32) / 255.0
    depth = np.asarray(depth_img, dtype=np.float32)
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

    h, w = depth.shape
    vertices = []
    faces = []

    for y in range(h):
        for x in range(w):
            z = depth[y, x] * depth_scale
            r, g, b = rgb[y, x]
            vertices.append(f"v {x} {-y} {z:.4f} {r:.4f} {g:.4f} {b:.4f}")

    for y in range(h - 1):
        for x in range(w - 1):
            v1 = y * w + x + 1
            v2 = v1 + 1
            v3 = (y + 1) * w + x + 1
            v4 = v3 + 1
            faces.append(f"f {v1} {v3} {v2}")
            faces.append(f"f {v2} {v3} {v4}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(vertices + faces))


if __name__ == "__main__":
    image_to_relief_obj(sys.argv[1], sys.argv[2])
