"""CPU TripoSR worker. Inputs are RGBA PNGs prepared by Studio."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from PIL import Image
from skimage.measure import marching_cubes

base = Path(__file__).resolve().parents[1] / "models/tripo"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(base / "cpu"))
from tsr.system import TSR
from tsr.utils import resize_foreground


@torch.inference_mode()
def generate(source, output):
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    image = Image.open(source)
    if max(image.size) > 2048 or min(image.size) < 2:
        raise ValueError("Expected a resized image")
    image = image.convert("RGBA")
    if not image.getchannel("A").getbbox():
        raise ValueError("Empty foreground")
    image = resize_foreground(image, 0.85)
    canvas = Image.new("RGB", image.size, (128, 128, 128))
    canvas.paste(image, mask=image.getchannel("A"))
    cfg = OmegaConf.load(base / "config.yaml")
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    model.load_state_dict(torch.load(base / "model.ckpt", map_location="cpu", weights_only=True, mmap=True))
    model.eval()
    scene = model([canvas], "cpu")[0]
    # Evaluate short slabs to bound memory even when sampling the full field.
    n = 160
    radius = model.renderer.cfg.radius
    axis = torch.linspace(-radius, radius, n)

    def query(points, key):
        return model.renderer.query_triplane(model.decoder, points, scene)[key]

    field = np.empty((n, n, n), dtype=np.float32)
    for i in range(0, n, 2):
        grid = torch.stack(torch.meshgrid(axis[i:i+2], axis, axis, indexing="ij"), -1)
        field[i:i+2] = query(grid, "density_act").squeeze(-1).numpy()
    verts, faces, _, _ = marching_cubes(field, 25.0)
    xyz = torch.from_numpy(verts.copy()) * (2 * radius / (n - 1)) - radius
    rgb = torch.cat([query(chunk, "color") for chunk in xyz.split(65536)]).clamp(0, 1)
    # TripoSR uses +Z up, -X forward. glTF uses linear vertex colors.
    linear = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
    mesh = trimesh.Trimesh(xyz[:, [1, 2, 0]].numpy() * [-1, 1, -1], faces, vertex_colors=linear.numpy())
    mesh.fix_normals()
    mesh.export(output, file_type="glb")
    print(len(mesh.vertices), "vertices", len(mesh.faces), "triangles")


if __name__ == "__main__":
    generate(sys.argv[1], sys.argv[2])
