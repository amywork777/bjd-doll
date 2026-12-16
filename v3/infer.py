"""Local TripoSG on Apple Metal with a cached, sparse SDF decoder."""

import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes
from transformers import BitImageProcessor, Dinov2Model

root = Path("scratch/sg")
sys.path.insert(0, str(root / "repo"))
from triposg.models.autoencoders import TripoSGVAEModel
from triposg.models.transformers import TripoSGDiTModel
from triposg.schedulers.scheduling_rectified_flow import RectifiedFlowScheduler

weights = root / "weights"
dtype = torch.float16
device = "mps"


def input_square(portrait=False):
    image = Image.open(root / "input.png").convert("RGBA")
    if portrait:
        image = image.crop((230, 72, 364, 220))
    roi = image.crop(image.getchannel("A").getbbox())
    size = int(max(roi.size) * 1.2)
    bg = Image.new("RGB", (size, size), "white")
    bg.paste(
        roi, ((size - roi.width) // 2, (size - roi.height) // 2), roi.getchannel("A")
    )
    return bg


def component(cls, name):
    return (
        cls.from_pretrained(weights / name, local_files_only=True, torch_dtype=dtype)
        .eval()
        .to(device, dtype)
    )


def condition(portrait=False):
    processor = BitImageProcessor.from_pretrained(weights / "feature_extractor_dinov2")
    pixels = processor(images=input_square(portrait), return_tensors="pt").pixel_values
    features = component(Dinov2Model, "image_encoder_dinov2")(
        pixels.to(device, dtype)
    ).last_hidden_state
    assert torch.isfinite(features).all()
    return torch.cat((torch.zeros_like(features), features))


def generate(dit, features, seed, steps=40):
    scheduler = RectifiedFlowScheduler.from_pretrained(weights / "scheduler")
    scheduler.set_timesteps(steps, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((1, 2048, 64), generator=gen, dtype=dtype).to(device)
    for i, t in enumerate(scheduler.timesteps):
        pred = dit(
            z.expand(2, -1, -1),
            t.expand(2),
            encoder_hidden_states=features,
            return_dict=False,
        )[0]
        uncond, cond = pred.chunk(2)
        z = scheduler.step(uncond + 7 * (cond - uncond), t, z).prev_sample.to(dtype)
        if (i + 1) % 5 == 0 or i == 0:
            assert torch.isfinite(z).all()
            print(seed, "flow", i + 1, steps, flush=True)
    return z


def decode(vae, latent, seed, maximum=512):
    code = vae.post_quant(latent)
    cache = None
    field = None
    for n in (64, 128, 256, 512):
        if n > maximum:
            break
        if field is None:
            field = np.zeros((n + 1,) * 3, "f")
            idx = np.argwhere(field == 0)
        else:
            sign = field > 0
            active = ndimage.maximum_filter(sign, 3) != ndimage.minimum_filter(sign, 3)

            def up(x):
                return x.repeat(2, 0).repeat(2, 1).repeat(2, 2)[:-1, :-1, :-1]

            idx = np.argwhere(up(active))
            field = up(field)
        print(seed, "resolution", n, "queries", len(idx), flush=True)
        for start in range(0, len(idx), 8192):
            ids = idx[start : start + 8192]
            q = torch.tensor(
                (ids * (2.01 / n) - 1.005).astype("f"), device=device, dtype=dtype
            )
            values, cache = vae.decoder(code, vae.embedder(q[None]), cache)
            field[tuple(ids.T)] = values.float().cpu().numpy().ravel()
        assert np.isfinite(field).all() and field.min() < 0 < field.max()
        if n >= 256:
            v, f, *_ = marching_cubes(field, 0, allow_degenerate=False)
            m = trimesh.Trimesh(v * (2.01 / n) - 1.005, f)
            if m.volume < 0:
                m.invert()
            print(seed, n, m.bounds, m.is_volume, m.body_count, flush=True)
            m.export(root / f"{seed}-{n}.ply")


@torch.inference_mode()
def main():
    assert torch.backends.mps.is_available()
    portrait = "--portrait" in sys.argv
    features = condition(portrait)
    print("image features", features.shape, flush=True)
    dit = component(TripoSGDiTModel, "transformer")
    vae = component(TripoSGVAEModel, "vae")
    maximum = 256 if portrait else 512
    for seed in [311] if portrait else [37, 83, 149]:
        if (root / f"{seed}-{maximum}.ply").exists():
            continue
        path = root / f"{seed}.pt"
        if not path.exists():
            z = generate(dit, features, seed, steps=32 if portrait else 40)
            torch.save(z.cpu(), path)
        decode(vae, torch.load(path, weights_only=True).to(device), seed, maximum)
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
