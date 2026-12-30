"""Local Stable Audio 3 Small SFX, Moonbox 8-bit export."""
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parents[1] / "models/sfx/8bit"
source = (folder / "mlx_model.py").read_bytes()
if hashlib.sha256(source).hexdigest() != "839674ae00d1e6a28f742fd5bde2f345342c0636731141a96e4964f4d4d09bc2":
    raise ValueError("Unexpected Stable Audio MLX runtime")
sys.path.append(str(folder))
from mlx_model import Pipeline


def generate(job, output):
    pipe = Pipeline(folder)
    audio, stats = pipe.generate(job["prompt"], seconds=job["duration"], seed=job["seed"], clip=False)
    peak = float(np.abs(audio).max())
    if peak < 0.0001 or audio.shape != (2, job["duration"] * 44100):
        raise ValueError("Empty or incomplete effect")
    # Preserve stereo and headroom, including for transients above full scale.
    audio *= .94 / peak
    with wave.open(str(output), "wb") as out:
        out.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
        out.writeframes((audio.T * 32767).round().astype("<i2").tobytes())
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    generate(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
