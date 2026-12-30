"""Ming 3.0 dense speech worker. Only read the locally installed checkpoint."""
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model


def generate(job, output):
    model = load_model(str(Path(__file__).resolve().parents[1] / "models/ming"))
    options = (dict(instruct=job["style"], use_zero_spk_emb=True)
               if job["voice"] == "design" else dict(voice=job["voice"]))
    fragments = []
    for result in model.generate(text=job["prompt"].strip(), lang_code=job["language"], **options):
        fragments.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
    audio = np.concatenate(fragments)
    if not np.isfinite(audio).all() or not .1 < len(audio) / model.sample_rate < 90:
        raise ValueError("Invalid clip")
    peak = np.max(np.abs(audio))
    if peak < .001:
        raise ValueError("Silent clip")
    sf.write(output, audio * (.94 / peak), model.sample_rate, subtype="PCM_16")


if __name__ == "__main__":
    generate(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
