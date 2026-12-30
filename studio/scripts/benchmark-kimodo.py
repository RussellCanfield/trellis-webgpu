"""Run from studio with models/kimodo-env/bin/python."""
import contextlib
import io
import json
import tempfile
from pathlib import Path
from kimodo import Pipeline, generate

prompts = [
    'Run', 'Backflip', 'dance with a spin',
    'A person raises a sword high with their right hand, then swings it down hard in a single powerful diagonal slash.',
    'A standing person waves hello with their left hand.',
]
pipe = Pipeline(models_dir=Path('models/kimodo').resolve(), text_encoder='qwen')
rows = []
with tempfile.TemporaryDirectory() as tmp:
    for prompt in prompts:
        for seed in (42, 43):
            row = dict(prompt=prompt, seed=seed)
            for mode in ('raw', 'loop'):
                try:
                    output = Path(tmp) / 'result.bvh'
                    with contextlib.redirect_stdout(io.StringIO()) as log:
                        generate(pipe, dict(prompt=prompt, seed=seed, loop=mode == 'loop'), output)
                    stats = json.loads(log.getvalue().splitlines()[-1])
                    frames = int(output.read_text().split('Frames:')[1].split()[0])
                    row[mode] = {k: stats[k] for k in ('total_s','peak_bytes','start_frame','end_frame','seam_angular_deg_s','seam_velocity_cm_s') if k in stats}
                    row[mode]['keys'] = frames
                except Exception as error:
                    row[mode] = dict(error=str(error))
            rows.append(row)
            print(row, flush=True)
Path('benchmarks/kimodo.json').write_text(json.dumps(rows, indent=2) + '\n')
