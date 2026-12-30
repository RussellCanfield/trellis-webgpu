"""Make a local CPU import tree without modifying the pinned upstream checkout."""
from pathlib import Path
import shutil

base = Path(__file__).resolve().parents[1] / "models/tripo"
dest = base / "cpu/tsr"
shutil.copytree(base / "TripoSR/tsr", dest, dirs_exist_ok=True)
for name, old, new in [
    ("utils.py", "import rembg\n", ""),
    ("utils.py", "        image = rembg.remove", "        import rembg\n        image = rembg.remove"),
    ("system.py", "from .models.isosurface import MarchingCubeHelper", ""),
    ("system.py", "        self.isosurface_helper = MarchingCubeHelper", "        from .models.isosurface import MarchingCubeHelper\n        self.isosurface_helper = MarchingCubeHelper"),
    ("models/tokenizers/image.py", "from huggingface_hub import hf_hub_download", """from pathlib import Path

def hf_hub_download(repo_id, filename):
    if (repo_id, filename) != ("facebook/dino-vitb16", "config.json"):
        raise ValueError("Unexpected tokenizer")
    return str(Path(__file__).resolve().parents[4] / "dino.json")"""),
]:
    file = dest / name
    text = file.read_text()
    if text.count(old) != 1:
        raise ValueError("Check TripoSR source revision")
    file.write_text(text.replace(old, new))
