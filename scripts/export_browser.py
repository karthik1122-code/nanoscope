"""Copy the trained feature data next to the browser page."""
import shutil, sys, json
from pathlib import Path
run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/medium")
dest = Path(__file__).resolve().parents[1] / "browser" / "features.json"
src = run / "features.json"
if not src.exists():
    raise SystemExit(f"{src} not found; run scripts/sae.py first")
shutil.copyfile(src, dest)
data = json.loads(dest.read_text())
print(f"{dest} written: {data['stats']['shown']} features, {dest.stat().st_size/1e6:.2f} MB")
