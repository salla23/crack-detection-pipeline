from PIL import Image
import os

figs = [
    "figures/crack_pipeline_stages.png",
    "figures/crack_route_plan.png",
    "figures/crack_pipeline_result.png",
    "figures/crack_severity_grid.png",
]
for f in figs:
    if not os.path.exists(f):
        continue
    img = Image.open(f)
    w, h = img.size
    sz = os.path.getsize(f)
    scale = 1.0
    if sz > 500_000:
        scale = (500_000 / sz) ** 0.5 * 0.9
    img2 = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img2.save(f, optimize=True, compress_level=9)
    final = os.path.getsize(f)
    print(f"{f}: {sz//1024} KB -> {final//1024} KB  {img2.size}")
