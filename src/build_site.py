"""Build the two web pages from src/web/template.html:
  app/static/index.html  -> served by FastAPI, calls /api/predict
  site/index.html        -> static site for GitHub Pages; runs the exported model in the browser

Optional environment variables:
  REPO_URL  e.g. https://github.com/<user>/fake-reviews-detection  (else inferred on github.io)
  API_URL   e.g. https://fake-reviews-detection.onrender.com  (live API used in the code example)
  SITE_URL  e.g. https://<user>.github.io/fake-reviews-detection/  (enables the link-preview image)
"""
import base64
import io
import json
import os
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SITE = ROOT / "site"


def img_uri(path: Path, width=900) -> str:
    im = Image.open(path).convert("RGB")
    im = im.resize((width, int(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=80)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    tpl = (ROOT / "src" / "web" / "template.html").read_text()
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    metrics.pop("browser_logreg", None)
    repo, site_url, api_url = os.getenv("REPO_URL", ""), os.getenv("SITE_URL", ""), os.getenv("API_URL", "")
    og = (f'<meta property="og:image" content="{site_url.rstrip("/")}/preview.png">\n'
          f'<meta name="twitter:card" content="summary_large_image">') if site_url else ""
    page = (tpl.replace("__METRICS__", json.dumps(metrics).replace("</", "<\\/"))
               .replace("__WC_FAKE__", img_uri(FIG / "wordcloud_fake.png"))
               .replace("__WC_REAL__", img_uri(FIG / "wordcloud_real.png"))
               .replace("__OG_IMAGE__", og)
               .replace("__API_URL__", api_url)
               .replace('href="__REPO__"', f'href="{repo or "__REPO__"}"'))
    (ROOT / "app" / "static").mkdir(parents=True, exist_ok=True)
    (ROOT / "app" / "static" / "index.html").write_text(page.replace("__MODEL_TAG__", ""))

    SITE.mkdir(exist_ok=True)
    model = (ROOT / "models" / "browser_model.json").read_text().replace("</", "<\\/")
    static = page.replace("__MODEL_TAG__", f'<script id="model-data" type="application/json">{model}</script>')
    (SITE / "index.html").write_text(static)
    (SITE / ".nojekyll").write_text("")
    shutil.copy(ROOT / "docs" / "preview.png", SITE / "preview.png")
    print("site/index.html", len(static) // 1024, "KB")


if __name__ == "__main__":
    main()
