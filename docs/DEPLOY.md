# Publishing the website

## GitHub Pages (free, always on)

The website in `site/` is a single page that runs the model inside the visitor's browser. No server needed.

1. Create a **public** repository on GitHub named `fake-reviews-detection` (github.com → New repository). Don't add a README; this project has one.
2. Upload the project. Easiest without the command line: on the new repo page click **uploading an existing file** and drag in every file and folder from this project. Including the hidden `.github` folder matters (on macOS press Cmd+Shift+. in Finder to see it).
   With git instead:
   ```bash
   cd fake-reviews-detection
   git init -b main
   git add .
   git commit -m "Fake Reviews Detection: rebuilt project, API and website"
   git remote add origin https://github.com/<your-username>/fake-reviews-detection.git
   git push -u origin main
   ```
3. In the repo go to **Settings → Pages**, and under *Build and deployment → Source* pick **GitHub Actions**.
4. Open the **Actions** tab. The "Deploy website to GitHub Pages" run takes about a minute. If it ran before step 3, click it and press **Re-run all jobs**.
5. Your site is live at `https://<your-username>.github.io/fake-reviews-detection/`. Put that link in your portfolio, and replace `YOUR-USERNAME` on line 3 of `README.md` (you can edit it right on GitHub with the pencil icon).

The page adds a "Code on GitHub" link by itself when it runs on github.io.

**Optional, for a nice link preview image:** rebuild with your URL and push again:
```bash
cd src
SITE_URL=https://<your-username>.github.io/fake-reviews-detection/ python build_site.py
```

## Running the API

The API is not hosted online. To use it, run it on your own computer:

```bash
pip install -r requirements.txt
uvicorn app.main:app
```

Then open http://127.0.0.1:8000 (web demo with every model choice) or http://127.0.0.1:8000/docs (interactive API docs).
