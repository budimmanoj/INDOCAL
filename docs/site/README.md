# Project site

Static HTML, CSS and JavaScript. No build framework and no external requests.
Run every command from the repository root.

## Regenerate the data

```sh
cmake -S . -B build -G Ninja
python3 scripts/write_status.py build                      # data/status.json
cmake --build build --target export_histories
./build/export_histories docs/site/data/convergence.json   # data/convergence.json
python3 scripts/prepare_site.py                            # copies results/*.csv and *.png
```

`data/project.json` is maintained by hand. The other files in `data/` and
`img/` are generated and ignored by git; `.github/workflows/pages.yml`
recreates them before it publishes.

## Preview locally

`fetch()` does not work on `file://`, so serve the folder:

```sh
cd docs/site
python3 -m http.server 8000
```

On Windows (Command Prompt or PowerShell) use `python`, not `python3`:

```bat
cd docs\site
python -m http.server 8000
```

Then open <http://localhost:8000>. The API documentation link works only on the
published site, or after `doxygen Doxyfile && cp -r docs/html docs/site/api`.

## Publishing

In the GitHub repository set **Settings > Pages > Build and deployment >
Source** to **GitHub Actions**.
