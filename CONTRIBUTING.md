# Contributing

You need [uv](https://docs.astral.sh/uv/). Python 3.13 is used.

```sh
uv sync
uv run pyright
uv run pytest -m "not browser and not contract" --cov
uv run pytest -m contract

uv run playwright install chromium
uv run pytest -m browser

mkdir -p data/config data/models
LLLMM_CONFIG_DIR=data/config LLLMM_MODELS_DIR=data/models uv run lllmm
```

To build and test the image:

```sh
docker build -t lllmm:dev .
python3 tests/docker/smoke.py lllmm:dev
```
