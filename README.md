# Gömböc
The [popularized gömböc](https://gomboc-shop.com/) is *not actually a mono-monostatic body*, but such objects do exist. I want to find one and 3d-print it. [docs/overview.md](docs/overview.md) has more details.

## Directory structure
- `docs/`: contains markdown files with overall goals, definitions, proofs, and excerpts from the literature
- `eval/`: contains scripts that evaluate whether a given stl file is a gomboc, and a score function that measures how close a given stl file is to a gomboc.
- `gomboc_stl/`: output folder where valid gomboc stl files are saved.
- `old_experiments/`: contains old experiments that are no longer used.
- `references/`: contains pdf files of key papers

## Validator

From the repo root, using the project venv:

`..\gomboc_venv\Scripts\python.exe -m eval.validator eval\stl\Cube.stl`

Full evaluation:

`..\gomboc_venv\Scripts\python.exe -m eval.run_eval`
