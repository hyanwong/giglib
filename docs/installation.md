---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.12
    jupytext_version: 1.9.1
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(sec_installation)=

# Installation

Python 3.12 or greater is required. As the current Genetic Inheritance Graph Library
API is not stable, you are currently encouraged to install the latest version from
[Github](https://github.com/hyanwong/giglib), as follows


```bash
python -m pip install git+https://github.com/hyanwong/giglib
```

To save GIGs to files, and load them (see {ref}`sec_usage_saving`), also install the optional
[zarr](https://zarr.dev) package, e.g. with
`python -m pip install "giglib[zarr] @ git+https://github.com/hyanwong/giglib"`.

After this, you should be able to test it in a Python session using something like the following
(assuming you have also installed [msprime](https://tskit.dev/software/msprime.html))

```{code-cell}
import msprime
import giglib as gigl  # 😁

ts = msprime.sim_ancestry(
    4, sequence_length=100, recombination_rate=0.01, random_seed=1
)
gig = gigl.Graph.from_tree_sequence(ts)
print(len(gig.nodes), "nodes in this GIG")
```

As this GIG was created from a standard
[tree sequence](https://tskit.dev/tutorials/what_is.html),
it will not contain any structural variation.

(sec_installation_development)=

## Development

To work on _giglib_ itself, clone the repository and install it in editable mode, with the
requirements for the tests and the docs:

```bash
git clone https://github.com/hyanwong/giglib
cd giglib
python -m pip install -e .
python -m pip install -r requirements.txt -r docs/requirements.txt
```

Commits are checked with [pre-commit](https://pre-commit.com) (e.g. by
[ruff](https://docs.astral.sh/ruff/)), which `requirements.txt` installs. Set it up to run on
each commit with

```bash
pre-commit install
```

The git hook that this installs remembers the Python that was used to install it. If that
Python is later removed or upgraded (e.g. in a conda environment), or a git client that doesn't
activate your environment (e.g. GitHub Desktop) reports that "`pre-commit` not found", run
`pre-commit install` again, in an environment that has pre-commit (if the old one has gone,
activate another and install the requirements in it first). To check all the files at once, run `pre-commit run --all-files`.

The tests are run with

```bash
python -m pytest
```

and the docs, whose code cells are run as they are built (and any warnings treated as
errors), with

```bash
cd docs
./build.sh
```

See [`AGENTS.md`](https://github.com/hyanwong/giglib/blob/main/AGENTS.md) for the priorities,
conventions and working practices of the project.
