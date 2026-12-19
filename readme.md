# Synthetic Data Generation with pyAgrum

A research toolkit for generating paired complete and incomplete synthetic datasets from Bayesian networks. Missingness indicators model which values are masked, supporting experiments under MCAR, MAR, and MNAR assumptions.

## Workflow

1. Select a missingness graph and simulation size in [the main script](main.py).
2. Sample observations from the Bayesian network, then apply its missingness indicators. See [the generator](src/data_generation.py).
3. Compare the simulated distributions with the available [evaluation routines](src/data_evaluation.py). The project also explores constructing block-independent probabilistic data from incomplete observations.

## Run and inspect

Install the packages listed in [requirements.txt](requirements.txt) in a Python 3.11 environment. On Linux, install Graphviz, a C compiler, `pkg-config`, the headers for your Python interpreter, and the Cairo and PostgreSQL development libraries (for Debian/Ubuntu: `libcairo2-dev` and `libpq-dev`) before installing the Python requirements. Start with the [MAR generation notebook](notebooks/mar_datasets_generation.ipynb) or inspect the configuration in `main.py` before running it. The default (`storing_option = 0`) saves CSV files without reading database credentials. For PostgreSQL only (`1`) or CSV and PostgreSQL (`2`), set `PGUSER` and `PGPASSWORD` in the process environment before running the script or notebook. `PGHOST` defaults to `localhost` and `PGPORT` to `5432`. Use a dedicated local research role that can connect to the `postgres` maintenance database and create experiment databases. Supply its password privately, for example through a secret manager; do not put it in source, notebooks, or shell history.

The sample outputs under [data/raw](data/raw/) are synthetic. Treat their missingness patterns as modeled assumptions.
