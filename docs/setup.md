# Development setup

ShapeIC runs inside the [IIC-OSIC-TOOLS](https://github.com/iic-jku/IIC-OSIC-TOOLS)
container, which provides Magic, ngspice, KLayout and the PDKs. The container
has no internet access, so the Rust crates and Python wheels are fetched on the
host and placed in the shared `designs` directory.

## Layout

| Host                         | Container                     | Contents                                 |
| ---------------------------- | ----------------------------- | ---------------------------------------- |
| `~/eda/designs`              | `/foss/designs`               | bind mount                               |
| `~/eda/designs/shapeic`      | `/foss/designs/shapeic`       | this repository                          |
| `~/eda/designs/.rust`        | `/foss/designs/.rust`         | `RUSTUP_HOME`, `CARGO_HOME` (crate cache) |
| `~/eda/designs/.python-wheels` | `/foss/designs/.python-wheels` | offline Python wheelhouse                |

Open a shell as your own user so files stay owned by you:

```sh
docker start iic-osic-tools_shell_uid_1000
docker exec -it -u "$(id -u):$(id -g)" iic-osic-tools_shell_uid_1000 bash -l
```

Use a login shell (`bash -l`): the login profile sets `PDK`, `PDK_ROOT` and the
tool paths. It also exports a `PYTHONPATH` that points at the container's
global Python packages; see the Python section.

## Rust

The container image ships `rustup`; the toolchain and the crate cache live in
the bind mount:

```sh
source /foss/designs/.rust/env.sh
cd /foss/designs/shapeic
cargo test --offline --workspace
```

When `Cargo.lock` changes, fill the crate cache from the host, which has
network access:

```sh
cd ~/eda/designs/shapeic
RUSTUP_HOME=~/eda/designs/.rust/rustup CARGO_HOME=~/eda/designs/.rust/cargo cargo fetch
```

The closed-form transfer function (`mna_solve`) needs the optional `symbolic`
feature (Symbolica); the default build does not use it.

## Python layout environments

The layout generators run in one virtual environment per PDK, because the PDK
packages pin incompatible GDSFactory releases:

| Environment                                | PDK package                   | GDSFactory |
| ------------------------------------------ | ----------------------------- | ---------- |
| `shapeic-layout/lut_generation/.venv-ihp`    | `ihp-gdsfactory` 2.0.0 (fork) | 9.45.0     |
| `shapeic-layout/lut_generation/.venv-sky130` | `sky130` 1.0.0                | 9.40.1     |
| `shapeic-layout/lut_generation/.venv-gf180`  | `gf180mcu` 1.0.0              | 9.40.1     |

The exact versions are in `shapeic-layout/lut_generation/envs/*.lock`. The IHP
PDK package is built from the fork in `shapeic-cellkit/IHP`, not taken from
PyPI.

### 1. Fill the wheelhouse (host, needs network, `pip` and `uv`)

```sh
cd ~/eda/designs/shapeic
shapeic-layout/lut_generation/envs/download-wheels.sh ~/eda/designs/.python-wheels
```

The script downloads CPython 3.12 / manylinux x86_64 wheels for each lock file,
builds the few packages that only publish sdists, and builds the IHP fork from
its current checkout. It records the fork commit in
`.python-wheels/ihp/IHP-FORK-COMMIT`. Rerun it after a lock file changes or
the fork moves; already downloaded wheels are reused. Pass environment names
(`ihp`, `sky130`, `gf180`) to refresh only some of them.

### 2. Create the environments (container, offline)

```sh
cd /foss/designs/shapeic/shapeic-layout/lut_generation
envs/install-env.sh ihp
envs/install-env.sh sky130
envs/install-env.sh gf180
```

`pip check` reports two expected gaps: `sky130` declares `gdsfactoryplus` and
`pyspice`, which the ShapeIC PCells do not import, and `pip-system-certs` asks
for a newer pip than the one in the venv.

### 3. Run with the environment

Clear the container's `PYTHONPATH`, otherwise its global GDSFactory shadows the
pinned one:

```sh
cd /foss/designs/shapeic/shapeic-layout/lut_generation
export MPLCONFIGDIR=/tmp/mpl-$(id -u)
env -u PYTHONPATH .venv-ihp/bin/python -m unittest discover -s tests
env -u PYTHONPATH .venv-ihp/bin/python generate.py configs/ihp_sg13g2_ota_magic_smoke.toml --force
```

The backend tests are skipped unless the active environment matches their
pins, so run the suite once per environment.

Rust examples that call the layout generator (for example
`ota_4t_physical_verification`) use `.venv-ihp` by default and drop
`PYTHONPATH` for virtual-environment interpreters. Set `SHAPEIC_LAYOUT_PYTHON`
to use a different interpreter.

### Updating a lock file

Edit `envs/<env>.lock` (or regenerate it with `pip freeze` from a working
environment, dropping `pip`, `setuptools`, `wheel` and editable installs), then
rerun steps 1 and 2. For IHP, keep `ihp-gdsfactory==2.0.0` in the lock; the
wheel is the fork build.
