# Shapeic physical LUT generation

This directory generates the separate physical LUT consumed by the
`shapeic-layout` crate. Each primitive is sampled over `(L, Wf, nf)` and stores
a reduced port conductance matrix and capacitance matrix. Values in TOML are in
micrometers; the NPZ axes use meters, siemens, and farads.

The axes in `[sweep]` are defaults. A primitive can override any subset of
them through `[sweep.primitives.<lut-name>]`; omitted axes inherit the defaults.
Device-correction `nf` values can likewise be overridden in the existing
`[device_capacitance_correction.<lut-name>]` table. For example, the IHP
`simplediffpair` uses `nf = [4]`, while `currentmirror` retains the complete
global range.

The IHP reference configuration contains:

- `simplediffpair`: `DP, DN, GP, GN, S, B`
- `currentmirror`: `DOUT, DREF, S, B`
- symmetric adjacent devices with one edge dummy on each side
- integer query values for `nf`, with interpolation between sampled counts
- no extrapolation beyond the archive axes

Generate the deterministic smoke LUT without external EDA tools:

```sh
python3 generate.py configs/ihp_sg13g2_ota_smoke.toml --force
```

Real extraction runs in a per-PDK virtual environment (`.venv-ihp`,
`.venv-sky130`, `.venv-gf180`), because the PDK packages pin incompatible
GDSFactory releases. The environments are installed offline from the lock
files in `envs/`; see `docs/source/setup.md` at the repository root. Inside the
IIC-OSIC-TOOLS container, clear the login profile's `PYTHONPATH` so the
container's global GDSFactory does not shadow the pinned one:

```sh
envs/install-env.sh ihp
env -u PYTHONPATH .venv-ihp/bin/python -m unittest discover -s tests
```

`ihp-gdsfactory` 2.0.0 is built from the fork in `shapeic-cellkit/IHP`, not
taken from PyPI. For an online, unpinned install, use `requirements-ihp.txt`
and then `python3 -m pip install --no-deps ../../shapeic-cellkit/IHP`.

Magic, `PDK_ROOT` and `PDK=ihp-sg13g2` come from the container; use
`configs/ihp_sg13g2_ota.toml`. ShapeIC resolves the technology and its Magic
rcfile through `shapeic-cellkit`; `shapeic-layout` does not install the PDK or
contain an IHP PCell fallback.

The IHP CellKit provider validates `Wf` as the per-finger width, then passes
`width=Wf*nf` to the IHP MOS geometry core because its `width` argument is total
device width. It uses fixed minimum-size `0.78 um` substrate and well taps.
Every source/drain diffusion column and every gate finger is connected to an
explicit logical bus outside the device core. Their positions remain valid as
`Wf` and `nf` change. GatPoly-to-Metal1 contacts are drawn directly in the bus
PCell so Magic sees poly, contact, and Metal1 together while importing GDS.
Before writing each GDS, the
backend also verifies that every logical port touches exactly one distinct
Metal1 component; accidental shorts or unconnected labels stop generation
before Magic runs.
Magic extracts a full RC graph, which is Kron-reduced to the fixed primitive
ports while retaining the first-order coefficient around `s=0`.
The Magic script flattens the generated hierarchy while preserving only the
top-level logical port labels. Signed capacitance correction terms emitted by
Magic are combined before the reduced nodal matrix is validated.
Networks containing only capacitors are reduced directly in `C`; mixed RC
networks retain the first-order reduction around `s=0`.

Before the complete run, validate the real backend at `nf=4` for the IHP
differential pair and at `nf=2` and `nf=50` for the current mirror (CellKit
requires an even mirror `nf`):

```sh
env -u PYTHONPATH .venv-ihp/bin/python generate.py configs/ihp_sg13g2_ota_magic_smoke.toml --force
```

Then generate the complete archive:

```sh
env -u PYTHONPATH .venv-ihp/bin/python generate.py configs/ihp_sg13g2_ota.toml --force
```

The resulting matrices contain only local primitive interconnect parasitics.
Inter-primitive routing and signoff extraction are intentionally outside this
first layout-aware stage.

`generate_macro_pex.py` is the generic macro extraction path. It resolves the
macro topology, PCell, ports, bulk bindings and technology normalization from
CellKit, then preserves Magic's flattened transistor-level PEX.
`generate_ota_pex.py` is a compatibility wrapper for the `ota_4t` macro; the
Rust `ota_4t_physical_verification` example invokes it automatically.
The complete OTA lifts its two drain nets to Metal2 with direct Via1 geometry;
this keeps the inter-primitive routes from crossing the local Metal1 gate and
source buses.
The complete multifinger terminal buses are identified by layout policy
`symmetric-adjacent-with-edge-dummies-v3`; the OTA examples reject older
archives so that data generated from partially connected fingers cannot be
used silently.

Because this version has one reduced port per logical net, it captures coupling
capacitance but not metal series resistance within that net. See the crate
README for the required port expansion in a future resistive-aware schema.
