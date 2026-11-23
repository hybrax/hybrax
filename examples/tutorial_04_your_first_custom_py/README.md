# Tutorial 4: Custom models

`custom.py` replaces the two defaults that matter most: the reaction module
(an MLP over the modeled state) and scale estimation. Trains `demo_batch`
with unit scales and with estimated scales (same network, 10 seeds each),
and compares them by R² in physical space.

Narrated version: `docs/source/tutorials/04_your_first_custom_py.md`.

## Run

```bash
python run.py
```

Output lands in `run_unit_s<seed>/` and `run_scaled_s<seed>/` (each
self-contained: `cp -r` anywhere), plus `r2_seeds.png`.
