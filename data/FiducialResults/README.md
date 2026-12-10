# Fiducial results

## Observations entering the fiducial joint analysis

`NIRSPEC_strongest_ids_25.npz` and `MIRI_strongest_ids_25.npz` list, at each analyzed mass,
the observations entering the fiducial joint likelihood, ranked from strongest to weakest
expected sensitivity. The masses are a subset of those in the corresponding
`*_limits_25_spurious_signal.csv` tables in this folder.

Each file contains three arrays:

| Array    | Shape     | Contents |
|----------|-----------|----------|
| `mass`   | `(N,)`    | Axion mass in eV. |
| `obs_id` | `(N, 25)` | MAST observation IDs of the Stage 3 products, ranked by expected sensitivity. Entries beyond `n_obs` are empty strings. |
| `n_obs`  | `(N,)`    | Number of observations entering the joint analysis at each mass: 25, except at the highest NIRSpec masses, where fewer are available. |

The files contain only strings and numbers, so they load without pickle:

```python
import numpy as np

sel = np.load("NIRSPEC_strongest_ids_25.npz", allow_pickle=False)
mass, obs_id, n_obs = sel["mass"], sel["obs_id"], sel["n_obs"]
programs = {s[2:7] for s in obs_id[0, :n_obs[0]]}  # program IDs used at the first mass
```
