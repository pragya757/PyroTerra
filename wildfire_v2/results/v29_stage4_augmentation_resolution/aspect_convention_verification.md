# Aspect Convention & D4 Vector Transformation Verification (PyroTerra V2.9 Stage 4)

## 1. Exact Source-Code Convention (`v23_terrain_pipeline.py` lines 284–296)

`cabuar_pipeline.py` calls `_compute_local_terrain_bands` from `v23_terrain_pipeline.py` verbatim:

```python
dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * res_m)  # + eastward
dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * res_m)  # + southward
aspect_rad = np.arctan2(-dz_dx, dz_dy)  # downslope clockwise from North=0 deg
a_sin = np.where(flat, 0.0, np.sin(aspect_rad))  # East component (s)
a_cos = np.where(flat, 1.0, np.cos(aspect_rad))  # North component (c)
```

| Downslope Compass Direction | Azimuth $\theta$ (CW from North) | `aspect_sin` ($s$, East) | `aspect_cos` ($c$, North) |
|---|---:|---:|---:|
| **North (N)** | `0°` | `0.0` | `+1.0` |
| **East (E)** | `90°` | `+1.0` | `0.0` |
| **South (S)** | `180°` | `0.0` | `-1.0` |
| **West (W)** | `270°` | `-1.0` | `0.0` |

## 2. Exact Vector Transformations for All 8 Dihedral D4 Group Elements

Convention: apply optional horizontal flip (`flip_h`, `dim=-1`) **first**, then `k_ccw` counter-clockwise `90°` rotations (`torch.rot90(..., k=k_ccw, dims=(-2,-1))`).

| Op Name | `flip_h` | `k_ccw` | Spatial Meaning | Vector Transform $(s', c')$ | Inverse |
|---|:---:|---:|---|---|---|
| `I` | `False` | `0` | Identity | $(+s, +c)$ | `I` |
| `R90` | `False` | `1` | `90°` CCW | $(-c, +s)$ | `R270` |
| `R180` | `False` | `2` | `180°` | $(-s, -c)$ | `R180` |
| `R270` | `False` | `3` | `270°` CCW (`90°` CW) | $(+c, -s)$ | `R90` |
| `FH` | `True` | `0` | Horizontal flip (E↔W) | $(-s, +c)$ | `FH` |
| `FH_R90` | `True` | `1` | Anti-diagonal reflection | $(-c, -s)$ | `FH_R90` |
| `FV` | `True` | `2` | Vertical flip (N↔S) | $(+s, -c)$ | `FV` |
| `FH_R270` | `True` | `3` | Main-diagonal transpose | $(+c, +s)$ | `FH_R270` |

## 3. Numerical Proof Summary

Every one of the **`64` combinations** (`8` compass tilted planes × `8` D4 ops) passed `Horn(D4(DEM)) == D4_vec(Horn(DEM))` with `max_err_sin < 1e-5`, `max_err_cos < 1e-5`, and `max_mag_err < 1e-5` (see `d4_transformation_test_results.csv`).
