# Scene

`Scene` is pure geometry: BS site layout and UE placement. It knows nothing
about channels, HARQ, or CSI.

```python
import aerial_sls as sls

scene = sls.Scene(num_tiers=1, num_ues_cell=10)
```

## Interface

`Scene` is the public configuration block. Its runtime output is geometry with
stable tensor contracts; channel and attachment code consume those tensors rather
than depending on how the layout was generated.

![Scene configuration produces sites, sectors, UE placement, and the geometry tensor contract.](../img/scene-geometry.svg)

| Output | Shape | Meaning |
|---|---|---|
| `bs_positions` | `(num_sites, 3)` | BS coordinates in meters |
| `ues.ue_position` | `(num_ues_cell, num_cells)` | Complex (x+jy) UE coordinates |
| `ues.dist_bs_ue` | `(num_sites, num_ues)` | Site-to-UE distances in meters |
| `ues.azimuth`, `ues.elevation` | `(num_cells, num_ues)` | Sector-relative azimuth and link elevation, in radians |

The number of sites and sectors is

\[
N_{\mathrm{sites}}=1+3T(T+1), \qquad
N_{\mathrm{cells}}=3N_{\mathrm{sites}},
\]

where \(T\) is `num_tiers`. A different scene generator only needs to provide
the same geometry contract.

## BS layout

The hex grid is generated from `num_tiers` and `isd` (inter-site distance),
which defaults to the nominal UMa value of 500 m. Site 0 is the center;
successive rings use the same counterclockwise order as GPU3GPP. The first
1 and 7 positions are therefore stable prefixes of the 7- and 19-site layouts.

| `num_tiers` | Sites | Cells |
|-------------|-------|-------|
| 0           | 1     | 3     |
| 1           | 7     | 21    |
| 2           | 19    | 57    |

```python
positions = scene.bs_positions
```

`positions` has shape `(num_sites, 3)` and stores `[x, y, z]` in meters.

### Wrap-around

A finite hex grid has an edge, and UEs near it see interference from one side
only — which flatters their SINR. `wrap_around=True` (the default) uses toroidal
link geometry: for each (site, UE) pair it takes the nearest of the hex copies of
the site, so every UE sees a full interference ring.

```python
sls.Scene(num_tiers=1, wrap_around=False)
```

## Antenna panels

Both panels are `(rows, cols)` pairs, and the BS panel additionally declares how
its elements are combined into TXRUs:

```python
sls.Scene(
    bs_ant=(12, 8),
    bs_subarray=(3, 1),
    ue_ant=(1, 2),
)
```

| Argument | Meaning |
|---|---|
| `bs_ant` | Physical BS panel rows and columns |
| `bs_subarray` | Elements combined into each BS TXRU |
| `ue_ant` | Physical UE panel rows and columns |

`bs_subarray` is the TR 36.897 sub-array partition. Each entry must divide the
matching `bs_ant` entry exactly, and the port count the receiver and scheduler
see is:

```text
num_tx = (bs_ant[0] // bs_subarray[0]) * (bs_ant[1] // bs_subarray[1]) * 2
```

At the defaults that is `(12 // 3) * (8 // 1) * 2 = 64` TXRU ports. `(1, 1)` means
no partitioning — every element is its own TXRU. Note the Type-I codebook is built
for the 64-port contract, so changing these trips a codebook-dimension check; see
[Channel](channel.md) for the full port-mapping table.

## UE placement

```python
sim = sls.Simulation(scene=scene)
scene.drop_ues(seed=42, runtime=sim.runtime)
```

This call is optional; `sim.run()` drops UEs when needed. The interface table
above lists the resulting tensor shapes and units.
Pass the simulation's runtime when pre-dropping: float32 and float64 generate
different placements for the same seed. Standalone placement defaults to CPU float32.

## Plots

```python
layout_ax = scene.plot_layout()
ues_ax = scene.plot_ues(orientations=True, legend=True)
```

`ues.azimuth[cell, ue]` is measured relative to that cell's sector boresight.
The plot adds the sector's 30°, 150°, or 270° boresight before drawing the arrow
in global coordinates. With wrap-around enabled, an edge UE can point toward
the nearest periodic BS copy. Both methods accept an optional `ax=` argument.
