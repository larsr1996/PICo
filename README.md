# PICo

PICo is a small particle-in-cell (PIC) code in Python for teaching. It simulates laser wakefield
acceleration in two dimensions: a short, intense laser pulse travels through a plasma and drives a
plasma wave, which accelerates electrons to tens of MeV within a tenth of a millimetre.

![Laser pulse, plasma wave and accelerated electrons in a PICo simulation](docs/wakefield.png)

*The example input deck after 100 µm, here with a finer grid (24 x 16 instead of 20 x 5 cells per laser
wavelength): the laser pulse (red and blue) pushes the plasma electrons (grey) aside and leaves a bubble
behind it. Electrons trapped at the rear of the bubble are accelerated (coloured by energy).*

The code consists of about 600 lines of Python and is written to be read. It uses NumPy arrays; only
the two slowest loops over the particles are compiled with [Numba](https://numba.pydata.org). It is
**not** meant for research: it runs on one core and has no ionisation, collisions or higher-order
particle shapes.

## Getting started

PICo needs Python 3.11 or newer.

    pip install -r requirements.txt
    python tests/test_pico.py          # about 10 s, should print "ok" six times
    python run.py input_deck.toml

The example takes about 1 minute on a laptop with an Apple M1 Pro processor and can take a few minutes
on slower computers. It writes 74 MB to `results/example`. To plot the electron density at the end of
the run:

```python
import h5py
import matplotlib.pyplot as plt

with h5py.File("results/example/snapshot2d_0010.h5") as file:
    x, y = file["x"][:] * 1e6, file["y"][:] * 1e6     # in µm
    density = file["density"][:]                      # array [x, y] in 1/m^3

plt.pcolormesh(x, y, density.T, vmax=1e26)
plt.xlabel("x [µm]")
plt.ylabel("y [µm]")
plt.colorbar(label="electron density [m$^{-3}$]")
plt.show()
```

## How it works

Each time step has four parts, which you find in this order in the main loop in `run.py`:

1. Interpolate the fields from the grid to the particles.
2. Change the momentum of each particle with the Lorentz force (Boris method) and move it.
3. Add up the current density of all particles on the grid, so that charge is conserved
   (method of [Umeda et al. 2003](https://doi.org/10.1016/S0010-4655(03)00437-5)).
4. Advance the fields with Maxwell's equations on a Yee grid.

| File | Content |
|---|---|
| `run.py` | main loop; start reading here |
| `particles.py` | interpolation, equation of motion, current density |
| `fields.py` | Maxwell's equations, open edges, moving window |
| `initial.py` | laser pulse and plasma at the start |
| `config.py` | reads the input deck |
| `output.py` | writes the results |

The laser travels along x and is polarised along z, out of the simulation plane. It therefore has
only the components `Ez`, `Bx` and `By`, while the plasma wave has `Ex`, `Ey` and `Bz`.

## Input

A simulation is described by a TOML file with all values in SI units; `input_deck.toml` explains
each entry. PICo warns about a grid that is too coarse, a time step that is too large and a badly
placed pulse. The protons are a fixed background unless you add `mobile_protons = true` to `[plasma]`.

## Output

Each saved time has its own HDF5 file. Number `0000` is the initial state. The time in seconds is
stored as `file.attrs["time"]`. **Older results in the same directory are deleted at the start.**

| File | Content |
|---|---|
| `snapshot2d_0000.h5`, ... | `x`, `y` [m]; `Ex`, `Ey`, `Ez` [V/m]; `Bx`, `By`, `Bz` [T]; `density` [1/m³] |
| `particle_data_0000.h5`, ... | `x`, `y`, `z` [m]; `ux`, `uy`, `uz` (momentum divided by m c); `weight`; `species` (0 = electron, 1 = proton) |
| `input.toml` | copy of the input deck |

- One simulated particle stands for `weight` real particles per metre in z. Use it as the weight in
  histograms.
- The momenta are half a time step older than the positions.
- Some field components are shifted by half a cell against `x` and `y`, see the top of `fields.py`.

## Limits

- In two dimensions, charges are per metre in z, and the plasma wave differs from the one in a real,
  three-dimensional experiment.
- The number and the energy spectrum of the accelerated electrons depend on the resolution.
- With `moving_window = false`, the plasma ends at the edges of the grid, and the plasma wave close
  to them is not reliable.

In comparisons with the research code [WarpX](https://github.com/BLAST-WarpX/warpx) in 2D, the
field behind a weak pulse agreed within 1 %, and the largest electron energy in the example within 5 %.

## Authorship and license

PICo was written by Lars Reichwein using Claude Opus 5.6 (Anthropic). It is available under the
[MIT License](LICENSE).
