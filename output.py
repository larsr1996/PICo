"""Write the results to the output directory, one HDF5 file per saved time.

snapshot2d_0000.h5, snapshot2d_0001.h5, ...        fields and electron density as arrays [x, y]
particle_data_0000.h5, particle_data_0001.h5, ...  one array per quantity, one entry per particle
input.toml                                         copy of the input file

Number 0000 is always the initial state.
"""

from pathlib import Path

import h5py
import numpy as np

from particles import number_density

FIELD_UNITS = {
    "Ex": "V/m", "Ey": "V/m", "Ez": "V/m",
    "Bx": "T", "By": "T", "Bz": "T",
}
PARTICLE_UNITS = {
    "x": "m", "y": "m", "z": "m",
    "ux": "m c", "uy": "m c", "uz": "m c",
    "weight": "1/m",
}


def prepare_directory(cfg):
    """Create the output directory, or remove the results of an earlier run from it."""
    directory = Path(cfg.directory)
    directory.mkdir(parents=True, exist_ok=True)
    old_files = [*directory.glob("snapshot2d_*.h5"), *directory.glob("particle_data_*.h5")]
    if old_files:
        print(f"WARNING: the old results in {directory} are replaced")
    for file in old_files:
        file.unlink()
    (directory / "input.toml").write_text(cfg.toml_text, encoding="utf-8")


def save_array(file, name, values, unit):
    """Store one array together with its unit."""
    file[name] = values
    file[name].attrs["unit"] = unit


def write_snapshot(index, time, x_min, f, electrons, cfg):
    """Save the fields and the electron density."""
    shape = (cfg.nx, cfg.ny)
    density = number_density(electrons, x_min, cfg.dx, cfg.dy, shape)
    with h5py.File(f"{cfg.directory}/snapshot2d_{index:04d}.h5", "w") as file:
        file.attrs["time"] = time  # in seconds
        save_array(file, "x", x_min + np.arange(cfg.nx) * cfg.dx, "m")
        save_array(file, "y", (np.arange(cfg.ny) - cfg.ny / 2) * cfg.dy, "m")  # y = 0: axis
        for name, unit in FIELD_UNITS.items():
            save_array(file, name, getattr(f, name).astype("float32"), unit)
        save_array(file, "density", density.astype("float32"), "1/m^3")


def write_particles(index, time, species, cfg):
    """Save all particles. `species` is the list [electrons] or [electrons, protons]."""
    with h5py.File(f"{cfg.directory}/particle_data_{index:04d}.h5", "w") as file:
        file.attrs["time"] = time  # in seconds
        for name, unit in PARTICLE_UNITS.items():
            values = np.concatenate([getattr(p, name) for p in species])
            if name == "y":
                values = values - cfg.ny / 2 * cfg.dy  # y = 0 on the axis
            save_array(file, name, values.astype("float32"), unit)
        numbers = [np.full(p.x.size, number) for number, p in enumerate(species)]
        save_array(file, "species", np.concatenate(numbers).astype("int8"),
                   "0 = electron, 1 = proton")
