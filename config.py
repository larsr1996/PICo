"""Reads the TOML input file"""

import tomllib
from types import SimpleNamespace

import numpy as np
from scipy.constants import c, e, epsilon_0, m_e


def read_config(filename):
    """Return an object that holds every parameter of the simulation (SI units) """
    with open(filename, "rb") as file:
        text = file.read().decode("utf-8")
    toml = tomllib.loads(text)
    grid, laser, plasma, output = toml["grid"], toml["laser"], toml["plasma"], toml["output"]

    cfg = SimpleNamespace()
    cfg.toml_text = text  # copied into the output directory

    # laser section
    cfg.a0 = laser["a0"]
    cfg.wavelength = laser["wavelength"]
    cfg.duration = laser["duration"]  # FWHM of the intensity
    cfg.waist = laser["waist"]  # 1/e^2 radius of the intensity
    cfg.laser_center = laser["center"]
    cfg.focus = laser["focus"]

    # grid section
    cfg.dx = cfg.wavelength / grid["cells_per_wavelength_x"]
    cfg.dy = cfg.wavelength / grid["cells_per_wavelength_y"]
    cfg.nx = round(grid["length_x"] / cfg.dx)
    cfg.ny = round(grid["length_y"] / cfg.dy)
    cfg.moving_window = grid["moving_window"]

    # time step
    cfg.cfl = grid["cfl"]
    dt_max = 1 / (c * np.sqrt(1 / cfg.dx**2 + 1 / cfg.dy**2))
    cfg.dt = cfg.cfl * dt_max
    cfg.steps = round(grid["distance"] / (c * cfg.dt))

    # plasma section
    cfg.density = plasma["density"]
    cfg.plasma_start = plasma["start"]
    cfg.ramp = plasma["ramp"]
    cfg.particles_x = plasma["particles_per_cell_x"]
    cfg.particles_y = plasma["particles_per_cell_y"]
    cfg.mobile_protons = plasma.get("mobile_protons", False) # optional, default to False for now

    # output section
    cfg.directory = output["directory"]
    cfg.snapshot_steps = output_steps(output["num_snapshots_2d"], cfg.steps)
    cfg.particle_steps = output_steps(output["num_particle_data"], cfg.steps)

    print_summary(cfg)
    return cfg


def output_steps(number, steps):
    """Time steps of the outputs """
    if number == 0:
        return []  # nothing is saved
    # a set removes duplicates, in case there are fewer time steps than outputs
    return sorted({round(i * steps / number) for i in range(number + 1)})


def print_summary(cfg):
    """Prints the derived quantities and warns for bad grid parameters """
    print(f"grid            {cfg.nx} x {cfg.ny} cells, {cfg.steps} time steps")
    print(f"cell size       dx = {cfg.dx * 1e6:.3f} um, dy = {cfg.dy * 1e6:.3f} um")
    print(f"time step       dt = {cfg.dt * 1e15:.4f} fs")

    if cfg.density > 0:
        omega_laser = 2 * np.pi * c / cfg.wavelength
        omega_p = np.sqrt(cfg.density * e**2 / (epsilon_0 * m_e))
        lambda_p = 2 * np.pi * c / omega_p
        print(f"density         n / n_critical = {(omega_p / omega_laser) ** 2:.4f}")
        print(f"plasma          wavelength (linear theory) = {lambda_p * 1e6:.2f} um")
        print(f"protons         {'simulated as particles' if cfg.mobile_protons else 'at rest'}")
        if omega_p > omega_laser:
            print("WARNING: the plasma is overdense, the laser cannot propagate in it")
        if lambda_p < 20 * max(cfg.dx, cfg.dy):
            print("WARNING: fewer than 20 cells per plasma wavelength")

    # the laser field has dropped to 2 % at a distance of `margin` from the pulse centre
    margin = 2 * c * cfg.duration / np.sqrt(2 * np.log(2))
    if cfg.laser_center < margin or cfg.laser_center > cfg.nx * cfg.dx - margin:
        print("WARNING: the pulse does not fit into the window at the start, check center")
    if cfg.density > 0 and cfg.plasma_start < cfg.laser_center + margin:
        print("WARNING: the pulse overlaps with the plasma at the start, check center and start")
    if cfg.ny * cfg.dy < 4 * cfg.waist:
        print("WARNING: the window is too narrow for the pulse, check length_y and waist")

    if cfg.cfl >= 1:
        print("WARNING: the CFL condition is violated, the fields will grow without limit")
    if cfg.wavelength < 10 * cfg.dx:
        print("WARNING: fewer than 10 cells per laser wavelength")
