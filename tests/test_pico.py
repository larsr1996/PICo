"""Checks of the code against exact results. Run with:  python tests/test_pico.py"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from scipy.constants import c, e, epsilon_0, m_e

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import read_config
from fields import damp_edges_y, damping_profile, empty_fields, update_B, update_E
from initial import add_laser
from particles import (Particles, current_density, fields_at_particles, move, number_density,
                       push_momentum)
from run import simulate


def check_charge_conservation():
    """Moving particles must not violate Gauss's law: epsilon_0 div E = rho."""
    rng = np.random.default_rng(1)
    nx, ny, dx, dy = 40, 30, 1e-7, 2e-7
    dt = 0.9 / (c * np.sqrt(1 / dx**2 + 1 / dy**2))
    N = 5000
    p = Particles(-e, m_e, rng.uniform(10, nx - 10, N) * dx, rng.uniform(5, ny - 5, N) * dy,
                  np.zeros(N), *rng.normal(0, 2, (3, N)), rng.uniform(1e10, 2e10, N))
    f = empty_fields(nx, ny)
    before = -e * number_density(p, 0, dx, dy, (nx, ny))
    for _ in range(3):
        x_old, y_old = move(p, dt)
        J = current_density(p, x_old, y_old, 0, dt, dx, dy, (nx, ny))
        update_E(f, *J, dt, dx, dy)
        update_B(f, dt, dx, dy)
    change = -e * number_density(p, 0, dx, dy, (nx, ny)) - before
    div_E = np.zeros((nx, ny))
    div_E[1:, 1:] = ((f.Ex[1:, 1:] - f.Ex[:-1, 1:]) / dx + (f.Ey[1:, 1:] - f.Ey[1:, :-1]) / dy)
    error = np.abs(epsilon_0 * div_E - change)[1:, 1:].max() / np.abs(change).max()
    return error, 1e-10


def check_circular_motion():
    """An electron in a constant magnetic field along +z: known frequency and direction."""
    B, u = 100.0, 3.0
    g = np.sqrt(1 + u**2)
    period = 2 * np.pi * g * m_e / (e * B)
    steps = 200
    one, zero = np.ones(1), np.zeros(1)
    p = Particles(-e, m_e, zero, zero, zero, u * one, zero, zero, one)
    # after a quarter of a turn the electron moves along +y, after a full turn along +x again
    for _ in range(steps // 4):
        push_momentum(p, 0, 0, 0, 0, 0, B, period / steps)
    error = max(abs(p.ux[0] / u), abs(p.uy[0] / u - 1))
    for _ in range(steps - steps // 4):
        push_momentum(p, 0, 0, 0, 0, 0, B, period / steps)
    return max(error, abs(p.ux[0] / u - 1), abs(p.uy[0] / u)), 1e-3


def check_plasma_oscillation():
    """Displaced electrons oscillate with the plasma frequency."""
    n = 1.74e25
    omega_p = np.sqrt(n * e**2 / (epsilon_0 * m_e))
    wavelength_p = 2 * np.pi * c / omega_p
    nx, ny, dx, dy = 200, 12, wavelength_p / 100, wavelength_p / 100
    dt = 0.9 / (c * np.sqrt(1 / dx**2 + 1 / dy**2))
    X, Y = np.meshgrid(np.arange(2.25, nx - 2, 0.5), np.arange(0.25, ny - 1, 0.5), indexing="ij")
    x, y = X.ravel() * dx, Y.ravel() * dy
    zero = np.zeros(x.size)
    ux = 1e-3 * np.exp(-(((x - nx * dx / 2) / (0.3 * wavelength_p)) ** 2))
    p = Particles(-e, m_e, x, y, zero, ux, zero.copy(), zero.copy(),
                  np.full(x.size, n * dx * dy / 4))
    f = empty_fields(nx, ny)
    history = []
    steps = round(5 * 2 * np.pi / omega_p / dt)
    for _ in range(steps):
        # the motion is one-dimensional, so only Ex is needed
        push_momentum(p, *fields_at_particles(f, p, 0, dx, dy), dt)
        x_old, y_old = move(p, dt)
        Jx, _, _ = current_density(p, x_old, y_old, 0, dt, dx, dy, (nx, ny))
        Jx[:] = Jx[:, ny // 2][:, None]
        f.Ex -= dt * Jx / epsilon_0
        history.append(f.Ex[nx // 2, ny // 2])
    # frequency from the zero crossings, found by linear interpolation
    h = np.array(history)
    k = np.nonzero(h[:-1] * h[1:] < 0)[0]
    crossing = (k + h[k] / (h[k] - h[k + 1])) * dt
    omega = np.pi * (len(crossing) - 1) / (crossing[-1] - crossing[0])
    return abs(omega / omega_p - 1), 5e-3


def check_pulse_in_vacuum():
    """The pulse moves with the group velocity that the Yee grid predicts."""
    lam = 0.8e-6
    cfg = SimpleNamespace(nx=600, ny=400, dx=lam / 12, dy=lam / 4, wavelength=lam, a0=1.0,
                          duration=10e-15, waist=15e-6, laser_center=10e-6, focus=20e-6)
    dt = 0.9 / (c * np.sqrt(1 / cfg.dx**2 + 1 / cfg.dy**2))
    f = empty_fields(cfg.nx, cfg.ny)
    add_laser(f, cfg)
    x = np.arange(cfg.nx) * cfg.dx

    def center():
        energy = (f.Ez**2).sum(axis=1)
        return (x * energy).sum() / energy.sum()

    start, steps = center(), round(18e-6 / (c * dt))
    zero = np.zeros((cfg.nx, cfg.ny))
    for _ in range(steps):
        update_B(f, dt / 2, cfg.dx, cfg.dy)
        update_E(f, zero, zero, zero, dt, cfg.dx, cfg.dy)
        update_B(f, dt / 2, cfg.dx, cfg.dy)
    velocity = (center() - start) / (steps * dt) / c

    def omega(k):  # numerical dispersion relation of the Yee grid for waves along x
        return 2 / dt * np.arcsin(c * dt / cfg.dx * np.sin(k * cfg.dx / 2))

    k = 2 * np.pi / lam
    expected = (omega(1.001 * k) - omega(0.999 * k)) / (0.002 * k) / c
    print(f"    velocity / c: measured {velocity:.5f}, expected {expected:.5f}")
    return abs(velocity - expected), 1e-3


def check_open_edges():
    """With a fixed window the pulse must leave the grid and not come back."""
    lam = 0.8e-6
    cfg = SimpleNamespace(nx=300, ny=200, dx=lam / 20, dy=lam / 5, wavelength=lam, a0=1.0,
                          duration=10e-15, waist=6e-6, laser_center=6e-6, focus=6e-6)
    dt = 0.98 / (c * np.sqrt(1 / cfg.dx**2 + 1 / cfg.dy**2))
    f = empty_fields(cfg.nx, cfg.ny)
    add_laser(f, cfg)
    damping = damping_profile(cfg.ny)
    zero = np.zeros((cfg.nx, cfg.ny))
    before = np.abs(f.Ez).max()
    for _ in range(round(15e-6 / (c * dt))):
        update_B(f, dt / 2, cfg.dx, cfg.dy)
        update_E(f, zero, zero, zero, dt, cfg.dx, cfg.dy, open_x=True)
        update_B(f, dt / 2, cfg.dx, cfg.dy)
        damp_edges_y(f, damping)
    return np.abs(f.Ez).max() / before, 2e-2


def check_wake():
    """A complete simulation of a weak pulse: the wake must agree with linear theory."""
    cfg = read_config(Path(__file__).parent / "wake.toml")
    with tempfile.TemporaryDirectory() as directory:
        cfg.directory = directory
        simulate(cfg)
        with h5py.File(Path(directory) / "snapshot2d_0001.h5") as file:
            x = file["x"][:]
            Ex = file["Ex"][:, cfg.ny // 2]
            energy = (file["Ez"][:].astype(float) ** 2).sum(axis=1)
    center = (x * energy).sum() / energy.sum()

    kp = np.sqrt(cfg.density * e**2 / (epsilon_0 * m_e)) / c
    length = c * cfg.duration / np.sqrt(2 * np.log(2))
    amplitude = (m_e * c**2 / e * kp**2 * cfg.a0**2 / 4 * length * np.sqrt(np.pi / 2)
                 * np.exp(-((kp * length) ** 2) / 8))
    behind = (x > x[0] + 1e-6) & (x < center - 2 * length)
    theory = amplitude * np.cos(kp * (center - x[behind]))
    return np.abs(Ex[behind] - theory).max() / amplitude, 0.2


if __name__ == "__main__":
    failed = 0
    for check in [check_charge_conservation, check_circular_motion, check_plasma_oscillation,
                  check_pulse_in_vacuum, check_open_edges, check_wake]:
        error, limit = check()
        ok = error < limit
        failed += not ok
        print(f"{'ok    ' if ok else 'FAILED'} {check.__name__}: error {error:.1e} (limit {limit:.0e})")
    sys.exit(failed)
