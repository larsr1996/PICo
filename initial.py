"""Initial state: the laser pulse and the plasma."""

import numpy as np
from scipy.constants import c, e, m_e

from particles import Particles


def add_laser(f, cfg):
    """Add a focused Gaussian laser pulse that travels in the +x direction.
    The pulse is defined by its vector potential A = (0, 0, Az).
    """

    def vector_potential(x, y):
        k = 2 * np.pi / cfg.wavelength
        x_from_focus = x - cfg.focus
        x_rayleigh = np.pi * cfg.waist**2 / cfg.wavelength
        width = cfg.waist * np.sqrt(1 + (x_from_focus / x_rayleigh) ** 2)
        curvature = x_from_focus / (x_from_focus**2 + x_rayleigh**2)  # 1 / radius
        phase = (
            k * (x - cfg.laser_center)
            + k * y**2 * curvature / 2
            - np.arctan(x_from_focus / x_rayleigh) / 2
        )
        length = c * cfg.duration / np.sqrt(2 * np.log(2))
        envelope = (
            np.sqrt(cfg.waist / width)
            * np.exp(-((y / width) ** 2))
            * np.exp(-(((x - cfg.laser_center) / length) ** 2))
        )
        return cfg.a0 * m_e * c / e * envelope * np.cos(phase)

    x = np.arange(cfg.nx)[:, None] * cfg.dx
    y = (np.arange(cfg.ny)[None, :] - cfg.ny / 2) * cfg.dy  # y = 0 on the axis

    # B = curl A, with the differences of the Yee grid, so that div B = 0 exactly
    A = vector_potential(x, y)
    f.Bx[:, :-1] += (A[:, 1:] - A[:, :-1]) / cfg.dy
    f.By[:-1, :] -= (A[1:, :] - A[:-1, :]) / cfg.dx
    # E = - dA/dt = c dA/dx for a pulse that moves with c in the +x direction
    half = cfg.dx / 2
    f.Ez += c * (vector_potential(x + half, y) - vector_potential(x - half, y)) / cfg.dx


def density_profile(x, cfg):
    """Zero up to `plasma_start`, linear rise over the length `ramp`, then constant."""
    return cfg.density * np.interp(x, [cfg.plasma_start, cfg.plasma_start + cfg.ramp], [0, 1])


def create_plasma(cfg, charge, mass, first_column, last_column):
    """Particles at rest, evenly spaced in the grid columns first_column ... last_column - 1."""
    per_cell = cfg.particles_x * cfg.particles_y
    X = np.arange(first_column, last_column, 1 / cfg.particles_x) + 0.5 / cfg.particles_x
    Y = np.arange(2, cfg.ny - 2, 1 / cfg.particles_y) + 0.5 / cfg.particles_y
    x, y = np.meshgrid(X * cfg.dx, Y * cfg.dy, indexing="ij")
    x, y = x.ravel(), y.ravel()

    weight = density_profile(x, cfg) * cfg.dx * cfg.dy / per_cell
    filled = weight > 0
    x, y, weight = x[filled], y[filled], weight[filled]
    zero = np.zeros(x.size)
    return Particles(
        charge, mass, x, y, zero, zero.copy(), zero.copy(), zero.copy(), weight
    )
