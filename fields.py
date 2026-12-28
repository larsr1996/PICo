"""Electromagnetic fields on the grid: Maxwell's equations and the moving window.

The simulation plane is (x, y). Nothing depends on z, so all z-derivatives vanish.
The components are stored at different places of a cell (Yee grid):

    Ez              at (i,       j      )
    Ex, By          at (i + 1/2, j      )
    Ey, Bx          at (i,       j + 1/2)
    Bz              at (i + 1/2, j + 1/2)

Each difference below is therefore centred on the component that it updates.
The current density J is stored at the same places as E.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, epsilon_0


@dataclass
class Fields:
    Ex: np.ndarray
    Ey: np.ndarray
    Ez: np.ndarray
    Bx: np.ndarray
    By: np.ndarray
    Bz: np.ndarray


def empty_fields(nx, ny):
    return Fields(*[np.zeros((nx, ny)) for _ in range(6)])


def update_B(f, dt, dx, dy):
    """Faraday's law: dB/dt = - curl E."""
    f.Bx[:, :-1] -= dt * (f.Ez[:, 1:] - f.Ez[:, :-1]) / dy
    f.By[:-1, :] += dt * (f.Ez[1:, :] - f.Ez[:-1, :]) / dx
    f.Bz[:-1, :-1] -= dt * (
        (f.Ey[1:, :-1] - f.Ey[:-1, :-1]) / dx - (f.Ex[:-1, 1:] - f.Ex[:-1, :-1]) / dy
    )


def update_E(f, Jx, Jy, Jz, dt, dx, dy, open_x=False):
    """Ampere's law: dE/dt = c^2 curl B - J / epsilon_0.

    `open_x` lets the laser leave the grid at the edges in x.
    """
    Ez_old = f.Ez.copy()  # needed for the open edges
    f.Ex[:, 1:] += dt * (c**2 * (f.Bz[:, 1:] - f.Bz[:, :-1]) / dy - Jx[:, 1:] / epsilon_0)
    f.Ey[1:, :] += dt * (-(c**2) * (f.Bz[1:, :] - f.Bz[:-1, :]) / dx - Jy[1:, :] / epsilon_0)
    f.Ez[1:, 1:] += dt * (
        c**2 * (f.By[1:, 1:] - f.By[:-1, 1:]) / dx
        - c**2 * (f.Bx[1:, 1:] - f.Bx[1:, :-1]) / dy
        - Jz[1:, 1:] / epsilon_0
    )
    if open_x:
        open_edges_x(f.Ez, Ez_old, dt, dx)


def open_edges_x(Ez, Ez_old, dt, dx):
    """Let the laser leave the grid at the first and the last column in x.

    The curl of B cannot be computed there, because a neighbour is missing. Instead,
    the edge is updated as if the wave travelled outwards with the speed of light:
    dE/dt = c dE/dx on the left, dE/dt = - c dE/dx on the right, written with centred
    differences between the edge and its neighbour (G. Mur, 1981).

    Only Ez is treated in this way. Ey also contains the field of charges that rest
    near the edge. That field is not a wave and must not travel outwards.
    """
    k = (c * dt - dx) / (c * dt + dx)
    Ez[0, :] = Ez_old[1, :] + k * (Ez[1, :] - Ez_old[0, :])
    Ez[-1, :] = Ez_old[-2, :] + k * (Ez[-2, :] - Ez_old[-1, :])


def damping_profile(ny, cells=20, strength=0.15):
    """Factor for each row in y: 1 inside, slightly below 1 near the two edges.

    Multiplying the fields by it in every step absorbs waves before they are
    reflected at the edge. The method used in x would not work here: it needs waves
    that hit the edge head-on, but the laser travels almost parallel to these edges.
    """
    distance = np.minimum(np.arange(ny), np.arange(ny)[::-1])
    depth = np.clip(1 - distance / cells, 0, 1)
    return 1 - strength * depth**2


def damp_edges_y(f, profile):
    for component in vars(f).values():
        component *= profile


def shift_window(f):
    """Move the window by one cell in x: drop the first column, add an empty last one."""
    for component in vars(f).values():
        component[:-1, :] = component[1:, :]
        component[-1, :] = 0
