"""Particles: interpolation of the fields, equation of motion, current density.

Each simulated particle ("macro-particle") stands for `weight` real particles
per metre in the z direction. Momenta are stored as u = p / (m c).

The fields do not depend on z. The coordinate z has no influence on the simulation,
it only records how far a particle has moved out of the (x, y) plane.

Inside the code y is measured from the edge of the grid. The output uses y = 0 on the axis.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c


@dataclass
class Particles:
    charge: float
    mass: float
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    uz: np.ndarray
    weight: np.ndarray


def gamma(ux, uy, uz):
    """Lorentz factor."""
    return np.sqrt(1 + ux**2 + uy**2 + uz**2)


def cell_and_fraction(position):
    """Split a position (in units of cells) into cell number and fraction 0...1."""
    cell = np.floor(position).astype(int)
    return cell, position - cell


def interpolate(field, X, Y):
    """Value of `field` at the positions (X, Y), given in units of cells.

    Each of the four surrounding grid points contributes with a weight that
    decreases linearly with its distance from the particle.
    """
    i, wx = cell_and_fraction(X)
    j, wy = cell_and_fraction(Y)
    return (
        field[i, j] * (1 - wx) * (1 - wy)
        + field[i + 1, j] * wx * (1 - wy)
        + field[i, j + 1] * (1 - wx) * wy
        + field[i + 1, j + 1] * wx * wy
    )


def fields_at_particles(f, p, x_min, dx, dy):
    """Interpolate all six components. The shifts by 1/2 follow from the Yee grid."""
    X = (p.x - x_min) / dx
    Y = p.y / dy
    Ex = interpolate(f.Ex, X - 0.5, Y)
    Ey = interpolate(f.Ey, X, Y - 0.5)
    Ez = interpolate(f.Ez, X, Y)
    Bx = interpolate(f.Bx, X, Y - 0.5)
    By = interpolate(f.By, X - 0.5, Y)
    Bz = interpolate(f.Bz, X - 0.5, Y - 0.5)
    return Ex, Ey, Ez, Bx, By, Bz


def push_momentum(p, Ex, Ey, Ez, Bx, By, Bz, dt):
    """Lorentz force dp/dt = q (E + v x B), solved with the Boris method.

    Half of the electric force, then a rotation around B, then the other half.
    """
    # first half of the electric force
    k = p.charge * dt / (2 * p.mass * c)
    ux = p.ux + k * Ex
    uy = p.uy + k * Ey
    uz = p.uz + k * Ez

    # rotation around the magnetic field; it does not change the energy
    k_B = p.charge * dt / (2 * p.mass * gamma(ux, uy, uz))
    tx, ty, tz = k_B * Bx, k_B * By, k_B * Bz
    s = 2 / (1 + tx**2 + ty**2 + tz**2)
    # u' = u + u x t
    ux1 = ux + uy * tz - uz * ty
    uy1 = uy + uz * tx - ux * tz
    uz1 = uz + ux * ty - uy * tx
    # u = u + s u' x t
    ux += s * (uy1 * tz - uz1 * ty)
    uy += s * (uz1 * tx - ux1 * tz)
    uz += s * (ux1 * ty - uy1 * tx)

    # second half of the electric force
    p.ux = ux + k * Ex
    p.uy = uy + k * Ey
    p.uz = uz + k * Ez


def move(p, dt):
    """Move the particles by v dt and return their old positions x and y."""
    x_old, y_old = p.x, p.y
    g = gamma(p.ux, p.uy, p.uz)
    p.x = x_old + c * p.ux / g * dt
    p.y = y_old + c * p.uy / g * dt
    p.z = p.z + c * p.uz / g * dt
    return x_old, y_old


def add_to_grid(shape, i, j, values):
    """Sum `values` of all particles into the grid points (i, j).

    Many particles can share a grid point. `grid[i, j] += values` would keep only
    one of them, np.bincount adds them all up.
    """
    nx, ny = shape
    return np.bincount(i * ny + j, values, minlength=nx * ny).reshape(nx, ny)


def current_density(p, x_old, y_old, x_min, dt, dx, dy, shape):
    """Current density J of particles that moved from (x_old, y_old) to (p.x, p.y).

    Method of Umeda et al., Comput. Phys. Commun. 156, 73 (2003): a path that
    crosses into another cell is split at the cell boundary, so that each of the
    two pieces lies in one cell. Charge is then conserved exactly, and Gauss's
    law stays fulfilled without ever being solved.
    """
    X1, X2 = (x_old - x_min) / dx, (p.x - x_min) / dx
    Y1, Y2 = y_old / dy, p.y / dy
    i1, i2 = np.floor(X1).astype(int), np.floor(X2).astype(int)
    j1, j2 = np.floor(Y1).astype(int), np.floor(Y2).astype(int)

    # point where the path is split: the cell boundary, or the middle of the path
    X_split = np.where(i1 == i2, (X1 + X2) / 2, np.maximum(i1, i2))
    Y_split = np.where(j1 == j2, (Y1 + Y2) / 2, np.maximum(j1, j2))

    charge_density = p.charge * p.weight / (dx * dy)
    vz = c * p.uz / gamma(p.ux, p.uy, p.uz)

    Jx, Jy, Jz = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    pieces = [(X1, Y1, X_split, Y_split, i1, j1), (X_split, Y_split, X2, Y2, i2, j2)]
    for Xa, Ya, Xb, Yb, i, j in pieces:
        jx = charge_density * (Xb - Xa) * dx / dt
        jy = charge_density * (Yb - Ya) * dy / dt
        jz = charge_density * vz / 2  # half of the time step for each piece
        wx = (Xa + Xb) / 2 - i
        wy = (Ya + Yb) / 2 - j

        Jx += add_to_grid(shape, i, j, jx * (1 - wy))
        Jx += add_to_grid(shape, i, j + 1, jx * wy)

        Jy += add_to_grid(shape, i, j, jy * (1 - wx))
        Jy += add_to_grid(shape, i + 1, j, jy * wx)

        Jz += add_to_grid(shape, i, j, jz * (1 - wx) * (1 - wy))
        Jz += add_to_grid(shape, i + 1, j, jz * wx * (1 - wy))
        Jz += add_to_grid(shape, i, j + 1, jz * (1 - wx) * wy)
        Jz += add_to_grid(shape, i + 1, j + 1, jz * wx * wy)
    return Jx, Jy, Jz


def number_density(p, x_min, dx, dy, shape):
    """Number of particles per m^3 on the grid points (only needed for the output)."""
    i, wx = cell_and_fraction((p.x - x_min) / dx)
    j, wy = cell_and_fraction(p.y / dy)
    n = p.weight / (dx * dy)
    return (
        add_to_grid(shape, i, j, n * (1 - wx) * (1 - wy))
        + add_to_grid(shape, i + 1, j, n * wx * (1 - wy))
        + add_to_grid(shape, i, j + 1, n * (1 - wx) * wy)
        + add_to_grid(shape, i + 1, j + 1, n * wx * wy)
    )


def select(p, mask):
    """Return the particles for which `mask` is True."""
    return Particles(
        p.charge, p.mass, p.x[mask], p.y[mask], p.z[mask],
        p.ux[mask], p.uy[mask], p.uz[mask], p.weight[mask],
    )


def remove_outside(p, x_min, dx, dy, shape):
    """Remove particles that are within one cell of the edge of the grid."""
    nx, ny = shape
    X, Y = (p.x - x_min) / dx, p.y / dy
    inside = (X > 1) & (X < nx - 2) & (Y > 1) & (Y < ny - 2)
    if inside.all():
        return p
    return select(p, inside)


def join(p, new):
    """Return one set of particles made of `p` and `new`."""
    names = ["x", "y", "z", "ux", "uy", "uz", "weight"]
    arrays = [np.concatenate([getattr(p, name), getattr(new, name)]) for name in names]
    return Particles(p.charge, p.mass, *arrays)
