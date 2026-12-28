"""PICo: a small, educational 2D-particle-in-cell code for laser-driven wakefield acceleration

Usage:  python run.py input_deck.toml
"""

import sys
from time import perf_counter

from scipy.constants import c, e, m_e, m_p

from config import read_config
from fields import (damp_edges_y, damping_profile, empty_fields, shift_window,
                    update_B, update_E)
from initial import add_laser, create_plasma
from output import prepare_directory, write_particles, write_snapshot
from particles import current_density, fields_at_particles, join, move, push_momentum, remove_outside


def simulate(cfg):
    dt, dx, dy = cfg.dt, cfg.dx, cfg.dy
    shape = (cfg.nx, cfg.ny)

    # --- initial state ---
    f = empty_fields(cfg.nx, cfg.ny)
    add_laser(f, cfg)
    damping = damping_profile(cfg.ny)
    # The moving window needs no open edges in x: it is as fast as light, so nothing
    # reaches its front edge, and whatever happens at its rear edge is left behind.
    open_x = not cfg.moving_window

    # Protons at rest need no particles: the fields start from E = 0, which means
    # that the plasma is neutral, and only the motion of charges changes them.
    kinds = [(-e, m_e)]
    if cfg.mobile_protons:
        kinds.append((e, m_p))
    species = [create_plasma(cfg, q, m, 2, cfg.nx - 2) for q, m in kinds]

    # the initial state is output number 0
    prepare_directory(cfg)
    if cfg.snapshot_steps:
        write_snapshot(0, 0.0, 0.0, f, species[0], cfg)
    if cfg.particle_steps:
        write_particles(0, 0.0, species, cfg)

    shifts = 0  # number of cells by which the window has moved
    start = perf_counter()

    # --- main loop ---
    for step in range(1, cfg.steps + 1):
        x_min = shifts * dx

        # 1. particles: fields -> force -> motion -> current density
        #    Fields and positions belong to the full time steps, the momenta to the times
        #    halfway between them. The force then acts at the middle of the momentum step,
        #    and the velocity at the middle of the motion ("leapfrog").
        Jx = Jy = Jz = 0
        for p in species:
            push_momentum(p, *fields_at_particles(f, p, x_min, dx, dy), dt)
            x_old, y_old = move(p, dt)
            jx, jy, jz = current_density(p, x_old, y_old, x_min, dt, dx, dy, shape)
            Jx, Jy, Jz = Jx + jx, Jy + jy, Jz + jz

        # 2. fields: B by half a step, E by a full step, B by the other half.
        #    Each update then uses the other field at the middle of its own time step.
        update_B(f, dt / 2, dx, dy)
        update_E(f, Jx, Jy, Jz, dt, dx, dy, open_x)
        update_B(f, dt / 2, dx, dy)
        damp_edges_y(f, damping)

        # 3. the window follows the pulse with the speed of light
        time = step * dt
        if cfg.moving_window and c * time >= (shifts + 1) * dx:
            shift_window(f)
            shifts += 1
            x_min = shifts * dx
            column = shifts + cfg.nx - 3  # new plasma enters on the right
            for n, (q, m) in enumerate(kinds):
                species[n] = join(species[n], create_plasma(cfg, q, m, column, column + 1))
        species = [remove_outside(p, x_min, dx, dy, shape) for p in species]

        # 4. output
        if step in cfg.snapshot_steps:
            write_snapshot(cfg.snapshot_steps.index(step), time, x_min, f, species[0], cfg)
            elapsed = perf_counter() - start
            print(f"step {step}/{cfg.steps}  distance {c * time * 1e6:6.1f} um  "
                  f"electrons {species[0].x.size}  "
                  f"elapsed {elapsed:.0f} s")
        if step in cfg.particle_steps:
            write_particles(cfg.particle_steps.index(step), time, species, cfg)

    print(f"results saved in {cfg.directory}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    simulate(read_config(sys.argv[1]))
