"""Navier-Stokes solvers (Stokes here; steady / unsteady NS added by other tasks)."""

from ufe.ns.stokes import StokesSolution, solve_stokes

__all__ = ["StokesSolution", "solve_stokes"]
