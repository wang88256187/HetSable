"""Launcher: patch the jax.monitoring API expected by the installed orbax, then run
the requested Mava module. Usage: run_with_shim.py <module> [hydra args...]"""
import runpy
import sys

import jax.monitoring

if not hasattr(jax.monitoring, "record_scalar"):
    jax.monitoring.record_scalar = lambda *a, **k: None

module = sys.argv[1]
sys.argv = [module] + sys.argv[2:]
runpy.run_module(module, run_name="__main__")
