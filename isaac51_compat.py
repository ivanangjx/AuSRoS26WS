#!/usr/bin/env python3

"""Small Isaac Sim 5.1 compatibility helpers for terminal demos."""

from __future__ import annotations

from typing import Any


def create_simulation_app(
    *,
    headless: bool = False,
    renderer: str = "RayTracedLighting",
    extra_config: dict[str, Any] | None = None,
):
    from isaacsim import SimulationApp

    config: dict[str, Any] = {
        "headless": headless,
        "renderer": renderer,
        "sync_loads": True,
        "fast_shutdown": True,
    }
    if extra_config:
        config.update(extra_config)
    return SimulationApp(config)


def advance_app(steps: int = 1) -> None:
    import omni.kit.app

    app = omni.kit.app.get_app()
    for _ in range(max(0, steps)):
        app.update()


def enable_extension(ext_name: str, steps: int = 5) -> None:
    import omni.kit.app

    app = omni.kit.app.get_app()
    ext_manager = app.get_extension_manager()

    if not ext_manager.is_extension_enabled(ext_name):
        ext_manager.set_extension_enabled_immediate(ext_name, True)

    for _ in range(max(0, steps)):
        app.update()
