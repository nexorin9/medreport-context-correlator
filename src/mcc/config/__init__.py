"""MedReport Context Correlator — configuration package.

Public surface
--------------

Model registry (T15 sibling):

* :class:`~mcc.config.model_registry.ModelRegistry`
* :class:`~mcc.config.model_registry.ModelSpec`
* :class:`~mcc.config.model_registry.RegistrySnapshot`
* :func:`~mcc.config.model_registry.get_registry`
* :func:`~mcc.config.model_registry.reset_registry_for_tests`

Application settings (T15):

* :class:`~mcc.config.settings.Settings`
* :func:`~mcc.config.settings.get_settings`
* :func:`~mcc.config.settings.reset_settings_for_tests`
"""

from __future__ import annotations

from mcc.config.model_registry import (
    ModelRegistry,
    ModelSpec,
    RegistrySnapshot,
    get_registry,
    reset_registry_for_tests,
)
from mcc.config.settings import (
    Settings,
    get_settings,
    is_sensitive_field,
    reset_settings_for_tests,
)

__all__ = [
    # model_registry
    "ModelRegistry",
    "ModelSpec",
    "RegistrySnapshot",
    "get_registry",
    "reset_registry_for_tests",
    # settings
    "Settings",
    "get_settings",
    "reset_settings_for_tests",
    "is_sensitive_field",
]
