# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors

"""IO utilities for configuration management."""

from neofoam.io.base import BaseConfig
from neofoam.io.decorator import (
    JSON,
    OF,
    YAML,
    IOStrategy,
)
from neofoam.io.dictfile import DictFile
from neofoam.io.dictionary import Dictionary
from neofoam.io.dictread import (
    Unreadable,
    Value,
    foam_case,
    mentions,
    read_entry,
    read_keys,
    read_section,
    read_toplevel,
    section_keys,
    set_foam_case,
)
from neofoam.io.foam_dict import to_foam
from neofoam.io.input_validation import validate_models
from neofoam.io.label import Label
from neofoam.io.mesh_region import mesh_region_kwargs, region_file, region_path
from neofoam.io.neon_dict import to_neon
from neofoam.io.pydantic_schema import default_values, rjsf_uischema, slice_schema
from neofoam.io.scaffold import collect_config_classes, save_configs
from neofoam.io.schema import (
    ConfigInfo,
    ConfigSchema,
    ModelSummary,
    ToolInfo,
    config_schema,
    list_configs,
    model_catalog,
    tool_catalog,
)
from neofoam.io.strategies import (
    JSONStrategy,
    OpenFOAMStrategy,
    YAMLStrategy,
)
from neofoam.io.switch import Switch
from neofoam.io.validation_types import (
    IOMetadata,
    ValidationErrors,
)
from neofoam.io.write_configs import write_configs

__all__ = [
    # IO metadata
    "IOMetadata",
    # Format-marker strategies (dispatch is by file suffix in DictFile)
    "YAMLStrategy",
    "JSONStrategy",
    "OpenFOAMStrategy",
    # Helper functions
    "YAML",
    "JSON",
    "OF",
    # Decorator
    "IOStrategy",
    # Base class
    "BaseConfig",
    # Validation
    "ValidationErrors",
    "validate_models",
    # Mesh-region file layout
    "mesh_region_kwargs",
    "region_file",
    "region_path",
    # Scaffolding
    "save_configs",
    "collect_config_classes",
    # Batch config write
    "write_configs",
    # Format-agnostic dictionary-file handle (OpenFOAM-style interface)
    "DictFile",
    # Read-only view over pybFoam / NeoN / plain dictionaries
    "Dictionary",
    # Build in-memory pybFoam / NeoN dictionaries from plain values
    "to_foam",
    "to_neon",
    # Config field type for Foam::Switch words
    "Label",
    "Switch",
    # JSON-schema form helpers
    "default_values",
    "rjsf_uischema",
    "slice_schema",
    # Config-introspection surface
    "ConfigInfo",
    "ConfigSchema",
    "ModelSummary",
    "ToolInfo",
    "config_schema",
    "list_configs",
    "model_catalog",
    "tool_catalog",
    # Typed OpenFOAM-dict leaf reader
    "Value",
    "Unreadable",
    "read_section",
    "read_entry",
    "read_keys",
    "read_toplevel",
    "mentions",
    "section_keys",
    "foam_case",
    "set_foam_case",
]
