"""User-level model plugins: a model's ``ngen-plugin.json``, installed per user.

See ``ngen-model-plugins-design.md`` for the design. A plugin file describes a
BMI model (library, build, prepare command, parameter catalog, Python wrapper);
:func:`install` builds it and registers it under :func:`plugins_dir`,
:func:`prepare` makes a run folder with it, :func:`check` finds problems
before ngen is started. :func:`chain_run` puts the model of any working run,
from a plugin or not, into a base realization.
"""

from .chain import ChainResult
from .checks import check
from .registry import (Plugin, chain_run, get, install, installed, plugins_dir, prepare, remove,
                       schema)
from .runspec import RunSpec
from .schema import (PLUGIN_FILE, RUN_FILE, PluginError, PluginFile, PluginWarning, RunFile,
                     json_schema, load_plugin_file, load_run_file)

__all__ = ["PLUGIN_FILE", "RUN_FILE", "ChainResult", "Plugin", "PluginError", "PluginFile",
           "PluginWarning", "RunFile", "RunSpec", "chain_run", "check", "get", "install",
           "installed", "json_schema", "load_plugin_file", "load_run_file", "plugins_dir",
           "prepare", "remove", "schema"]
