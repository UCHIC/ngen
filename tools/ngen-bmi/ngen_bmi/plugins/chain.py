"""Chaining a plugin into a base realization (``ngen-bmi plugin prepare ... --base R --feed M``).

The plugin's prepare command writes a run folder for the plugin alone. :func:`chain`
then puts the plugin's module into the base realization's global ``bmi_multi``,
just before the ``feed`` module, and maps each input the plugin's
``chain.provides`` names (a standard name, as in ``variables_names_map``) to the
plugin's output. Nothing here knows a particular plugin: the plugin file says
what its outputs can feed; SLOTH, which is part of ngen, is the only model this
module knows by name (it supplies the constant-0 inputs of ``--fill-zero``).

What it does not do: per-catchment realizations, feeding several modules, more
than one plugin, or anything beyond renaming inputs (time steps, unit claims and
the physical fit of an output to an input are the plugin author's).
"""

from __future__ import annotations

import copy
import json
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import (Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple,
                    Union)

from .. import registry as builtin_registry
from ..realization import NOT_A_PATH, absolutize, get_at, iter_modules, resolve_id
from .runspec import RunSpec
from .schema import RUN_FILE, PluginError, PluginWarning

__all__ = ["REPORT_FILE", "Fill", "ChainResult", "parse_fill", "chain"]

PathLike = Union[str, Path]
REPORT_FILE = "chain-report.txt"
_SLOTH = "sloth"
_SLOTH_VAR = re.compile(r"^\s*([^()\s]+)\s*\(")   # "name(1,double,m,node)" -> name


@dataclass(frozen=True)
class Fill:
    """``--fill-zero INPUT[=VARIABLE]:UNITS``: give ``INPUT`` a constant 0 from SLOTH."""

    input: str
    variable: str
    units: str

    def sloth_key(self) -> str:
        return f"{self.variable}(1,double,{self.units},node)"


def parse_fill(spec: str) -> Fill:
    """``INPUT:UNITS`` or ``INPUT=VARIABLE:UNITS``; the variable defaults to ``sloth_<INPUT>``.

    ``INPUT`` is the standard name a module maps (a ``variables_names_map`` key),
    as the unsatisfied-input error lists it. ``UNITS`` are UDUNITS units of the
    input (ngen converts between the variable's units and the model's).
    """
    head, sep, units = spec.rpartition(":")
    units = units.strip()
    if not sep or not head.strip() or not units:
        raise ValueError(f"--fill-zero {spec!r}: expected INPUT:UNITS or INPUT=VARIABLE:UNITS")
    name, eq, variable = head.partition("=")
    name, variable = name.strip(), variable.strip()
    if not name or (eq and not variable):
        raise ValueError(f"--fill-zero {spec!r}: expected INPUT:UNITS or INPUT=VARIABLE:UNITS")
    variable = variable or f"sloth_{name}"
    if not re.match(r"^[A-Za-z_][\w~.-]*$", variable):
        raise ValueError(f"--fill-zero {spec!r}: {variable!r} is not usable as a SLOTH "
                         "variable name")
    if any(c in units for c in "(),"):
        raise ValueError(f"--fill-zero {spec!r}: units may not contain '(', ')' or ','")
    return Fill(name, variable, units)


@dataclass
class ChainResult:
    """The chained run: its run file, the realization written, and what was changed."""

    run: RunSpec
    realization: Path
    report: List[str] = field(default_factory=list)
    routing: Optional[Path] = None


# ------------------------------------------------------------------ helpers
def _read_json(path: Path, what: str) -> Dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PluginError(f"{what} not found: {path}") from None
    except (OSError, ValueError) as e:
        raise PluginError(f"{path}: not a readable JSON {what}: {e}") from None
    if not isinstance(data, dict):
        raise PluginError(f"{path}: {what} is not a JSON object")
    return data


def _refuse_catchments(realization: Dict, path: Path, what: str) -> None:
    if realization.get("catchments"):
        raise PluginError(f"{what} {path} has a 'catchments' block; chaining needs one global "
                          "bmi_multi (per-catchment realizations are not supported)")


def _global_multi(realization: Dict, path: Path) -> Dict:
    """The base's global ``bmi_multi`` formulation (the only formulation it may have)."""
    _refuse_catchments(realization, path, "base realization")
    forms = realization.get("global", {}).get("formulations", [])
    if len(forms) != 1 or forms[0].get("name") != "bmi_multi":
        names = [f.get("name") for f in forms]
        raise PluginError(f"base realization {path}: chaining needs exactly one global "
                          f"formulation, a bmi_multi; found {names or 'none'}")
    return forms[0]


def _mtype(module: Dict) -> str:
    return str(module.get("params", {}).get("model_type_name", ""))


def _is_sloth(module: Dict) -> bool:
    return _mtype(module).lower() == _SLOTH


def _sloth_var(key: Any) -> Optional[str]:
    m = _SLOTH_VAR.match(str(key))
    return m.group(1) if m else None


def _declared_outputs(module: Dict) -> Set[str]:
    """Outputs the realization itself names for a module (a model may have more)."""
    params = module.get("params", {})
    out = set()
    if isinstance(params.get("main_output_variable"), str):
        out.add(params["main_output_variable"])
    out.update(v for v in params.get("output_variables", []) or [] if isinstance(v, str))
    if _is_sloth(module):
        out.update(v for v in map(_sloth_var, params.get("model_params", {}) or {}) if v)
    return out


def _matches(selector: str, module: Dict, registry: Dict[str, Dict]) -> bool:
    """``selector`` (a model_type_name, or a built-in key such as ``noah``) names ``module``."""
    mtype = _mtype(module)
    if mtype.lower() == selector.lower():
        return True
    entry = registry.get(selector.lower())
    return isinstance(entry, dict) and builtin_registry.matches_model_type(mtype, entry)


def _find(selector: str, modules: Sequence[Dict], registry: Dict[str, Dict], flag: str) -> int:
    found = [i for i, m in enumerate(modules) if _matches(selector, m, registry)]
    if len(found) != 1:
        have = ", ".join(_mtype(m) for m in modules) or "none"
        what = "no module" if not found else f"{len(found)} modules"
        raise PluginError(f"{flag} {selector}: {what} of the base's bmi_multi match it "
                          f"(its modules: {have})")
    return found[0]


def _plugin_module(realization: Dict, path: Path, names: Set[str], plugin_name: str) -> Dict:
    """The plugin's module from the realization its prepare command wrote, as a bmi_multi module."""
    _refuse_catchments(realization, path, f"{plugin_name}'s realization")
    block = realization.get("global", {})
    refs = [r for r in iter_modules(block) if str(r.model_type_name).lower() in names]
    if len(refs) != 1:
        raise PluginError(f"{plugin_name}'s realization {path}: expected one global module for "
                          f"the plugin, found {len(refs)}")
    ref = refs[0]
    params = copy.deepcopy(get_at(block, ref.location))
    return {"name": ref.name, "params": params}


def _run_catchments(run: RunSpec) -> List[str]:
    if run.catchments:
        return list(run.catchments)
    from ..hydrofabric import Hydrofabric
    ids = Hydrofabric(run.catchment_data, run.nexus_data).catchment_ids()
    if not ids:
        raise PluginError(f"no catchments in {run.catchment_data}")
    return list(ids)


def _config_paths(modules: Iterable[Dict]) -> List[str]:
    paths = (m.get("params", {}).get("init_config") for m in modules)
    return [p for p in paths if isinstance(p, str) and p not in NOT_A_PATH]


def _missing(paths: Sequence[str], root: Path, catchments: Sequence[str]) -> List[str]:
    """The init_config files of ``paths`` missing under ``root`` for any of ``catchments``."""
    out: List[str] = []
    for p in paths:
        for cat in catchments if "{{id}}" in p else catchments[:1]:
            path = Path(resolve_id(p, cat)).expanduser()
            path = path if path.is_absolute() else root / path
            if not path.is_file():
                out.append(str(path))
    return out


def _base_root(base_path: Path, modules: Sequence[Dict], catchments: Sequence[str],
               explicit: Optional[PathLike]) -> Path:
    """Where the base's relative paths start: ``explicit``, else the base's folder or its parent."""
    paths = _config_paths(modules)
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
        missing = _missing(paths, root, catchments)
        if missing:
            raise PluginError(f"--base-root {root}: {len(missing)} of the base's init_config "
                              f"files for the run's catchments are not there: "
                              f"{', '.join(missing[:3])}")
        return root
    tried = []
    for root in (base_path.parent, base_path.parent.parent):
        missing = _missing(paths, root, catchments)
        if not missing:
            return root
        tried.append(f"{root} (no {missing[0]})")
    raise PluginError("cannot tell what the base realization's relative paths are relative to; "
                      f"tried {'; '.join(tried)}. Pass --base-root (ngen's working folder for the "
                      "base)")


def _forcing_variables(realization: Dict, folder: Path) -> Optional[Set[str]]:
    """The variable names of a NetCDF forcing, or None if they cannot be read."""
    forcing = realization.get("global", {}).get("forcing", {})
    if not isinstance(forcing, dict) or str(forcing.get("provider", "")).lower() != "netcdf":
        return None
    path = Path(str(forcing.get("path", ""))).expanduser()
    path = path if path.is_absolute() else folder / path
    try:
        import netCDF4
        with netCDF4.Dataset(str(path)) as ds:
            return set(ds.variables)
    except Exception:                                   # noqa: BLE001 - optional check
        return None


def _time_text(time: Any) -> str:
    if not isinstance(time, dict):
        return "none"
    return (f"{time.get('start_time')} to {time.get('end_time')} "
            f"every {time.get('output_interval')} s")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_") or "base"


# ------------------------------------------------------------------ chain steps
class _Open(NamedTuple):
    """A module input without a (known) source: ``module`` maps ``input`` to ``value``."""

    module: Dict
    input: str
    value: str


#: ``(index in the base's modules, module)`` in run order; the plugin's index is None.
_Order = List[Tuple[Optional[int], Dict]]


@dataclass
class _Base:
    """The base realization: as read, and the copy with absolute paths that ``chain`` changes."""

    path: Path
    real: Dict
    absolute: Dict
    root: Path
    multi: Dict                 # the absolute copy's global bmi_multi
    modules: List[Dict]         # its modules (the list is replaced in ``multi`` at the end)


def _load_base(base: PathLike, run: RunSpec, plugin, base_root: Optional[PathLike]) -> _Base:
    """Read the base, make its relative paths absolute and check it can take the plugin."""
    path = Path(base).expanduser().resolve()
    real = _read_json(path, "base realization")
    relative = _global_multi(real, path)
    root = _base_root(path, relative.get("params", {}).get("modules", []), _run_catchments(run),
                      base_root)
    absolute = absolutize(real, root)
    multi = absolute["global"]["formulations"][0]
    modules: List[Dict] = multi.get("params", {}).get("modules", [])
    if any(_mtype(m).lower() in plugin.match_names() for m in modules):
        raise PluginError(f"the base realization already has a {plugin.file.bmi.model_type_name} "
                          "module")
    return _Base(path, real, absolute, root, multi, modules)


def _load_plugin_module(run: RunSpec, plugin, provides: Dict[str, str]) -> Tuple[Dict, Dict]:
    """The plugin's realization and its module, which must list every output ``provides`` names."""
    plugin_real = _read_json(run.realization, f"{plugin.name}'s realization")
    module = _plugin_module(plugin_real, run.realization, plugin.match_names(), plugin.name)
    plugin_outputs = _declared_outputs(module)
    bad = {k: v for k, v in provides.items() if v not in plugin_outputs}
    if bad:
        raise PluginError(f"{plugin.name}'s chain.provides names outputs its module does not list "
                          f"(output_variables or main_output_variable: "
                          f"{', '.join(sorted(plugin_outputs)) or 'none'}): "
                          + ", ".join(f"{k} -> {v}" for k, v in bad.items()))
    return plugin_real, module


def _select_modules(modules: Sequence[Dict], registry: Dict[str, Dict], feed: str,
                    drop: Sequence[str],
                    drop_params: Sequence[str]) -> Tuple[int, List[int], List[int]]:
    """Indices into ``modules`` of the feed, the dropped modules and those losing model_params."""
    feed_i = _find(feed, modules, registry, "--feed")
    if _is_sloth(modules[feed_i]):
        raise PluginError("--feed cannot be SLOTH")
    dropped_i = sorted({_find(d, modules, registry, "--drop") for d in drop})
    if feed_i in dropped_i:
        raise PluginError(f"--drop {_mtype(modules[feed_i])} removes the --feed module")
    no_params_i = sorted({_find(d, modules, registry, "--drop-params") for d in drop_params})
    for i in no_params_i:
        if _is_sloth(modules[i]):
            raise PluginError("--drop-params cannot be SLOTH: its model_params are its outputs")
        if i in dropped_i:
            raise PluginError(f"--drop-params {_mtype(modules[i])}: that module is dropped")
        if not modules[i]["params"].get("model_params"):
            raise PluginError(f"--drop-params {_mtype(modules[i])}: it has no model_params in the "
                              "base")
    return feed_i, dropped_i, no_params_i


def _providers(value: str, modules: Sequence[Dict], declared: Dict[int, Set[str]]) -> str:
    """The modules that declare ``value`` as an output, for the report."""
    owners = [_mtype(modules[i]) for i in declared if value in declared[i]]
    return ", ".join(owners) if owners else "forcing or an undeclared output"


def _rewire_feed(feed_mod: Dict, modules: Sequence[Dict], declared: Dict[int, Set[str]],
                 provides: Dict[str, str], plugin_name: str, report: List[str]) -> None:
    """Map each ``provides`` input of the feed module to the plugin's output."""
    feed_map = feed_mod["params"].setdefault("variables_names_map", {})
    all_inputs = {k for m in modules for k in (m["params"].get("variables_names_map") or {})}
    for std, out in provides.items():
        old = feed_map.get(std)
        if old is None and std not in all_inputs:
            raise PluginError(f"{plugin_name} provides {std!r}, but {_mtype(feed_mod)} maps no "
                              f"such input and no module of the base uses it; {_mtype(feed_mod)} "
                              f"maps: {', '.join(sorted(feed_map)) or 'nothing'}")
        feed_map[std] = out
        was = f"{old} ({_providers(old, modules, declared)})" if old is not None else "unmapped"
        report.append(f"{_mtype(feed_mod)} {std}: {was} -> {out} ({plugin_name})")


def _module_order(modules: Sequence[Dict], dropped_i: Sequence[int], feed_i: int,
                  module: Dict) -> _Order:
    """``(index in modules, module)`` in run order; the plugin's (index None) is before the feed."""
    order: _Order = [(i, m) for i, m in enumerate(modules) if i not in dropped_i]
    pos = next(k for k, (i, _) in enumerate(order) if i == feed_i)
    order.insert(pos, (None, module))
    return order


def _unsourced_inputs(order: _Order, dropped_i: Sequence[int], dropped_outputs: Set[str],
                      provided: Set[str], forcing: Optional[Set[str]]
                      ) -> Tuple[List[_Open], List[_Open]]:
    """The inputs of the kept modules without a source: ``(unsatisfied, unverified)``."""
    unsatisfied: List[_Open] = []
    unverified: List[_Open] = []
    # A value that is neither a declared output nor a forcing variable may still be an
    # undeclared output of an earlier module (Noah's EVAPOTRANS is not in its realization).
    # Only SLOTH's outputs are all declared. With a readable forcing, the value has no source
    # if a dropped module came before this one, or no earlier module could have made it.
    for k, (i, m) in enumerate(order):
        if i is None:
            continue                        # the plugin's own inputs are its prepare's business
        earlier_open = any(not _is_sloth(e) for _, e in order[:k])
        for inp, value in (m["params"].get("variables_names_map") or {}).items():
            if value in provided or (forcing is not None and value in forcing):
                continue
            if value in dropped_outputs or (forcing is not None and (
                    any(d < i for d in dropped_i) or not earlier_open)):
                unsatisfied.append(_Open(m, inp, value))
            else:
                unverified.append(_Open(m, inp, value))
    return unsatisfied, unverified


def _fill_zero(fills: Sequence[Fill], order: _Order, provided: Set[str], unsatisfied: List[_Open],
               unverified: List[_Open], report: List[str]) -> Tuple[List[_Open], List[_Open]]:
    """Give the inputs ``fills`` name a constant-0 SLOTH variable; returns what is still open."""
    sloths = [m for _, m in order if _is_sloth(m)]
    if not sloths:
        raise PluginError("--fill-zero needs a SLOTH module in the base realization, and it "
                          "has none")
    sloth_params = sloths[0]["params"].setdefault("model_params", {})
    open_inputs = unsatisfied + unverified
    for fill in fills:
        hits = [t for t in open_inputs if t.input == fill.input]
        if not hits:
            maps = {k: v for _, m in order
                    for k, v in (m["params"].get("variables_names_map") or {}).items()}
            if fill.input in maps:
                raise PluginError(f"--fill-zero {fill.input}: that input already comes from "
                                  f"{maps[fill.input]}")
            raise PluginError(f"--fill-zero {fill.input}: no module maps that input; inputs "
                              f"without a source: "
                              f"{', '.join(sorted({t.input for t in open_inputs})) or 'none'}")
        same = [k for k in sloth_params if _sloth_var(k) == fill.variable]
        if same and same != [fill.sloth_key()]:
            raise PluginError(f"--fill-zero {fill.input}: SLOTH already has {same[0]}")
        if fill.variable in provided - _declared_outputs(sloths[0]):
            raise PluginError(f"--fill-zero {fill.input}: {fill.variable} is already an output "
                              "of another module; choose another name (INPUT=VARIABLE:UNITS)")
        sloth_params[fill.sloth_key()] = "0.0"
        for t in hits:
            t.module["params"]["variables_names_map"][fill.input] = fill.variable
            report.append(f"{_mtype(t.module)} {fill.input}: {t.value} -> {fill.variable} "
                          f"(SLOTH, constant 0 {fill.units})")
        unsatisfied = [t for t in unsatisfied if t.input != fill.input]
        unverified = [t for t in unverified if t.input != fill.input]
    return unsatisfied, unverified


def _check_sources(plugin_name: str, unsatisfied: Sequence[_Open], unverified: Sequence[_Open],
                   forcing: Optional[Set[str]], dropped: Sequence[Dict], notes: List[str]) -> None:
    """An input with no source is an error; one that may have a source is a note."""
    if unsatisfied:
        listed = "; ".join(f"{_mtype(t.module)} {t.input} <- {t.value}" for t in unsatisfied)
        gone = ", ".join(_mtype(m) for m in dropped)
        raise PluginError(f"inputs without a source (not in {plugin_name}'s forcing, not an "
                          f"output of any module{', dropped: ' + gone if gone else ''}): {listed}. "
                          "Give each a constant 0 with --fill-zero INPUT:UNITS (from SLOTH), or "
                          "keep the module that supplied it")
    if forcing is None and unverified:
        notes.append(f"{plugin_name}'s forcing was not read (not NetCDF, or netCDF4 is not "
                     "installed), so inputs that are neither forcing variables nor declared "
                     "outputs could not be checked")
    for t in unverified:
        notes.append(f"{_mtype(t.module)} {t.input} <- {t.value}: not a declared output of any "
                     "module" + ("" if forcing is None else " nor in the forcing")
                     + "; ngen fails if no earlier module provides it")


def _build_realization(plugin_name: str, plugin_real: Dict, base: _Base, order: _Order,
                       module: Dict, no_params_i: Sequence[int], report: List[str],
                       notes: List[str]) -> Dict:
    """The chained realization: the plugin's time, forcing, output_root; the base's formulation."""
    base.multi["params"]["modules"] = [m for _, m in order]
    out = copy.deepcopy(plugin_real)
    out.setdefault("global", {})["formulations"] = [base.multi]
    for key, value in base.real.items():
        if key not in out and key not in ("global", "catchments", "routing", "time"):
            out[key] = copy.deepcopy(value)
    base_time, plugin_time = base.real.get("time"), plugin_real.get("time")
    if base_time != plugin_time:
        line = (f"time: {plugin_name}'s ({_time_text(plugin_time)}) is kept, as it matches its "
                f"forcing; the base's was {_time_text(base_time)}")
        step = [t.get("output_interval") if isinstance(t, dict) else None
                for t in (base_time, plugin_time)]
        (notes if step[0] != step[1] else report).append(
            line + (" (a different output interval: check the models' and t-route's time steps)"
                    if step[0] != step[1] else ""))
    for i, m in order:
        if i in no_params_i:
            gone = m["params"].pop("model_params")
            report.append(f"{_mtype(m)}: the base's model_params removed ({', '.join(gone)}); "
                          "it uses its init_config values")
        elif m is not module and m["params"].get("model_params") and not _is_sloth(m):
            report.append(f"{_mtype(m)} keeps the base's model_params "
                          f"({', '.join(m['params']['model_params'])}); they apply to every "
                          "catchment of the run (--drop-params removes them)")
    report.append("modules: " + ", ".join(_mtype(m) for _, m in order))
    return out


@contextmanager
def _remove_on_error(written: List[Path]) -> Iterator[None]:
    """Delete the files in ``written`` (appended to as they are created) if the block raises."""
    try:
        yield
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise


def _copy_routing(routing: Optional[PathLike], base: _Base, run: RunSpec, name: str, out: Dict,
                  report: List[str], written: List[Path]) -> Optional[Path]:
    """Copy the t-route YAML into the run folder with absolute input paths; point ``out`` at it."""
    base_routing = base.absolute.get("routing")
    base_routing = base_routing if isinstance(base_routing, dict) else None
    src = Path(routing).expanduser().resolve() if routing is not None else (
        Path(base_routing["t_route_config_file_with_path"])
        if base_routing and base_routing.get("t_route_config_file_with_path") else None)
    if src is None:
        return None
    from ..routing import write_absolute_config
    routing_out = run.folder / f"troute_{name}.yaml"
    if src.resolve() == routing_out.resolve():   # overwritten, or deleted on an error
        raise PluginError(f"t-route config {src} is the file chaining writes; copy it to another "
                          "name and pass that with --routing")
    try:
        write_absolute_config(src, routing_out, base.root)
    except ValueError as e:
        raise PluginError(str(e)) from None
    written.append(routing_out)     # only now: a bad src must not delete a file already there
    block = copy.deepcopy(base.real.get("routing")) if isinstance(base.real.get("routing"),
                                                                  dict) else {}
    block["t_route_config_file_with_path"] = f"./{routing_out.name}"
    out["routing"] = block
    report.append(f"routing: {routing_out.name} (from {src}; input paths from {base.root})")
    return routing_out


def _write_realization(run: RunSpec, out: Dict, name: str, gpkg: Optional[PathLike],
                       notes: List[str], written: List[Path]) -> Tuple[Path, Dict]:
    """Write the realization and check it loads; returns its path and the new run file's content.

    The realization is written and checked before the run file points at it.
    """
    real_path = run.folder / f"realization_{name}.json"
    written.append(real_path)
    real_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_json = _read_json(run.folder / RUN_FILE, "run file")
    run_json["realization"] = real_path.name
    if gpkg is not None:
        run_json["catchment_data"] = run_json["nexus_data"] = \
            str(Path(gpkg).expanduser().resolve())
        data = Path(run_json["catchment_data"])
    else:
        data = None
    chained = RunSpec(folder=run.folder, realization=real_path,
                      catchment_data=data or run.catchment_data,
                      nexus_data=data or run.nexus_data,
                      catchments=run.catchments, nexus=run.nexus)
    try:
        from ..project import Project
    except ImportError as e:                           # bmi_setup is not installed here
        notes.append(f"the chained realization was not loaded with Project ({e})")
    else:
        Project.from_run(chained)
    return real_path, run_json


# ------------------------------------------------------------------ chain
def chain(run: RunSpec, plugin, base: PathLike, feed: str, *, base_root: Optional[PathLike] = None,
          drop: Sequence[str] = (), fill_zero: Sequence[Union[str, Fill]] = (),
          routing: Optional[PathLike] = None, gpkg: Optional[PathLike] = None,
          drop_params: Sequence[str] = ()) -> ChainResult:
    """Put ``plugin``'s module of the prepared ``run`` into ``base``'s bmi_multi, before ``feed``.

    ``feed``, ``drop`` (modules to remove) are model_type_names or built-in keys
    (``cfe``, ``noah``). Each ``chain.provides`` input of ``feed`` is mapped to the
    plugin's output, replacing what supplied it. An input left without a source
    (its supplier was dropped) is an error unless ``fill_zero`` gives it a
    constant 0 from the base's SLOTH module. The base's paths are made absolute
    against ``base_root`` (default: the base's folder or its parent, whichever
    holds its init_config files); nothing is copied or linked. The plugin's
    ``time`` and forcing are kept. ``routing`` (a t-route YAML) replaces the
    base's; either is copied into the run folder with absolute input paths.
    ``drop_params`` names kept modules (not SLOTH) whose base ``model_params``
    are removed, so they run on their init_config values; other modules keep
    theirs, and the report lists them. ``gpkg`` becomes the run's hydrofabric.
    ``realization_<plugin>_<feed>.json`` and ``chain-report.txt`` are written and
    ``ngen-run.json`` points at them.
    """
    provides = plugin.file.chain.provides if plugin.file.chain is not None else None
    if not provides:
        raise PluginError(f"plugin {plugin.name!r} has no 'chain' section in its plugin file, so "
                          "it does not say which inputs its outputs can supply")
    fills = [f if isinstance(f, Fill) else parse_fill(f) for f in fill_zero]
    registry = builtin_registry.load_registry()
    report: List[str] = []
    notes: List[str] = []

    base_info = _load_base(base, run, plugin, base_root)
    plugin_real, module = _load_plugin_module(run, plugin, provides)
    report.append(f"base: {base_info.path} (relative paths from {base_info.root})")

    modules = base_info.modules
    feed_i, dropped_i, no_params_i = _select_modules(modules, registry, feed, drop, drop_params)
    feed_mod = modules[feed_i]
    declared = {i: _declared_outputs(m) for i, m in enumerate(modules)}
    _rewire_feed(feed_mod, modules, declared, provides, plugin.name, report)

    # Modules in order: the plugin's just before the feed, dropped ones gone.
    order = _module_order(modules, dropped_i, feed_i, module)
    report.extend(f"dropped {_mtype(modules[i])}" for i in dropped_i)
    dropped_outputs = set().union(*(declared[i] for i in dropped_i)) if dropped_i else set()

    # Inputs left without a source: --fill-zero gives some a constant 0; the rest is an error
    # (certainly no source) or a note (maybe an undeclared output).
    provided = set().union(*(_declared_outputs(m) for _, m in order))
    forcing = _forcing_variables(plugin_real, run.folder)
    unsatisfied, unverified = _unsourced_inputs(order, dropped_i, dropped_outputs, provided,
                                                forcing)
    if fills:
        unsatisfied, unverified = _fill_zero(fills, order, provided, unsatisfied, unverified,
                                             report)
    _check_sources(plugin.name, unsatisfied, unverified, forcing,
                   [modules[i] for i in dropped_i], notes)

    name = f"{plugin.name}_{_slug(feed)}"
    out = _build_realization(plugin.name, plugin_real, base_info, order, module, no_params_i,
                             report, notes)
    # On any failure the new files are removed, so the plugin-only run folder is left as it was.
    written: List[Path] = []
    with _remove_on_error(written):
        routing_out = _copy_routing(routing, base_info, run, name, out, report, written)
        real_path, run_json = _write_realization(run, out, name, gpkg, notes, written)

    report.extend(f"warning: {n}" for n in notes)
    report.append(f"realization: {real_path.name} "
                  f"({run.realization.name} is the {plugin.name}-only one)")
    (run.folder / REPORT_FILE).write_text("\n".join(report) + "\n", encoding="utf-8")
    (run.folder / RUN_FILE).write_text(json.dumps(run_json, indent=2) + "\n", encoding="utf-8")
    for note in notes:
        warnings.warn(note, PluginWarning, stacklevel=2)
    return ChainResult(RunSpec.load(run.folder), real_path, report, routing_out)
