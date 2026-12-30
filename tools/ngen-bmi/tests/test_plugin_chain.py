"""Chaining a plugin into a base realization (``ngen_bmi.plugins.chain``), without ngen."""

import json
import warnings
from types import SimpleNamespace

import pytest
from pydantic.v1 import ValidationError

from conftest import make_gpkg
from ngen_bmi.plugins import PluginError, PluginWarning, RunSpec
from ngen_bmi.plugins.chain import (REPORT_FILE, ChainFiles, ChainSource, Fill, chain,
                                    parse_fill, parse_mapping)
from ngen_bmi.plugins.cli import main
from ngen_bmi.plugins.schema import PluginFile

PRECIP = "atmosphere_water__liquid_equivalent_precipitation_rate"
PET = "water_potential_evaporation_flux"
CATS = ["cat-1", "cat-2"]


def _mod(name, mtype, **params):
    return {"name": name, "params": {"name": name, "model_type_name": mtype, **params}}


def ngiab_base(cats=CATS):
    """SLOTH + Noah + CFE, as NGIAB writes it (relative paths from the base's parent)."""
    sloth = _mod("bmi_c++", "SLOTH", main_output_variable="z", init_config="/dev/null",
                 library_file="/dmod/shared_libs/libslothmodel.so",
                 model_params={"sloth_ice_fraction_schaake(1,double,m,node)": "0.0",
                               "sloth_soil_moisture_profile(1,double,1,node)": "0.0"})
    noah = _mod("bmi_fortran", "NoahOWP", main_output_variable="QINSUR",
                init_config="./config/cat_config/NOAH-OWP-M/{{id}}.input",
                library_file="/dmod/shared_libs/libsurfacebmi.so",
                variables_names_map={"PRCPNONC": "precip_rate", "SFCTMP": "TMP_2maboveground"})
    cfe = _mod("bmi_c", "CFE", main_output_variable="Q_OUT",
               init_config="./config/cat_config/CFE/{{id}}.ini",
               library_file="/dmod/shared_libs/libcfebmi.so",
               variables_names_map={PRECIP: "QINSUR", PET: "EVAPOTRANS",
                                    "ice_fraction_schaake": "sloth_ice_fraction_schaake",
                                    "soil_moisture_profile": "sloth_soil_moisture_profile"})
    return {
        "global": {
            "formulations": [{"name": "bmi_multi", "params": {
                "name": "bmi_multi", "model_type_name": "bmi_multi",
                "main_output_variable": "Q_OUT", "init_config": "", "uses_forcing_file": False,
                "modules": [sloth, noah, cfe]}}],
            "forcing": {"path": "./forcings/forcings.nc", "provider": "NetCDF"},
        },
        "time": {"start_time": "2010-10-01 00:00:00", "end_time": "2011-09-30 00:00:00",
                 "output_interval": 3600},
        "routing": {"t_route_config_file_with_path": "./config/troute.yaml"},
        "output_root": "./outputs/ngen",
    }


@pytest.fixture
def base(tmp_path):
    """An NGIAB-style data folder: ``gage/config/realization.json`` and its files."""
    root = tmp_path / "gage"
    for cat in CATS:
        for sub, ext in (("CFE", "ini"), ("NOAH-OWP-M", "input")):
            f = root / "config" / "cat_config" / sub / f"{cat}.{ext}"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x=1\n")
    make_gpkg(root / "config" / "hf.gpkg")
    (root / "config" / "troute.yaml").write_text(
        "network_topology_parameters:\n  supernetwork_parameters:\n"
        "    geo_file_path: ./config/hf.gpkg\n"
        "compute_parameters:\n  forcing_parameters:\n    qlat_input_folder: ./outputs/ngen/\n"
        "    dt: 300\n")
    path = root / "config" / "realization.json"
    path.write_text(json.dumps(ngiab_base()))
    return path


def snow_realization():
    """What a snow plugin's prepare writes: a global bmi_multi with its one module."""
    module = _mod("bmi_c++", "SNOW", library_file="/opt/snow/lib/libsnow.so",
                  init_config="./config/snow/{{id}}/control.dat", main_output_variable="SWIT",
                  output_variables=["SWIT", "SWE"],
                  variables_names_map={"Prec": PRECIP})
    del module["params"]["name"]
    return {
        "time": {"start_time": "2010-12-01 00:00:00", "end_time": "2011-01-31 23:00:00",
                 "output_interval": 3600},
        "output_root": "./outputs/ngen",
        "global": {
            "formulations": [{"name": "bmi_multi", "params": {
                "model_type_name": "bmi_multi", "main_output_variable": "SWIT", "init_config": "",
                "uses_forcing_file": False, "modules": [module]}}],
            "forcing": {"path": "./forcings_snow.nc", "provider": "NetCDF"},
        },
    }


@pytest.fixture
def snow_run(tmp_path, base):
    """A run folder as the snow plugin's prepare leaves it."""
    folder = tmp_path / "run"
    folder.mkdir()
    for cat in CATS:
        f = folder / "config" / "snow" / cat / "control.dat"
        f.parent.mkdir(parents=True)
        f.write_text("x\n")
    (folder / "realization.json").write_text(json.dumps(snow_realization()))
    gpkg = make_gpkg(folder / "config" / "hf-copy.gpkg")
    (folder / "ngen-run.json").write_text(json.dumps({
        "schema_version": 1, "realization": "realization.json", "catchment_data": str(gpkg),
        "nexus_data": str(gpkg), "catchments": CATS}))
    return RunSpec.load(folder)


def snow_plugin(provides=None):
    file = PluginFile.parse_obj({
        "schema_version": 1, "name": "snow",
        "bmi": {"type": "bmi_c++", "model_type_name": "SNOW",
                "library": "/opt/snow/lib/libsnow.so"},
        "chain": {"provides": provides or {PRECIP: "SWIT"}}})
    return SimpleNamespace(name="snow", file=file, match_names=lambda: {"snow"})


def snow_source(provides=None):
    return ChainSource.from_plugin(snow_plugin(provides))


#: The snow model as chain_run sees it when no installed plugin has its type name.
UNPLUGGED = ChainSource("snow", frozenset({"snow"}), None)


def run_chain(run, base, **kw):
    source = kw.pop("source", None) or snow_source(kw.pop("provides", None))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # Project not loadable without bmi_setup
        return chain(run, source, base, kw.pop("feed", "cfe"), **kw)


def edit_json(path, change):
    """Apply ``change(data)`` to the JSON file ``path``."""
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def modules_of(realization):
    return realization["global"]["formulations"][0]["params"]["modules"]


def by_type(realization, mtype):
    return next(m["params"] for m in modules_of(realization)
                if m["params"]["model_type_name"] == mtype)


# ------------------------------------------------------------------ schema
def test_schema_accepts_chain():
    assert snow_plugin().file.chain.provides == {PRECIP: "SWIT"}


@pytest.mark.parametrize("chain_section", [{}, {"provides": {}}, {"provides": {PRECIP: ""}},
                                           {"provides": {PRECIP: "SWIT"}, "other": 1}])
def test_schema_rejects_bad_chain(chain_section):
    with pytest.raises(ValidationError):
        PluginFile.parse_obj({"schema_version": 1, "name": "snow",
                              "bmi": {"type": "bmi_c++", "model_type_name": "SNOW", "library": "x"},
                              "chain": chain_section})


# ------------------------------------------------------------------ --fill-zero
def test_parse_fill():
    assert parse_fill(f"{PET}:m s-1") == Fill(PET, f"sloth_{PET}", "m s-1")
    assert parse_fill(f"{PET}=sloth_pet:m/s") == Fill(PET, "sloth_pet", "m/s")
    assert parse_fill(f"{PET}=sloth_pet:m/s").sloth_key() == "sloth_pet(1,double,m/s,node)"


@pytest.mark.parametrize("spec", ["pet", ":m", "pet:", "pet=:m", "pet=a b:m", "pet:m,s"])
def test_parse_fill_rejects(spec):
    with pytest.raises(ValueError):
        parse_fill(spec)


# ------------------------------------------------------------------ chain
def test_chain_inserts_before_feed_and_rewires(snow_run, base, tmp_path):
    result = run_chain(snow_run, base, gpkg=base.parent / "hf.gpkg")
    real = json.loads(result.realization.read_text())
    assert [m["params"]["model_type_name"] for m in modules_of(real)] == \
        ["SLOTH", "NoahOWP", "SNOW", "CFE"]                            # just before the feed
    cfe = by_type(real, "CFE")
    assert cfe["variables_names_map"][PRECIP] == "SWIT"
    assert cfe["variables_names_map"][PET] == "EVAPOTRANS"           # Noah kept
    assert f"CFE {PRECIP}: QINSUR (NoahOWP) -> SWIT (snow)" in result.report
    # Base paths absolute against the base's parent; the plugin's stay relative to the run.
    root = base.parent.parent
    assert cfe["init_config"] == str(root / "config" / "cat_config" / "CFE" / "{{id}}.ini")
    assert by_type(real, "SNOW")["init_config"] == "./config/snow/{{id}}/control.dat"
    # The plugin's time and forcing, the base's bmi_multi output.
    assert real["time"] == snow_realization()["time"]
    assert real["global"]["forcing"]["path"] == "./forcings_snow.nc"
    assert real["global"]["formulations"][0]["params"]["main_output_variable"] == "Q_OUT"
    assert any(line.startswith("time: snow's") for line in result.report)   # same step: no note
    assert not any(line.startswith("CFE keeps the base's model_params")
                   for line in result.report)                          # the fixture has none
    # The run file points at the chained realization and the base's gpkg.
    run_file = json.loads((snow_run.folder / "ngen-run.json").read_text())
    assert run_file["realization"] == "realization_snow_cfe.json"
    assert run_file["catchment_data"] == str((base.parent / "hf.gpkg").resolve())
    assert run_file["catchments"] == CATS
    assert result.run.realization == result.realization
    assert (snow_run.folder / "realization.json").is_file()           # the plugin-only one stays
    assert (snow_run.folder / REPORT_FILE).read_text().splitlines() == result.report
    assert not [p for p in snow_run.folder.rglob("*") if p.is_symlink()]


def test_chain_copies_routing_with_absolute_inputs(snow_run, base):
    result = run_chain(snow_run, base)
    import yaml
    real = json.loads(result.realization.read_text())
    assert real["routing"]["t_route_config_file_with_path"] == "./troute_snow_cfe.yaml"
    cfg = yaml.safe_load(result.routing.read_text())
    geo = cfg["network_topology_parameters"]["supernetwork_parameters"]["geo_file_path"]
    assert geo == str((base.parent.parent / "config" / "hf.gpkg").resolve())
    # Outputs are moved into run_dir at run time, so they are left alone here.
    assert cfg["compute_parameters"]["forcing_parameters"]["qlat_input_folder"] == "./outputs/ngen/"


def test_chain_routing_override(snow_run, base, tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text("network_topology_parameters:\n  supernetwork_parameters:\n"
                     "    geo_file_path: ./config/hf.gpkg\n")
    result = run_chain(snow_run, base, routing=other)
    assert any(line.startswith(f"routing: troute_snow_cfe.yaml (from {other.resolve()};")
               for line in result.report)


def test_chain_without_routing(snow_run, base):
    data = json.loads(base.read_text())
    del data["routing"]
    base.write_text(json.dumps(data))
    result = run_chain(snow_run, base)
    assert result.routing is None
    assert "routing" not in json.loads(result.realization.read_text())


def write_forcing(run, names):
    """A NetCDF forcing for the snow run with these variables (needs netCDF4)."""
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(str(run.folder / "forcings_snow.nc"), "w") as ds:
        ds.createDimension("time", 1)
        for name in names:
            ds.createVariable(name, "f8", ("time",))


def test_drop_without_fill_lists_unsatisfied(snow_run, base):
    write_forcing(snow_run, [PRECIP])
    with pytest.raises(PluginError, match=PET) as e:
        run_chain(snow_run, base, drop=["noah"])
    assert "EVAPOTRANS" in str(e.value) and "--fill-zero" in str(e.value)
    # Nothing was written and the plugin-only run is untouched.
    assert json.loads((snow_run.folder / "ngen-run.json").read_text())["realization"] == \
        "realization.json"
    assert not list(snow_run.folder.glob("realization_snow_*"))
    assert not list(snow_run.folder.glob("troute_*"))


def test_report_says_when_the_bases_forcing_differs(snow_run, base):
    root = base.parent.parent
    result = run_chain(snow_run, base)
    assert (f"forcing: snow's ({snow_run.folder / 'forcings_snow.nc'}, provider NetCDF) is used; "
            f"the base's was {root / 'forcings' / 'forcings.nc'}, provider NetCDF") in result.report


def test_report_is_silent_when_both_use_the_same_forcing(snow_run, base):
    # The same file, written relative to each realization's own folder.
    edit_json(base, lambda d: d["global"]["forcing"].update(path="../run/forcings_snow.nc"))
    result = run_chain(snow_run, base)
    assert not [line for line in result.report if line.startswith("forcing:")]


def test_report_handles_a_forcing_without_a_path(snow_run, base):
    edit_json(base, lambda d: d["global"].update(forcing={"provider": "NullForcingProvider"}))
    result = run_chain(snow_run, base)
    assert [line for line in result.report if line.startswith("forcing:")
            and line.endswith("the base's was provider NullForcingProvider")]


def test_unreadable_forcing_gives_warnings_not_errors(snow_run, base):
    # No forcing file: inputs that may be forcing variables cannot be told apart.
    with pytest.warns(PluginWarning, match="forcing was not read"):
        result = chain(snow_run, snow_source(), base, "cfe", drop=["noah"])
    assert any(f"CFE {PET} <- EVAPOTRANS" in line for line in result.report)


def test_kept_module_without_forcing_variables_is_an_error(snow_run, base):
    # Noah (kept) reads precip_rate and TMP_2maboveground, which the snow forcing lacks, and
    # only SLOTH, whose outputs are all declared, comes before it.
    write_forcing(snow_run, [PRECIP])
    with pytest.raises(PluginError, match="NoahOWP PRCPNONC <- precip_rate"):
        run_chain(snow_run, base)
    write_forcing(snow_run, [PRECIP, "precip_rate", "TMP_2maboveground"])
    result = run_chain(snow_run, base)                  # EVAPOTRANS may be Noah's: a warning
    assert any(f"CFE {PET} <- EVAPOTRANS: not a declared output" in line
               for line in result.report)


def break_project(monkeypatch, error):
    """Make loading the chained realization fail, as an invalid one does."""
    import sys
    import types
    fake = types.ModuleType("ngen_bmi.project")

    class Project:
        @classmethod
        def from_run(cls, run):
            raise error

    fake.Project = Project
    monkeypatch.setitem(sys.modules, "ngen_bmi.project", fake)


def test_failed_validation_leaves_the_run_folder_as_it_was(snow_run, base, monkeypatch):
    break_project(monkeypatch, ValueError("bad realization"))
    before = sorted(p.name for p in snow_run.folder.iterdir())
    with pytest.raises(ValueError, match="bad realization"):
        run_chain(snow_run, base)
    assert sorted(p.name for p in snow_run.folder.iterdir()) == before
    assert json.loads((snow_run.folder / "ngen-run.json").read_text())["realization"] == \
        "realization.json"


def test_failed_repeat_keeps_earlier_chain(snow_run, base, monkeypatch):
    first = run_chain(snow_run, base)
    files = [first.realization, first.routing, snow_run.folder / REPORT_FILE,
             snow_run.folder / "ngen-run.json"]
    before = [f.read_bytes() for f in files]
    data = json.loads(base.read_text())                 # the repeat would write other contents
    by_type(data, "CFE")["model_params"] = {"b": 7.0}
    base.write_text(json.dumps(data))
    troute = base.parent / "troute.yaml"
    troute.write_text(troute.read_text().replace("dt: 300", "dt: 60"))
    break_project(monkeypatch, PluginError("bad realization"))
    with pytest.raises(PluginError, match="bad realization"):
        run_chain(snow_run, base)
    assert [f.read_bytes() for f in files] == before


def test_failure_writing_the_run_file_restores_everything(snow_run, base, monkeypatch):
    before = {p.name: p.read_bytes() for p in snow_run.folder.iterdir() if p.is_file()}

    def load(path):
        raise PluginError("unreadable run file")

    monkeypatch.setattr(RunSpec, "load", load)
    with pytest.raises(PluginError, match="unreadable run file"):
        run_chain(snow_run, base)
    assert {p.name: p.read_bytes() for p in snow_run.folder.iterdir() if p.is_file()} == before


def test_chain_uses_given_file_names(snow_run, base):
    before = (snow_run.folder / "ngen-run.json").read_bytes()
    result = run_chain(snow_run, base, files=ChainFiles("ngen-run_x.json", "report_x.txt"))
    assert (snow_run.folder / "ngen-run_x.json").is_file()
    assert (snow_run.folder / "report_x.txt").read_text().splitlines() == result.report
    assert not (snow_run.folder / REPORT_FILE).exists()
    assert result.run.realization == result.realization
    assert result.run.catchments == CATS and result.run.nexus == ["nex-1", "nex-2"]
    assert (snow_run.folder / "ngen-run.json").read_bytes() == before


def test_two_fills_of_one_variable_with_other_units(snow_run, base):
    data = json.loads(base.read_text())
    by_type(data, "CFE")["variables_names_map"]["other_flux"] = "EVAPOTRANS"
    base.write_text(json.dumps(data))
    with pytest.raises(PluginError, match="SLOTH already has sloth_pet"):
        run_chain(snow_run, base, drop=["noah"],
                  fill_zero=[f"{PET}=sloth_pet:m/s", "other_flux=sloth_pet:mm/h"])


def test_kept_model_params_are_reported(snow_run, base):
    data = json.loads(base.read_text())
    by_type(data, "CFE")["model_params"] = {"b": 7.0, "satdk": 0.001}
    base.write_text(json.dumps(data))
    result = run_chain(snow_run, base)
    assert "CFE keeps the base's model_params (b, satdk); they apply to every catchment of the " \
           "run (--drop-params removes them)" in result.report
    assert by_type(json.loads(result.realization.read_text()), "CFE")["model_params"] == \
        {"b": 7.0, "satdk": 0.001}


def test_drop_params_removes_base_model_params(snow_run, base):
    data = json.loads(base.read_text())
    by_type(data, "CFE")["model_params"] = {"b": 7.0, "satdk": 0.001}
    by_type(data, "NoahOWP")["model_params"] = {"MFSNO": 2.0}
    base.write_text(json.dumps(data))
    result = run_chain(snow_run, base, drop_params=["cfe"])
    real = json.loads(result.realization.read_text())
    assert "model_params" not in by_type(real, "CFE")
    assert by_type(real, "NoahOWP")["model_params"] == {"MFSNO": 2.0}
    assert "CFE: the base's model_params removed (b, satdk); it uses its init_config values" \
        in result.report
    assert any(line.startswith("NoahOWP keeps the base's model_params") for line in result.report)


@pytest.mark.parametrize("target, extra, message", [
    ("SLOTH", {}, "cannot be SLOTH"),
    ("noah", {"drop": ["noah"]}, "that module is dropped"),
    ("cfe", {}, "has no model_params"),
])
def test_drop_params_refused(snow_run, base, target, extra, message):
    data = json.loads(base.read_text())
    by_type(data, "NoahOWP")["model_params"] = {"MFSNO": 2.0}
    base.write_text(json.dumps(data))
    with pytest.raises(PluginError, match=message):
        run_chain(snow_run, base, drop_params=[target], **extra)


def test_base_root_checks_every_catchment(snow_run, base):
    (base.parent / "cat_config" / "CFE" / "cat-2.ini").unlink()
    with pytest.raises(PluginError, match="cat-2.ini"):
        run_chain(snow_run, base)


def test_drop_with_fill_adds_sloth_variable(snow_run, base):
    result = run_chain(snow_run, base, drop=["noah"], fill_zero=[f"{PET}=sloth_pet:m s-1"])
    real = json.loads(result.realization.read_text())
    assert [m["params"]["model_type_name"] for m in modules_of(real)] == ["SLOTH", "SNOW", "CFE"]
    assert by_type(real, "SLOTH")["model_params"]["sloth_pet(1,double,m s-1,node)"] == "0.0"
    assert by_type(real, "CFE")["variables_names_map"][PET] == "sloth_pet"
    assert "dropped NoahOWP" in result.report


def test_fill_for_an_input_with_a_source_is_refused(snow_run, base):
    with pytest.raises(PluginError, match="already comes from"):
        run_chain(snow_run, base, fill_zero=["ice_fraction_schaake:m"])


def test_fill_needs_sloth(snow_run, base):
    data = json.loads(base.read_text())
    modules_of(data).pop(0)
    base.write_text(json.dumps(data))
    with pytest.raises(PluginError, match="SLOTH"):
        run_chain(snow_run, base, drop=["noah"], fill_zero=[f"{PET}:m/s"])


def test_feed_and_drop_must_name_one_module(snow_run, base):
    with pytest.raises(PluginError, match="--feed topmodel: no module.*SLOTH, NoahOWP, CFE"):
        run_chain(snow_run, base, feed="topmodel")
    with pytest.raises(PluginError, match="removes the --feed"):
        run_chain(snow_run, base, drop=["CFE"])
    with pytest.raises(PluginError, match="--drop lasam"):
        run_chain(snow_run, base, drop=["lasam"])


def test_per_catchment_base_is_refused(snow_run, base):
    data = json.loads(base.read_text())
    data["catchments"] = {"cat-1": data["global"]}
    base.write_text(json.dumps(data))
    with pytest.raises(PluginError, match="'catchments' block"):
        run_chain(snow_run, base)


def test_base_without_a_single_bmi_multi_is_refused(snow_run, base):
    data = json.loads(base.read_text())
    data["global"]["formulations"] = [modules_of(data)[2]]
    base.write_text(json.dumps(data))
    with pytest.raises(PluginError, match="bmi_multi"):
        run_chain(snow_run, base)


def test_provides_must_be_a_plugin_output(snow_run, base):
    with pytest.raises(PluginError, match="SWE_mm"):
        run_chain(snow_run, base, provides={PRECIP: "SWE_mm"})


def test_provides_must_be_an_input_of_the_base(snow_run, base):
    with pytest.raises(PluginError, match="maps no such input"):
        run_chain(snow_run, base, provides={"land_surface_air__temperature": "SWIT"})


def test_base_root_cannot_be_found(snow_run, base, tmp_path):
    moved = tmp_path / "elsewhere" / "realization.json"
    moved.parent.mkdir()
    moved.write_text(base.read_text())
    with pytest.raises(PluginError, match="--base-root"):
        run_chain(snow_run, moved)
    result = run_chain(snow_run, moved, base_root=base.parent.parent)
    cfe = by_type(json.loads(result.realization.read_text()), "CFE")
    assert cfe["init_config"].startswith(str(base.parent.parent))
    with pytest.raises(PluginError, match="--base-root"):
        run_chain(snow_run, moved, base_root=tmp_path)


@pytest.mark.parametrize("source, message", [
    ("troute_snow_cfe.yaml", "is the file chaining writes"),
    ("bad.yaml", "not readable YAML"),
    ("missing.yaml", "t-route config not found"),
])
def test_refused_routing_source_keeps_existing_config(snow_run, base, source, message):
    """A t-route config already in the run folder is kept, and is refused as the source."""
    (snow_run.folder / "bad.yaml").write_text("a: [unclosed\n")
    existing = snow_run.folder / "troute_snow_cfe.yaml"
    existing.write_text("a: 1\n")
    with pytest.raises(PluginError, match=message):
        run_chain(snow_run, base, drop=["noah"], fill_zero=[f"{PET}=sloth_pet:m s-1"],
                  routing=snow_run.folder / source)
    assert existing.read_text() == "a: 1\n"


def test_plugin_without_chain_section(snow_run, base):
    plugin = snow_plugin()
    plugin.file.chain = None
    with pytest.raises(PluginError, match="no 'chain' section"):
        chain(snow_run, ChainSource.from_plugin(plugin), base, "cfe")


def test_reference_ueb_cfe_realization_shape(snow_run, base):
    """The shape a hand-wired UEB -> CFE realization has (SLOTH feeding PET), made generically."""
    result = run_chain(snow_run, base, drop=["noah"], fill_zero=[f"{PET}=sloth_pet:m s-1"])
    cfe = by_type(json.loads(result.realization.read_text()), "CFE")
    assert cfe["variables_names_map"] == {
        PRECIP: "SWIT", PET: "sloth_pet", "ice_fraction_schaake": "sloth_ice_fraction_schaake",
        "soil_moisture_profile": "sloth_soil_moisture_profile"}


# ------------------------------------------------------------------ the user's mapping
LASAM_MAP = {"precipitation_rate": "precip_rate", "potential_evapotranspiration_rate": "EVAPOTRANS"}


@pytest.fixture
def lasam_base(base):
    """The base with LASAM (type CASAM) in place of CFE."""
    root = base.parent.parent
    for cat in CATS:
        f = root / "config" / "cat_config" / "CASAM" / f"{cat}.input"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x=1\n")
    path = base.parent / "realization_lasam.json"
    data = ngiab_base()
    modules_of(data)[2] = _mod("bmi_c++", "CASAM", main_output_variable="total_discharge",
                               init_config="./config/cat_config/CASAM/{{id}}.input",
                               library_file="/dmod/shared_libs/liblasambmi.so",
                               variables_names_map=dict(LASAM_MAP))
    path.write_text(json.dumps(data))
    return path


def feed_map(result, mtype="CFE"):
    return by_type(json.loads(result.realization.read_text()), mtype)["variables_names_map"]


def test_parse_mapping():
    assert parse_mapping(["precip=SWIT", " a = b=c "]) == {"precip": "SWIT", "a": "b=c"}
    assert parse_mapping([]) == {}


@pytest.mark.parametrize("specs", [["a"], ["=b"], ["a="], ["a=b", "a=c"]])
def test_parse_mapping_rejects(specs):
    with pytest.raises(ValueError, match="--map 'a|--map '=b"):
        parse_mapping(specs)


def test_mapping_reaches_lasam(snow_run, lasam_base):
    result = run_chain(snow_run, lasam_base, feed="lasam", mapping={"precipitation_rate": "SWIT"})
    assert feed_map(result, "CASAM") == {**LASAM_MAP, "precipitation_rate": "SWIT"}
    assert any(line.startswith("CASAM precipitation_rate: precip_rate (") and
               line.endswith("-> SWIT (snow)") for line in result.report)


def test_mapping_replaces_provides(snow_run, base):
    result = run_chain(snow_run, base, provides={PRECIP: "SWIT"}, mapping={PET: "SWE"})
    assert feed_map(result)[PET] == "SWE"
    assert feed_map(result)[PRECIP] == "QINSUR"          # chain.provides is not merged in


def test_mapping_without_provides(snow_run, base):
    result = run_chain(snow_run, base, source=UNPLUGGED, mapping={PRECIP: "SWIT"})
    assert feed_map(result)[PRECIP] == "SWIT"
    for mapping in (None, {}):
        with pytest.raises(PluginError, match="--map INPUT=OUTPUT") as e:
            run_chain(snow_run, base, source=UNPLUGGED, mapping=mapping)
        for name in (PRECIP, PET, "SWIT", "SWE"):        # what there is to choose from
            assert name in str(e.value)


def test_unknown_input_is_refused(snow_run, lasam_base):
    with pytest.raises(PluginError, match="maps no such input") as e:
        run_chain(snow_run, lasam_base, feed="lasam", mapping={"precipitaton_rate": "SWIT"})
    assert "precipitation_rate" in str(e.value)
    assert not list(snow_run.folder.glob("realization_snow_*"))


def test_unmapped_input_error_shows_the_entry_to_add(snow_run, lasam_base):
    edit_json(lasam_base,
              lambda d: by_type(d, "CASAM")["variables_names_map"].pop("precipitation_rate"))
    mapping = {"precipitation_rate": "SWIT"}
    with pytest.raises(PluginError, match="valid but unmapped") as e:
        run_chain(snow_run, lasam_base, feed="lasam", mapping=mapping)
    assert '"precipitation_rate": "precipitation_rate"' in str(e.value)
    edit_json(lasam_base, lambda d: by_type(d, "CASAM")["variables_names_map"].update(
        precipitation_rate="precipitation_rate"))
    result = run_chain(snow_run, lasam_base, feed="lasam", mapping=mapping)
    assert feed_map(result, "CASAM")["precipitation_rate"] == "SWIT"


def test_provides_input_mapped_only_by_another_module_is_refused(snow_run, lasam_base):
    # Noah maps PRECIP, LASAM does not: adding it to LASAM would leave its real input unchained.
    edit_json(lasam_base, lambda d: by_type(d, "NoahOWP")["variables_names_map"].update(
        {PRECIP: "precip_rate"}))
    with pytest.raises(PluginError, match="maps no such input") as e:
        run_chain(snow_run, lasam_base, feed="lasam")
    assert "--map" in str(e.value)


def test_unlisted_mapped_output_warns(snow_run, base):
    with pytest.warns(PluginWarning, match="could not verify") as caught:
        result = chain(snow_run, UNPLUGGED, base, "cfe", mapping={PRECIP: "MELT"})
    text = next(str(w.message) for w in caught if "could not verify" in str(w.message))
    assert "MELT" in text and "another model" in text and "output_variables" in text
    assert f"warning: {text}" in result.report
    assert feed_map(result)[PRECIP] == "MELT"


def test_unlisted_mapped_output_warns_with_a_readable_forcing(snow_run, lasam_base):
    # The mapped output is the source's to provide, so it is not also "without a source".
    write_forcing(snow_run, [PRECIP])
    result = run_chain(snow_run, lasam_base, feed="lasam", source=UNPLUGGED, drop=["noah"],
                       mapping={"precipitation_rate": "MELT"},
                       fill_zero=["potential_evapotranspiration_rate:mm/h"])
    assert len([line for line in result.report if "MELT" in line and "warning" in line]) == 1


def test_renamed_output_uses_its_alias(snow_run, base):
    write_forcing(snow_run, [PRECIP, "precip_rate", "TMP_2maboveground"])
    edit_json(snow_run.realization,
              lambda d: modules_of(d)[0]["params"]["variables_names_map"].update(SWIT="snow_out"))
    result = run_chain(snow_run, base, mapping={PRECIP: "SWIT"})
    assert feed_map(result)[PRECIP] == "snow_out"
    assert f"CFE {PRECIP}: QINSUR (NoahOWP) -> snow_out (snow's SWIT)" in result.report
    assert not any("snow_out: not a declared output" in line or "could not verify" in line
                   for line in result.report)


@pytest.mark.parametrize("given", ["mapping", "provides"])
def test_output_of_a_base_module_is_refused(snow_run, base, given):
    edit_json(snow_run.realization,
              lambda d: modules_of(d)[0]["params"]["output_variables"].append("QINSUR"))
    with pytest.raises(PluginError, match="QINSUR.*NoahOWP"):
        run_chain(snow_run, base, **{given: {PRECIP: "QINSUR"}})
    result = run_chain(snow_run, base, drop=["noah"], **{given: {PRECIP: "QINSUR"}})
    assert feed_map(result)[PRECIP] == "QINSUR"         # Noah is gone, so it is the source's


def test_renamed_base_output_does_not_clash(snow_run, base):
    edit_json(snow_run.realization,
              lambda d: modules_of(d)[0]["params"]["output_variables"].append("QINSUR"))
    edit_json(base, lambda d: by_type(d, "NoahOWP")["variables_names_map"].update(QINSUR="noah_q"))
    assert feed_map(run_chain(snow_run, base, mapping={PRECIP: "QINSUR"}))[PRECIP] == "QINSUR"
    edit_json(base, lambda d: by_type(d, "NoahOWP")["variables_names_map"].update(QINSUR="SWIT"))
    with pytest.raises(PluginError, match="SWIT.*NoahOWP"):
        run_chain(snow_run, base, mapping={PRECIP: "SWIT"})


def test_output_that_is_a_forcing_variable_is_refused(snow_run, base):
    write_forcing(snow_run, [PRECIP, "precip_rate", "TMP_2maboveground", "SWIT"])
    with pytest.raises(PluginError, match="SWIT.*forcing"):
        run_chain(snow_run, base, mapping={PRECIP: "SWIT"})


# ------------------------------------------------------------------ chain_run: any working realization
@pytest.fixture
def bare_model(tmp_path):
    """A model run its user made by hand: one module, no ngen-run.json, no plugin installed."""
    folder = tmp_path / "melt"
    for cat in CATS:
        f = folder / "config" / f"{cat}.ini"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x=1\n")
    (folder / "lib").mkdir()
    (folder / "lib" / "libmelt.so").write_text("")
    make_gpkg(folder / "hf.gpkg")
    (folder / "forcings.nc").write_text("")
    module = {"name": "bmi_c++", "params": {
        "model_type_name": "Melt Model", "library_file": "./lib/libmelt.so",
        "init_config": "./config/{{id}}.ini", "main_output_variable": "SWIT",
        "uses_forcing_file": False}}
    path = folder / "realization.json"
    path.write_text(json.dumps({
        "global": {"formulations": [module],
                   "forcing": {"path": "./forcings.nc", "provider": "NetCDF"}},
        "time": snow_realization()["time"]}))
    return path


def run_chain_run(source, base, feed="cfe", **kw):
    from ngen_bmi import plugins
    kw.setdefault("mapping", {PRECIP: "SWIT"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return plugins.chain_run(source, base, feed, **kw)


def run_bare(path, base, feed="cfe", **kw):
    return run_chain_run(path, base, feed, **{"gpkg": path.parent / "hf.gpkg", "ids": CATS, **kw})


def melt_params(data):
    return data["global"]["formulations"][0]["params"]


def test_chain_run_bare_realization(bare_model, base):
    before = bare_model.read_bytes()
    result = run_bare(bare_model, base)
    folder = bare_model.parent
    assert result.realization == folder / "realization_melt_model_cfe.json"
    assert (folder / "chain-report_melt_model_cfe.txt").read_text().splitlines() == result.report
    assert not (folder / "ngen-run.json").exists() and not (folder / REPORT_FILE).exists()
    assert bare_model.read_bytes() == before
    run = RunSpec.load(folder / "ngen-run_melt_model_cfe.json")
    assert run == result.run and run.realization == result.realization
    assert run.folder == folder and run.catchments == CATS
    assert run.catchment_data == (folder / "hf.gpkg").resolve()
    real = json.loads(result.realization.read_text())
    assert [m["params"]["model_type_name"] for m in modules_of(real)] == \
        ["SLOTH", "NoahOWP", "Melt Model", "CFE"]
    assert modules_of(real)[2]["name"] == "bmi_c++"
    assert feed_map(result)[PRECIP] == "SWIT"


def test_chain_run_two_targets_side_by_side(bare_model, base, lasam_base):
    cfe = run_bare(bare_model, base)
    before = cfe.realization.read_bytes()
    lasam = run_bare(bare_model, lasam_base, "lasam", mapping={"precipitation_rate": "SWIT"})
    assert lasam.realization.name == "realization_melt_model_lasam.json"
    assert cfe.realization.read_bytes() == before
    for feed in ("cfe", "lasam"):
        for name in (f"realization_melt_model_{feed}.json", f"ngen-run_melt_model_{feed}.json",
                     f"chain-report_melt_model_{feed}.txt", f"troute_melt_model_{feed}.yaml"):
            assert (bare_model.parent / name).is_file(), name


def test_chain_run_repeat_uses_the_new_catchments(bare_model, base):
    run_bare(bare_model, base)
    assert run_bare(bare_model, base, ids=["cat-2"]).run.catchments == ["cat-2"]


@pytest.fixture
def snow_files(snow_run):
    """The snow run with a library and a forcing file that exist."""
    (snow_run.folder / "forcings_snow.nc").write_text("")
    library = snow_run.folder / "libsnow.so"
    library.write_text("")
    edit_json(snow_run.realization,
              lambda d: modules_of(d)[0]["params"].update(library_file=str(library)))
    return snow_run


@pytest.fixture
def chainable_fake(fake_repo, installed_fake, prepared_fake, tmp_path):
    """A run folder prepared by the fake plugin, whose plugin file has a ``chain`` section."""
    from ngen_bmi import plugins
    from test_plugin_install import edit_plugin_file
    edit_plugin_file(fake_repo, chain={"provides": {PRECIP: "q_out"}})
    plugins.install(fake_repo, prefix=tmp_path / "prefix")
    return prepared_fake


@pytest.mark.parametrize("as_file", [False, True])
def test_chain_run_run_folder_uses_plugin_provides(chainable_fake, base, as_file):
    run_file = chainable_fake.folder / "ngen-run.json"
    before = run_file.read_bytes(), chainable_fake.realization.read_bytes()
    result = run_chain_run(run_file if as_file else chainable_fake.folder, base, mapping=None)
    assert result.realization.name == "realization_fake_cfe.json"      # the plugin's name
    assert feed_map(result)[PRECIP] == "q_out"
    assert (run_file.read_bytes(), chainable_fake.realization.read_bytes()) == before
    assert result.run.catchments == CATS


def test_chain_run_python_module(bare_model, base):
    def to_python(data):
        form = data["global"]["formulations"][0]
        form["name"] = "bmi_python"
        del form["params"]["library_file"]
        form["params"]["python_type"] = "melt.MeltBmi"
    edit_json(bare_model, to_python)
    result = run_bare(bare_model, base)
    module = modules_of(json.loads(result.realization.read_text()))[2]
    assert module["name"] == "bmi_python" and module["params"]["python_type"] == "melt.MeltBmi"


def test_chain_run_bare_needs_gpkg(bare_model, base):
    with pytest.raises(PluginError, match="--gpkg"):
        run_bare(bare_model, base, gpkg=None)


@pytest.mark.parametrize("option", ["gpkg", "ids", "root"])
def test_chain_run_run_folder_refuses_realization_options(snow_run, base, option):
    value = {"gpkg": base.parent / "hf.gpkg", "ids": CATS, "root": snow_run.folder}[option]
    for source in (snow_run.folder, snow_run.folder / "ngen-run.json"):
        with pytest.raises(PluginError, match=f"--{option}"):
            run_chain_run(source, base, **{option: value})


def test_chain_run_wrong_root(bare_model, base):
    folder = bare_model.parent
    moved = folder / "setup" / "realization.json"
    moved.parent.mkdir()
    bare_model.rename(moved)
    with pytest.raises(PluginError, match="--root") as e:
        run_bare(moved, base, gpkg=folder / "hf.gpkg")
    assert str(moved.parent / "config" / "cat-1.ini") in str(e.value)
    result = run_bare(moved, base, gpkg=folder / "hf.gpkg", root=folder)
    assert result.realization.parent == folder and result.run.folder == folder
    assert sorted(p.name for p in moved.parent.iterdir()) == ["realization.json"]


def test_chain_run_checks_the_config_of_every_catchment(bare_model, base):
    (bare_model.parent / "config" / "cat-2.ini").unlink()
    with pytest.raises(PluginError, match="cat-2.ini"):
        run_bare(bare_model, base)
    run_bare(bare_model, base, ids=["cat-1"])


def test_chain_run_missing_library(bare_model, base):
    lib = bare_model.parent / "lib" / "libmelt.so"
    lib.unlink()
    with pytest.raises(PluginError, match="libmelt.so.*--root"):
        run_bare(bare_model, base)
    lib.with_suffix(".dylib").write_text("")            # ngen tries the other extension itself
    run_bare(bare_model, base)
    edit_json(bare_model, lambda d: melt_params(d).update(library_file="./lib/libmelt"))
    run_bare(bare_model, base)
    lib.with_suffix(".dylib").unlink()
    lib.write_text("")
    run_bare(bare_model, base)


def test_chain_run_accepts_a_library_found_by_name(bare_model, base, tmp_path, monkeypatch):
    """A library path from another environment works where Project finds the local build."""
    (tmp_path / "libs").mkdir()
    (bare_model.parent / "lib" / "libmelt.so").rename(tmp_path / "libs" / "libmelt.so")
    edit_json(bare_model, lambda d: melt_params(d).update(library_file="/dmod/lib/libmelt.so"))
    with pytest.raises(PluginError, match="/dmod/lib/libmelt.so"):
        run_bare(bare_model, base)
    monkeypatch.setenv("NGEN_BMI_LIBRARY_PATH", str(tmp_path / "libs"))
    run_bare(bare_model, base)


def test_chain_run_chained_source_names_the_model_only_file(snow_files, base):
    """Prepare tools name that file as they like (UEB's is realization_ueb.json)."""
    alone = snow_files.realization.with_name("realization_snow.json")
    snow_files.realization.rename(alone)
    edit_json(snow_files.folder / "ngen-run.json", lambda d: d.update(realization=alone.name))
    run_chain(RunSpec.load(snow_files.folder), base)
    with pytest.raises(PluginError, match="model-only realization") as e:
        run_chain_run(snow_files.folder, base)
    # Following the hint must give the same run: the hydrofabric and the catchment subset too.
    assert f"--from {alone} --gpkg {snow_files.catchment_data} --ids cat-1,cat-2" in str(e.value)


def test_chain_run_missing_forcing(bare_model, base):
    (bare_model.parent / "forcings.nc").unlink()
    with pytest.raises(PluginError, match="forcings.nc.*--root"):
        run_bare(bare_model, base)
    edit_json(bare_model, lambda d: d["global"].update(forcing={"provider": "NullForcingProvider"}))
    run_bare(bare_model, base)                           # nothing to look for


def test_chain_run_refuses_chained_source(snow_files, base):
    run_chain(snow_files, base)                            # as prepare --base --feed does
    with pytest.raises(PluginError, match="model-only realization") as e:
        run_chain_run(snow_files.folder, base)
    assert str(snow_files.folder / "realization.json") in str(e.value)
    result = run_chain_run(snow_files.folder / "realization.json", base,
                           gpkg=snow_files.catchment_data, ids=CATS)
    assert feed_map(result)[PRECIP] == "SWIT"


def test_chain_run_reports_a_realization_the_run_folder_also_uses(snow_files, base):
    run_chain(snow_files, base)                            # ngen-run.json -> realization_snow_cfe.json
    options = dict(gpkg=snow_files.catchment_data, ids=CATS)
    result = run_chain_run(snow_files.folder / "realization.json", base, **options)
    assert any("ngen-run.json" in line and "also uses" in line for line in result.report)
    other = run_chain_run(snow_files.folder / "realization.json", base, "noah",
                          mapping={"PRCPNONC": "SWIT"}, **options)
    assert not any("also uses" in line for line in other.report)


def test_chain_run_refuses_several_modules_and_catchments(bare_model, snow_run, base):
    edit_json(snow_run.realization, lambda d: modules_of(d).insert(
        0, _mod("bmi_c++", "SLOTH", init_config="/dev/null", main_output_variable="z")))
    with pytest.raises(PluginError, match="SLOTH, SNOW"):
        run_chain_run(snow_run.folder, base)
    edit_json(bare_model, lambda d: d.update(catchments={"cat-1": d["global"]}))
    with pytest.raises(PluginError, match="'catchments' block"):
        run_bare(bare_model, base)


def test_chain_run_never_overwrites_its_inputs(bare_model, base):
    taken = bare_model.parent / "realization_melt_model_cfe.json"
    bare_model.rename(taken)
    before = taken.read_bytes()
    with pytest.raises(PluginError, match="is the file chaining writes"):
        run_bare(taken, base)
    assert taken.read_bytes() == before
    taken.rename(bare_model)
    taken.write_text(base.read_text())                  # the base under that name
    with pytest.raises(PluginError, match="is the file chaining writes"):
        run_bare(bare_model, taken, base_root=base.parent.parent)
    assert taken.read_text() == base.read_text()


# ------------------------------------------------------------------ through prepare / CLI
def test_prepare_chains_the_fake_plugin(installed_fake, fake_repo, hf_gpkg, base, tmp_path,
                                        monkeypatch):
    from ngen_bmi import plugins
    from test_plugin_install import edit_plugin_file
    edit_plugin_file(fake_repo, chain={"provides": {PRECIP: "q_out"}})
    plugins.install(fake_repo, prefix=tmp_path / "prefix")
    forcing = tmp_path / "data" / "forcing.nc"
    forcing.write_text("")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = plugins.prepare("fake", gpkg=hf_gpkg, forcing=forcing, start="2010-12-01 00:00:00",
                              end="2010-12-02 00:00:00", out=tmp_path / "run", ids=CATS,
                              base=base, feed="cfe", drop=["noah"], fill_zero=[f"{PET}:m/s"])
    real = json.loads(run.realization.read_text())
    assert run.realization.name == "realization_fake_cfe.json"
    assert [m["params"]["model_type_name"] for m in modules_of(real)] == ["SLOTH", "FAKE", "CFE"]
    assert by_type(real, "CFE")["variables_names_map"][PRECIP] == "q_out"
    assert run.catchment_data == hf_gpkg.resolve()


def test_prepare_refuses_chain_options_without_base(installed_fake, hf_gpkg, tmp_path):
    from ngen_bmi import plugins
    with pytest.raises(PluginError, match="for chaining"):
        plugins.prepare("fake", gpkg=hf_gpkg, forcing=hf_gpkg, start="s", end="e",
                        out=tmp_path / "run", drop=["noah"])
    with pytest.raises(PluginError, match="no 'chain' section"):
        plugins.prepare("fake", gpkg=hf_gpkg, forcing=hf_gpkg, start="s", end="e",
                        out=tmp_path / "run", base="b.json", feed="cfe")


@pytest.mark.parametrize("options, message", [
    ({"mapping": {"precip_typo": "q_out"}}, "CFE maps no such input: 'precip_typo'"),
    ({"mapping": None}, "'provided_typo' .it comes from fake's chain.provides"),
    ({"mapping": {PRECIP: "q_out"}, "feed": "lasam"}, "--feed"),
    ({"mapping": {PRECIP: "q_out"}, "drop": ["topmodel"]}, "--drop"),
])
def test_prepare_checks_the_base_before_the_prepare_command(
        installed_fake, fake_repo, hf_gpkg, base, tmp_path, options, message):
    from ngen_bmi import plugins
    from test_plugin_install import edit_plugin_file
    edit_plugin_file(fake_repo, chain={"provides": {"provided_typo": "q_out"}})
    plugins.install(fake_repo, prefix=tmp_path / "prefix")
    forcing = tmp_path / "forcing.nc"
    forcing.write_text("")
    with pytest.raises(PluginError, match=message):
        plugins.prepare("fake", gpkg=hf_gpkg, forcing=forcing, start="2010-12-01 00:00:00",
                        end="2010-12-02 00:00:00", out=tmp_path / "run", ids=CATS,
                        **{"base": base, "feed": "cfe", **options})
    assert not (tmp_path / "run").exists()              # the prepare command has not run


def test_cli_feed_needs_base(capsys):
    assert main(["plugin", "prepare", "x", "--gpkg", "g", "--forcing", "f", "--start", "s",
                 "--end", "e", "--out", "o", "--feed", "cfe"]) == 1
    assert "chaining needs both a base realization (--base)" in capsys.readouterr().err
    assert main(["plugin", "prepare", "x", "--gpkg", "g", "--forcing", "f", "--start", "s",
                 "--end", "e", "--out", "o", "--drop-params", "cfe"]) == 1
    assert "--drop-params are for chaining" in capsys.readouterr().err


def test_cli_chain(bare_model, base, capsys):
    folder = bare_model.parent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["plugin", "chain", "--from", str(bare_model), "--gpkg", str(folder / "hf.gpkg"),
                     "--ids", "cat-1,cat-2", "--base", str(base), "--feed", "cfe",
                     "--map", f"{PRECIP}=MELT", "--drop", "noah",
                     "--fill-zero", f"{PET}:m/s"]) == 0
    out = capsys.readouterr().out
    report = (folder / "chain-report_melt_model_cfe.txt").read_text().splitlines()
    assert all(line in out for line in report)
    assert "could not verify that melt_model has an output MELT" in out
    assert "dropped NoahOWP" in out
    assert f"ngen-bmi plugin run {folder / 'ngen-run_melt_model_cfe.json'}" in out


def test_cli_chain_passes_every_option(bare_model, base, tmp_path, capsys):
    folder = bare_model.parent
    (folder / "setup").mkdir()
    moved = folder / "setup" / "realization.json"
    bare_model.rename(moved)
    moved_base = tmp_path / "elsewhere" / "realization.json"
    moved_base.parent.mkdir()
    moved_base.write_text(base.read_text())
    edit_json(moved_base, lambda d: by_type(d, "CFE").update(model_params={"b": 7.0}))
    other = tmp_path / "other.yaml"
    other.write_text("a: 1\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["plugin", "chain", "--from", str(moved), "--gpkg", str(folder / "hf.gpkg"),
                     "--ids", *CATS, "--root", str(folder), "--base", str(moved_base),
                     "--base-root", str(base.parent.parent), "--feed", "cfe",
                     "--map", f"{PRECIP}=SWIT", "--routing", str(other),
                     "--drop-params", "cfe"]) == 0
    out = capsys.readouterr().out
    assert f"from {other}" in out and "the base's model_params removed (b)" in out


def test_cli_chain_bad_map(bare_model, base, capsys):
    assert main(["plugin", "chain", "--from", str(bare_model), "--gpkg", "x.gpkg",
                 "--base", str(base), "--feed", "cfe", "--map", "precip"]) == 1
    assert "--map 'precip': expected INPUT=OUTPUT" in capsys.readouterr().err


def test_prepare_with_map_needs_no_chain_section(installed_fake, hf_gpkg, base, tmp_path):
    from ngen_bmi import plugins
    forcing = tmp_path / "data" / "forcing.nc"
    forcing.write_text("")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = plugins.prepare("fake", gpkg=hf_gpkg, forcing=forcing, start="2010-12-01 00:00:00",
                              end="2010-12-02 00:00:00", out=tmp_path / "run", ids=CATS,
                              base=base, feed="cfe", mapping={PRECIP: "q_out"})
    assert run.realization.name == "realization_fake_cfe.json"
    assert by_type(json.loads(run.realization.read_text()),
                   "CFE")["variables_names_map"][PRECIP] == "q_out"
    assert json.loads((run.folder / "ngen-run.json").read_text())["realization"] == \
        run.realization.name
    assert (run.folder / REPORT_FILE).is_file()


def test_cli_prepare_passes_the_map(installed_fake, hf_gpkg, base, tmp_path, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["plugin", "prepare", "fake", "--gpkg", str(hf_gpkg), "--forcing",
                     str(hf_gpkg), "--start", "2010-12-01 00:00:00", "--end",
                     "2010-12-02 00:00:00", "--out", str(tmp_path / "run"), "--ids", *CATS,
                     "--base", str(base), "--feed", "cfe", "--map", f"{PRECIP}=q_out"]) == 0
    assert f"CFE {PRECIP}: QINSUR (NoahOWP) -> q_out (fake)" in capsys.readouterr().out


def test_cli_map_needs_base(capsys):
    assert main(["plugin", "prepare", "x", "--gpkg", "g", "--forcing", "f", "--start", "s",
                 "--end", "e", "--out", "o", "--map", "a=b"]) == 1
    err = capsys.readouterr().err
    assert "--map" in err and "for chaining" in err


# ------------------------------------------------------------------ unit problems after a run
UNIT_WARNING = 'Unit conversion unsuccessful - Returning unconverted value! ("m/hr to K")'


@pytest.fixture
def ran(prepared_fake, tmp_path, monkeypatch):
    """``plugin run`` on the prepared folder with ngen's log given: returns the exit status."""
    from ngen_bmi.project import Project
    from ngen_bmi.runner import RunResult, ngen_info

    def go(log, info, *options):
        folder = tmp_path / "ran"
        folder.mkdir()
        (folder / "ngen.log").write_text(log)
        monkeypatch.setattr(Project, "run", lambda self, run_dir, ngen=None: RunResult(folder))
        monkeypatch.setenv("FAKE_NGEN_INFO", f"  NGEN_WITH_NETCDF: ON\n  NGEN_QUIET: {info}")
        ngen_info.cache_clear()
        return main(["plugin", "run", str(prepared_fake.folder), *options])
    return go


def test_cli_run_prints_unit_warnings(ran, capsys):
    capsys.readouterr()
    assert ran(f"WARNING: WARN: {UNIT_WARNING}\n" * 3, info="OFF") == 0
    out, err = capsys.readouterr()
    assert err.count("m/hr to K") == 1 and "unconverted values" in err
    assert "Ran ngen in" in out and "does not report" not in err


def test_cli_run_routine_unit_warnings_are_only_a_note(ran, capsys):
    """Every run that lists output_variables logs these; they must not hide a real problem."""
    capsys.readouterr()
    routine = UNIT_WARNING.replace("m/hr to K", "Unable to convert m hr-1 to 1")
    assert ran(f"WARN: {routine}\nWARN: {UNIT_WARNING}\n", "OFF") == 0
    warning, _, note = capsys.readouterr().err.partition("NOTE:")
    assert "m/hr to K" in warning and "hr-1 to 1" not in warning
    assert "hr-1 to 1" in note and "m/hr to K" not in note
    assert "output_variables" in note


def test_cli_run_clean_log_says_nothing(ran, capsys):
    capsys.readouterr()
    assert ran("all good\n", info="OFF") == 0
    assert "nit" not in capsys.readouterr().err


def test_cli_run_quiet_ngen(ran, capsys):
    assert ran("all good\n", info="ON") == 0
    err = capsys.readouterr().err
    assert "NGEN_QUIET" in err and "does not report unit problems" in err


def test_cli_run_asks_the_ngen_it_ran(ran, fake_ngen, monkeypatch, capsys):
    """--ngen is the binary asked; one that cannot be asked does not fail a finished run."""
    other = fake_ngen.with_name("other-ngen")
    other.write_text("#!/bin/sh\nexit 0\n")              # --info prints no flags
    other.chmod(0o755)
    assert ran("all good\n", "OFF", "--ngen", str(other)) == 0
    assert str(other) in capsys.readouterr().err


# ------------------------------------------------------------------ checks
def test_check_reports_other_modules_init_config(installed_fake, prepared_fake):
    from ngen_bmi.plugins import check
    real = json.loads(prepared_fake.realization.read_text())
    fake = real["global"]["formulations"][0]
    real["global"]["formulations"] = [{"name": "bmi_multi", "params": {
        "model_type_name": "bmi_multi", "main_output_variable": "q_out", "init_config": "",
        "modules": [
            {"name": "bmi_c++", "params": {"model_type_name": "SLOTH", "init_config": "/dev/null"}},
            fake,
            {"name": "bmi_c", "params": {"model_type_name": "CFE",
                                         "init_config": "config/cfe_{{id}}.ini"}}]}}]
    prepared_fake.realization.write_text(json.dumps(real))
    problems = check(installed_fake, prepared_fake)
    assert any("init_config not found" in p and "cfe_cat-1.ini" in p for p in problems)
    assert not any("/dev/null" in p for p in problems)
