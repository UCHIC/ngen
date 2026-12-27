"""Chaining a plugin into a base realization (``ngen_bmi.plugins.chain``), without ngen."""

import json
import warnings
from types import SimpleNamespace

import pytest
from pydantic.v1 import ValidationError

from conftest import make_gpkg
from ngen_bmi.plugins import PluginError, PluginWarning, RunSpec
from ngen_bmi.plugins.chain import REPORT_FILE, Fill, chain, parse_fill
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


def run_chain(run, base, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # Project not loadable without bmi_setup
        return chain(run, snow_plugin(kw.pop("provides", None)), base, kw.pop("feed", "cfe"), **kw)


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


def test_unreadable_forcing_gives_warnings_not_errors(snow_run, base):
    # No forcing file: inputs that may be forcing variables cannot be told apart.
    with pytest.warns(PluginWarning, match="forcing was not read"):
        result = chain(snow_run, snow_plugin(), base, "cfe", drop=["noah"])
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


def test_failed_validation_leaves_the_run_folder_as_it_was(snow_run, base, monkeypatch):
    import sys
    import types
    fake = types.ModuleType("ngen_bmi.project")

    class Project:
        @classmethod
        def from_run(cls, run):
            raise ValueError("bad realization")

    fake.Project = Project
    monkeypatch.setitem(sys.modules, "ngen_bmi.project", fake)
    before = sorted(p.name for p in snow_run.folder.iterdir())
    with pytest.raises(ValueError, match="bad realization"):
        run_chain(snow_run, base)
    assert sorted(p.name for p in snow_run.folder.iterdir()) == before
    assert json.loads((snow_run.folder / "ngen-run.json").read_text())["realization"] == \
        "realization.json"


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
        chain(snow_run, plugin, base, "cfe")


def test_reference_ueb_cfe_realization_shape(snow_run, base):
    """The shape a hand-wired UEB -> CFE realization has (SLOTH feeding PET), made generically."""
    result = run_chain(snow_run, base, drop=["noah"], fill_zero=[f"{PET}=sloth_pet:m s-1"])
    cfe = by_type(json.loads(result.realization.read_text()), "CFE")
    assert cfe["variables_names_map"] == {
        PRECIP: "SWIT", PET: "sloth_pet", "ice_fraction_schaake": "sloth_ice_fraction_schaake",
        "soil_moisture_profile": "sloth_soil_moisture_profile"}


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


def test_cli_feed_needs_base(capsys):
    assert main(["plugin", "prepare", "x", "--gpkg", "g", "--forcing", "f", "--start", "s",
                 "--end", "e", "--out", "o", "--feed", "cfe"]) == 1
    assert "chaining needs both a base realization (--base)" in capsys.readouterr().err
    assert main(["plugin", "prepare", "x", "--gpkg", "g", "--forcing", "f", "--start", "s",
                 "--end", "e", "--out", "o", "--drop-params", "cfe"]) == 1
    assert "--drop-params are for chaining" in capsys.readouterr().err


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
