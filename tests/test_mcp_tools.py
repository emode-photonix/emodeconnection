"""The remaining plan 8.1 tools, the confirmation gate, large results and --schemas."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mcp")

from test_mcp import FakeEMode, _reset_fake, call, session  # noqa: F401

from emode import (
    ConvergenceResult,
    Objective,
    OptimizationResult,
    Parameter,
    PlotImage,
)
from emode.mcp import main
from emode.mcp.server import create_server
from emode.types import ArgumentError, EModeError

OPEN = ("emode_open", {})


def run(tool: str, args: dict[str, Any], **server_kw: Any) -> Any:
    """Open a session, call one tool, return its result."""
    return session(OPEN, (tool, args), **server_kw)[1]


def last_call(name: str) -> dict[str, Any]:
    return [c for c in FakeEMode.instances[0].calls if c[0] == name][-1][1]


# settings, shape, material


def test_settings_applies_and_reports_what_it_set() -> None:
    result = run("emode_settings", {"settings": {"wavelength": 1310, "num_modes": 3}})
    assert not result.is_error
    assert last_call("settings") == {"wavelength": 1310, "num_modes": 3}
    assert result.structured_content["data"] == {"wavelength": 1310, "num_modes": 3}


def test_settings_rejects_an_unknown_name() -> None:
    assert run("emode_settings", {"settings": {"wavelenth": 1}}).is_error


def test_shape_draws_one_shape() -> None:
    result = run(
        "emode_shape",
        {"shape": {"name": "core", "material": "Si", "width": 500, "height": 220}},
    )
    assert not result.is_error
    assert last_call("shape") == {
        "name": "core",
        "material": "Si",
        "width": 500,
        "height": 220,
    }


def test_material_add_passes_the_equation() -> None:
    result = run(
        "emode_material",
        {
            "action": "add",
            "name": "glass",
            "refractive_index_equation": "1.45+0.001*x",
            "loss": 2,
        },
    )
    assert not result.is_error
    assert last_call("add_material") == {
        "name": "glass",
        "refractive_index_equation": "1.45+0.001*x",
        "loss": 2,
    }


def test_material_add_needs_an_equation() -> None:
    assert run("emode_material", {"action": "add", "name": "glass"}).is_error


def test_material_index_looks_a_material_up() -> None:
    FakeEMode.returns["refractive_index"] = np.array([3.476])
    result = run(
        "emode_material", {"action": "index", "name": "Si", "wavelength": 1550}
    )
    assert last_call("refractive_index") == {"material": "Si", "wavelength": 1550}
    assert result.structured_content["data"] == [3.476]


# sections and EME


@pytest.mark.parametrize(
    ("kind", "method", "fields"),
    [
        ("straight", "straight_section", {"name": "a", "length": 1000, "profile": "p"}),
        (
            "taper",
            "taper_section",
            {"name": "t", "profile": "p", "profile_end": "q", "length": 5000},
        ),
        (
            "taper",
            "taper_section",
            {"name": "t", "profile": "p", "widths": [500, 900, 1500], "length": 5000},
        ),
        (
            "taper",
            "taper_section",
            {
                "name": "t",
                "profile": "p",
                "widths": [200, 300],
                "shape": "rail",
                "length": 5000,
            },
        ),
        ("bend", "bend_section", {"name": "b", "radius": 20000, "sweep_angle": 1.57}),
        (
            "gds",
            "gds_section",
            {"name": "g", "gds_path": "x.gds", "layer_map": {"core": 1}},
        ),
        (
            "pwd",
            "pwd_section",
            {"name": "w", "length": 500, "material": "SiO2", "max_order": [3, 3]},
        ),
    ],
)
def test_section_kinds_call_their_client_method(
    kind: str, method: str, fields: dict[str, Any]
) -> None:
    result = run("emode_section", {"kind": kind, **fields})
    assert not result.is_error
    assert last_call(method) == fields


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "b", "radius": [1e9, 20000], "sweep_angle": 1.57},
        {"name": "b", "euler": {"angle": 1.57, "min_radius": 10000}},
        {"name": "b", "curvature": [0.0, 5e-5, 0.0], "length": 30000},
    ],
    ids=["clothoid", "euler", "sampled"],
)
def test_bend_section_takes_a_varying_bend(fields: dict[str, Any]) -> None:
    result = run("emode_section", {"kind": "bend", "profile": "p", **fields})
    assert not result.is_error
    assert last_call("bend_section") == {"profile": "p", **fields}


def test_bend_section_takes_an_infinite_radius_as_a_string() -> None:
    fields = {"name": "b", "radius": ["inf", 20000], "sweep_angle": 0.5}
    result = run("emode_section", {"kind": "bend", **fields})
    assert not result.is_error
    assert last_call("bend_section")["radius"] == [float("inf"), 20000]


def test_section_refuses_a_field_its_kind_does_not_take() -> None:
    result = run("emode_section", {"kind": "straight", "name": "a", "radius": 5})
    assert result.is_error
    assert "radius" in result.content[0].text
    assert "straight_section" not in [c[0] for c in FakeEMode.instances[0].calls]


def test_eme_runs_and_summarizes_the_s_matrix() -> None:
    from emode import SMatrix

    s = SMatrix(
        port_sizes=(1, 1),
        data=np.array([[0.1 + 0j, 0.9j], [0.9j, 0.1 + 0j]]),
        port_names=("left", "right"),
    )
    FakeEMode.returns["get"] = lambda key: s if key == "S_matrix" else None
    result = run("emode_eme", {})
    assert not result.is_error
    assert last_call("EME") == {}
    matrix = result.structured_content["data"]
    assert matrix["port_names"] == ["left", "right"]
    assert matrix["port_sizes"] == [1, 1]
    assert matrix["data"]["real"][0][0] == pytest.approx(0.1)
    assert matrix["data"]["imag"][0][1] == pytest.approx(0.9)


# sweep, with the confirmation gate


def test_a_small_sweep_runs_and_returns_the_result() -> None:
    FakeEMode.returns["sweep"] = {"values": [1500, 1550], "effective_index": [2.5, 2.4]}
    result = run("emode_sweep", {"key": "wavelength", "values": [1500, 1550]})
    assert result.structured_content["status"] == "done"
    assert last_call("sweep") == {"key": "wavelength", "values": [1500, 1550]}
    assert result.structured_content["data"]["effective_index"] == [2.5, 2.4]


def test_a_sweep_over_50_points_asks_first_and_runs_nothing() -> None:
    result = run(
        "emode_sweep", {"key": "wavelength", "start": 1500, "stop": 1600, "num": 50}
    )
    assert not result.is_error
    assert result.structured_content["status"] == "confirmation_required"
    assert "confirm" in result.structured_content["message"]
    assert "sweep" not in [c[0] for c in FakeEMode.instances[0].calls]


def test_a_confirmed_sweep_runs_and_builds_its_values_from_start_stop_num() -> None:
    result = run(
        "emode_sweep",
        {"key": "wavelength", "start": 1500, "stop": 1600, "num": 50, "confirm": True},
    )
    assert result.structured_content["status"] == "done"
    values = last_call("sweep")["values"]
    assert len(values) == 50
    assert values[0] == 1500
    assert values[-1] == 1600


def test_exactly_20_points_do_not_need_confirmation() -> None:
    result = run(
        "emode_sweep", {"key": "wavelength", "start": 1500, "stop": 1600, "num": 20}
    )
    assert result.structured_content["status"] == "done"


def test_an_interpolated_sweep_is_gated_by_its_nodes_not_its_wavelengths() -> None:
    args = {
        "key": "wavelength",
        "start": 1500,
        "stop": 1600,
        "num": 100,
        "solve_type": "EME",
        "result": "S_matrix",
        "method": "interpolated",
        "num_nodes": 12,
    }
    assert run("emode_sweep", args).structured_content["status"] == "done"
    assert last_call("sweep")["method"] == "interpolated"
    assert last_call("sweep")["num_nodes"] == 12


def test_a_sweep_needs_values_or_a_range_but_not_both() -> None:
    assert run("emode_sweep", {"key": "wavelength"}).is_error
    both = {"key": "wavelength", "values": [1], "start": 1, "stop": 2, "num": 3}
    assert run("emode_sweep", both).is_error


# converge, evaluate, optimize


def _convergence() -> ConvergenceResult:
    return ConvergenceResult(
        setting="resolution",
        target="effective_index",
        tolerance=1e-4,
        status="converged",
        chosen={"x_resolution": 20.0},
    )


def test_converge_returns_the_report_the_solver_made() -> None:
    FakeEMode.returns["converge"] = _convergence()
    result = run("emode_converge", {"setting": "resolution", "max_solves": 8})
    assert last_call("converge") == {"setting": "resolution", "max_solves": 8}
    data = result.structured_content["data"]
    assert data["status"] == "converged"
    assert data["chosen"] == {"x_resolution": 20.0}
    assert "converged" in data["table"]


def test_converge_passes_its_memory_budget() -> None:
    FakeEMode.returns["converge"] = _convergence()
    run("emode_converge", {"setting": "all", "max_time": 300, "max_memory": 4})
    assert last_call("converge") == {"setting": "all", "max_time": 300, "max_memory": 4}


def test_evaluate_passes_parameters_and_results() -> None:
    FakeEMode.returns["evaluate"] = {"index": 0, "results": {"effective_index": 2.4}}
    result = run(
        "emode_evaluate",
        {"parameters": {"shape, core, width": 450}, "results": ["effective_index"]},
    )
    assert last_call("evaluate") == {
        "parameters": {"shape, core, width": 450},
        "results": ["effective_index"],
    }
    assert result.structured_content["data"]["results"]["effective_index"] == 2.4


OPT = {
    "parameters": [{"key": "shape, core, width", "bounds": [400, 600]}],
    "objective": [{"kind": "effective_index", "goal": "target", "target": 2.4}],
    "max_evaluations": 30,
}


def _optimization() -> OptimizationResult:
    return OptimizationResult(
        x=[480.0],
        parameters={"shape, core, width": 480.0},
        objective=1e-6,
        status="converged",
        evaluations=21,
        goal="minimize",
    )


def test_optimize_asks_before_it_runs() -> None:
    result = run("emode_optimize", OPT)
    assert result.structured_content["status"] == "confirmation_required"
    assert "optimize" not in [c[0] for c in FakeEMode.instances[0].calls]


def test_a_confirmed_optimize_passes_the_public_types() -> None:
    FakeEMode.returns["optimize"] = _optimization()
    result = run("emode_optimize", {**OPT, "confirm": True})
    assert result.structured_content["status"] == "done"
    sent = last_call("optimize")
    assert sent["parameters"] == [Parameter("shape, core, width", bounds=(400, 600))]
    assert sent["objective"] == [
        Objective("effective_index", goal="target", target=2.4)
    ]
    assert sent["max_evaluations"] == 30
    assert "confirm" not in sent
    data = result.structured_content["data"]
    assert data["parameters"] == {"shape, core, width": 480.0}
    assert data["status"] == "converged"


DOMAINS = "poling, pp, domain_lengths"


def _optimize_with(*parameters: dict[str, Any]) -> Any:
    FakeEMode.returns["optimize"] = _optimization()
    args = {**OPT, "parameters": list(parameters), "confirm": True}
    return run("emode_optimize", args)


def _text(result: Any) -> str:
    return " ".join(c.text for c in result.content if hasattr(c, "text"))


def _optimize_ran() -> bool:
    return "optimize" in [c[0] for c in FakeEMode.instances[0].calls]


def test_per_entry_bounds_for_a_list_x0_reach_optimize_as_a_vector_parameter() -> None:
    result = _optimize_with(
        {"key": DOMAINS, "x0": [3.0, 4.0], "bounds": [[1, 5], [2, 6]]}
    )
    assert not result.is_error, _text(result)
    (sent,) = last_call("optimize")["parameters"]
    assert sent == Parameter(
        DOMAINS, x0=[3.0, 4.0], shape=(2,), bounds=[(1, 5), (2, 6)]
    )


def test_one_bounds_pair_bounds_every_entry_of_a_list_x0() -> None:
    result = _optimize_with({"key": DOMAINS, "x0": [3.0, 4.0], "bounds": [1, 5]})
    assert not result.is_error, _text(result)
    (sent,) = last_call("optimize")["parameters"]
    assert sent == Parameter(DOMAINS, x0=[3.0, 4.0], shape=(2,), bounds=(1, 5))


def test_per_entry_bounds_without_x0_give_the_vector_its_size() -> None:
    result = _optimize_with({"key": DOMAINS, "bounds": [[1, 5], [2, 6], [3, 7]]})
    assert not result.is_error, _text(result)
    (sent,) = last_call("optimize")["parameters"]
    assert sent == Parameter(DOMAINS, shape=(3,), bounds=[(1, 5), (2, 6), (3, 7)])


def test_a_bounds_count_that_does_not_match_x0_is_refused_with_a_clear_message() -> (
    None
):
    result = _optimize_with(
        {"key": DOMAINS, "x0": [3.0, 4.0], "bounds": [[1, 5], [2, 6], [3, 7]]}
    )
    assert result.is_error
    text = _text(result)
    assert DOMAINS in text
    assert "3 [min, max] pairs" in text
    assert "2 entries" in text
    assert not _optimize_ran()


def test_bounds_written_as_a_list_of_mins_and_a_list_of_maxes_get_a_clear_message() -> (
    None
):
    result = _optimize_with(
        {"key": DOMAINS, "x0": [900, 900], "bounds": [[600], [1000]]}
    )
    assert result.is_error
    text = _text(result)
    assert "one [min, max] pair per entry" in text
    assert "[[600, 1000], [600, 1000]]" in text


def test_a_list_x0_for_a_key_that_takes_one_value_says_how_to_parameterize_it() -> None:
    width = "shape, out_taper_end, core, width"
    result = _optimize_with({"key": width, "x0": [900, 900], "bounds": [600, 1000]})
    assert result.is_error
    text = _text(result)
    assert width in text
    assert "domain_lengths" in text  # the keys that do take a list
    assert "mask" in text
    assert not _optimize_ran()


@pytest.mark.parametrize(
    "mask", ["shape, out_taper_end, core, mask", "shape, core, mask_offset"]
)
def test_a_list_x0_for_a_mask_reaches_optimize_as_a_vector_parameter(mask: str) -> None:
    """Each opening of a multi-opening mask is an entry (emodeconnection#107)."""
    result = _optimize_with(
        {"key": mask, "x0": [1000, 1000], "bounds": [[600, 1200], [700, 1300]]}
    )
    assert not result.is_error, _text(result)
    (sent,) = last_call("optimize")["parameters"]
    assert sent == Parameter(
        mask, x0=[1000, 1000], shape=(2,), bounds=[(600, 1200), (700, 1300)]
    )


def test_a_one_entry_list_x0_is_its_one_value() -> None:
    mask = "shape, in_taper_end, core, mask"
    result = _optimize_with({"key": mask, "x0": [1000], "bounds": [[700, 1600]]})
    assert not result.is_error, _text(result)
    (sent,) = last_call("optimize")["parameters"]
    assert sent == Parameter(mask, x0=1000, bounds=(700, 1600))


# every tool failure carries its error's text


def _raise(err: BaseException) -> Any:
    def fail(**kwargs: Any) -> Any:
        raise err

    return fail


def test_a_failure_whose_exception_has_no_message_still_says_what_went_wrong() -> None:
    FakeEMode.returns["optimize"] = _raise(RuntimeError())
    result = run("emode_optimize", {**OPT, "confirm": True})
    assert result.is_error
    text = _text(result)
    assert text.strip() != "Error executing tool emode_optimize"
    assert "RuntimeError" in text
    assert "no message" in text


def test_an_unexpected_error_in_any_tool_carries_its_type_and_message() -> None:
    FakeEMode.returns["sweep"] = _raise(KeyError("values"))
    result = run("emode_sweep", {"key": "wavelength", "values": [1550]})
    assert result.is_error
    text = _text(result)
    assert "KeyError" in text
    assert "values" in text


def test_an_argument_error_names_its_function_and_argument() -> None:
    FakeEMode.returns["evaluate"] = _raise(
        ArgumentError("must be positive", "evaluate", "parameters")
    )
    result = run("emode_evaluate", {"parameters": {"shape, core, width": -1}})
    assert result.is_error
    text = _text(result)
    assert "ArgumentError" in text
    assert "must be positive" in text
    assert "evaluate" in text
    assert "parameters" in text


def test_an_emode_error_without_a_message_still_names_its_type() -> None:
    FakeEMode.returns["evaluate"] = _raise(EModeError())
    result = run("emode_evaluate", {"parameters": {"shape, core, width": 500}})
    assert result.is_error
    text = _text(result)
    assert "EModeError" in text
    assert "no message" in text


# get, plot


def test_get_reads_a_value_by_key() -> None:
    FakeEMode.returns["get"] = lambda key: np.array([1.0, 2.0])
    result = run("emode_get", {"key": "effective_index"})
    assert last_call("get") == {"key": "effective_index"}
    assert result.structured_content["data"] == [1.0, 2.0]


def test_get_without_a_key_lists_what_can_be_read() -> None:
    FakeEMode.returns["inspect"] = ["effective_index", "loss_dB_per_m"]
    result = run("emode_get", {})
    assert result.structured_content["data"] == ["effective_index", "loss_dB_per_m"]


def test_a_large_array_is_saved_to_a_file_and_its_path_returned(tmp_path: Path) -> None:
    import asyncio

    from mcp.client import Client

    big = np.arange(5000, dtype=float).reshape(50, 100)
    FakeEMode.returns["get"] = lambda key: big
    server = create_server(client_factory=FakeEMode, output_dir=tmp_path)

    async def go() -> Any:
        async with Client(server) as client:
            await client.call_tool("emode_open", {})
            result = await client.call_tool("emode_get", {"key": "Ex"})
            ref = result.structured_content["data"]
            # the file lives until the server shuts down
            np.testing.assert_array_equal(np.load(ref["file"]), big)
            return result

    result = asyncio.run(go())
    ref = result.structured_content["data"]
    assert ref["shape"] == [50, 100]
    assert Path(ref["file"]).parent == tmp_path
    assert ref["file"] in result.structured_content["files"]


def test_a_small_array_stays_inline(tmp_path: Path) -> None:
    FakeEMode.returns["get"] = lambda key: np.ones((3, 3))
    result = run("emode_get", {"key": "x"}, output_dir=tmp_path)
    assert result.structured_content["data"] == np.ones((3, 3)).tolist()
    assert list(tmp_path.iterdir()) == []


def test_plot_returns_the_png_the_solver_saved(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\nfake"

    def plot(**kwargs: Any) -> PlotImage:
        Path(kwargs["file_name"]).write_bytes(png)
        return PlotImage(file=kwargs["file_name"])

    FakeEMode.returns["plot"] = plot
    result = run("emode_plot", {"component": "Ex", "mode": 1}, output_dir=tmp_path)
    assert not result.is_error
    sent = last_call("plot")
    assert sent["component"] == "Ex"
    assert sent["mode"] == 1
    assert Path(sent["file_name"]).parent == tmp_path
    image = next(c for c in result.content if c.type == "image")
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data) == png


def test_plot_uses_the_png_bytes_when_the_solver_sends_them(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\nbytes"
    FakeEMode.returns["plot"] = PlotImage(png=np.frombuffer(png, dtype=np.uint8))
    result = run("emode_plot", {}, output_dir=tmp_path)
    image = next(c for c in result.content if c.type == "image")
    assert base64.b64decode(image.data) == png


# warnings


def test_client_warnings_during_a_call_reach_the_agent() -> None:
    def noisy(**kwargs: Any) -> dict:
        logging.getLogger("emode.emode").warning("the client says careful")
        return {}

    FakeEMode.returns["sweep"] = noisy
    result = run("emode_sweep", {"key": "wavelength", "values": [1550]})
    assert "the client says careful" in result.structured_content["warnings"]


def test_the_solver_s_warnings_during_a_call_reach_the_agent() -> None:
    """What EMode logged during the tool's calls, read with warnings() (#95)."""
    FakeEMode.returns["warnings"] = lambda **kwargs: ["the solver says careful"]
    result = run("emode_sweep", {"key": "wavelength", "values": [1550]})
    assert not result.is_error
    assert "the solver says careful" in result.structured_content["warnings"]


def test_a_failed_warnings_read_does_not_fail_the_tool() -> None:
    def refuse(**kwargs: Any) -> list[str]:
        raise EModeError("'EM_warnings' is not an EMode function")

    FakeEMode.returns["warnings"] = refuse
    result = run("emode_sweep", {"key": "wavelength", "values": [1550]})
    assert not result.is_error


# schemas and the public method list


def test_schemas_prints_every_tool_definition_without_starting_a_session(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--schemas"])
    tools = json.loads(capsys.readouterr().out)
    assert sorted(t["name"] for t in tools) == sorted(t.name for t in _tools())
    for tool in tools:
        assert tool["description"]
        assert tool["input_schema"]["type"] == "object"
    assert FakeEMode.instances == []


def _tools() -> list[Any]:
    import asyncio

    from mcp.client import Client

    async def go() -> Any:
        async with Client(create_server(client_factory=FakeEMode)) as client:
            return (await client.list_tools()).tools

    return asyncio.run(go())


CLIENT_METHODS = {
    line.strip()
    for line in (Path(__file__).parent / "fixtures" / "client_methods.txt")
    .read_text(encoding="utf-8")
    .splitlines()
    if line.strip()
}

# Public client methods no tool wraps on purpose, and why.
OMITTED = {
    # session plumbing the tools own
    "init": "emode_open starts the session",
    "open": "emode_open starts the session",
    "version": "not a user action",
    "snapshot": "optimize and evaluate manage snapshots",
    # reached through a wrapped tool
    "report": "emode_solve returns each mode's index and loss",
    "solve": "emode_solve calls FDM or FEM directly",
    "get_shape": "emode_get with a shape_ key",
    "get_grid": "emode_get",
    "get_profile": "emode_get",
    "get_fields": "emode_get with large results saved to a file",
    # later milestones (plans 8.1 and later) and interactive or file-only functions
    "EME_settings": "a later tool",
    "connect_ports": "a later tool",
    "copy_section": "a later tool",
    "check_layout": "a later tool",
    "to_gds": "a later tool",
    # their curves and registered transforms have no JSON form in the tool specs yet
    "coupler_section": "a later tool",
    "transformed_section": "a later tool",
    "free_space_field": "a later tool",
    "free_space_field_diagnostics": "a later tool",
    "monitor": "a later tool",
    "monitor_coupling": "a later tool",
    "monitor_field": "a later tool",
    "farfield": "a later tool",
    "pulse_propagate": "a later tool",
    "chi2_spectrum": "a later tool",
    "create_profile_set": "a later tool",
    "delete_profile": "a later tool",
    "label": "a later tool",
    "save": "a later tool",
    "clear_field_data": "a later tool",
    "import_database": "a later tool",
    "d_matrix": "a later tool",
    "plot_S_matrix": "interactive, emode_plot covers field plots",
    "material_explorer": "interactive",
    "heat": "multiphysics, a later tool",
    "electrostatic": "multiphysics, a later tool",
    "mesh": "a later tool",
    "mode_order": "a later tool",
    "confinement": "a later tool",
    "effective_area": "a later tool",
    "group_index": "a later tool",
    "orthogonality": "a later tool",
    "overlap": "a later tool",
    "permittivity": "a later tool",
    "permeability": "a later tool",
    "scattering": "a later tool",
}


def test_every_public_client_method_is_wrapped_or_deliberately_omitted() -> None:
    from emode.mcp.server import WRAPPED_METHODS

    assert WRAPPED_METHODS <= CLIENT_METHODS, (
        "a tool calls a method the client does not have"
    )
    unaccounted = CLIENT_METHODS - WRAPPED_METHODS - set(OMITTED)
    assert not unaccounted, f"wrap or omit: {sorted(unaccounted)}"
    assert not (set(OMITTED) - CLIENT_METHODS), "omitted a method that does not exist"


# devices on several cross-sections (emode#1067): labeled profiles and masks


def test_profile_labels_the_cross_section_drawn_so_far() -> None:
    result = run("emode_profile", {"name": "input"})
    assert not result.is_error
    assert last_call("label_profile") == {"name": "input"}
    assert result.structured_content["data"] == {"profile": "input"}


def test_shape_changes_a_labeled_profile_when_one_is_named() -> None:
    result = run(
        "emode_shape",
        {
            "shape": {"name": "core", "material": "Si", "height": 220, "mask": 900},
            "profile": "input",
        },
    )
    assert not result.is_error
    assert last_call("shape") == {
        "name": "core",
        "material": "Si",
        "height": 220,
        "mask": 900,
        "profile": "input",
    }


def test_shape_takes_masks_and_their_offsets() -> None:
    shape = {
        "name": "core",
        "material": "Si",
        "height": 220,
        "etch_depth": 220,
        "mask": [800, 800],
        "mask_offset": [-750, 750],
    }
    assert not run("emode_shape", {"shape": shape}).is_error
    assert last_call("shape") == shape


def test_settings_take_the_background_material() -> None:
    result = run("emode_settings", {"settings": {"background_material": "SiO2"}})
    assert not result.is_error
    assert last_call("settings") == {"background_material": "SiO2"}


def _settings_calls() -> list[dict[str, Any]]:
    return [c[1] for c in FakeEMode.instances[0].calls if c[0] == "settings"]


def test_settings_change_the_current_cross_section_only_by_default() -> None:
    # a labeled cross-section keeps the settings it was labeled with (emode#1327)
    session(
        OPEN,
        ("emode_profile", {"name": "input"}),
        ("emode_settings", {"settings": {"x_resolution": 4}}),
    )
    assert _settings_calls() == [{"x_resolution": 4}]


def test_settings_change_a_labeled_cross_section_when_one_is_named() -> None:
    result = session(
        OPEN,
        ("emode_profile", {"name": "input"}),
        ("emode_settings", {"settings": {"x_resolution": 4}, "profile": "input"}),
    )[2]
    assert not result.is_error
    assert _settings_calls() == [{"x_resolution": 4, "profile": "input"}]
    assert result.structured_content["data"]["profiles"] == ["input"]


def test_settings_change_every_cross_section_with_all() -> None:
    result = session(
        OPEN,
        ("emode_profile", {"name": "input"}),
        ("emode_profile", {"name": "mmi"}),
        ("emode_profile", {"name": "input"}),
        (
            "emode_settings",
            {"settings": {"x_resolution": 10, "num_modes": 6}, "profile": "all"},
        ),
    )[4]
    assert not result.is_error
    assert _settings_calls() == [
        {"x_resolution": 10, "num_modes": 6},
        {"x_resolution": 10, "num_modes": 6, "profile": "input"},
        {"x_resolution": 10, "num_modes": 6, "profile": "mmi"},
    ]
    assert result.structured_content["data"]["profiles"] == ["_default", "input", "mmi"]


def test_a_new_session_forgets_the_labels_of_the_last() -> None:
    session(
        OPEN,
        ("emode_profile", {"name": "input"}),
        ("emode_close", {}),
        OPEN,
        ("emode_settings", {"settings": {"x_resolution": 10}, "profile": "all"}),
    )
    last = FakeEMode.instances[-1]
    assert [c[1] for c in last.calls if c[0] == "settings"] == [{"x_resolution": 10}]


def test_the_settings_tool_says_labeled_cross_sections_keep_their_own() -> None:
    tools = {t.name: t for t in _tools()}
    text = tools["emode_settings"].description + json.dumps(
        tools["emode_settings"].input_schema
    )
    assert "labeled" in text and "'all'" in text


def test_converge_can_converge_a_labeled_cross_section() -> None:
    FakeEMode.returns["converge"] = _convergence()
    run("emode_converge", {"setting": "resolution", "profile": "mmi"})
    assert last_call("converge") == {"setting": "resolution", "profile": "mmi"}


def test_a_parameter_key_can_name_a_labeled_profiles_shape() -> None:
    tools = {t.name: t for t in _tools()}
    schema = json.dumps(tools["emode_optimize"].input_schema)
    assert "shape, <profile>, <name>, <property>" in schema
    assert "shape, <profile>, <name>, <property>" in tools["emode_sweep"].description


def test_the_optimize_tool_says_how_to_bound_and_parameterize_a_list() -> None:
    (tool,) = [t for t in _tools() if t.name == "emode_optimize"]
    schema = json.dumps(tool.input_schema)
    assert "one [min, max] pair per entry" in schema
    assert "domain_lengths" in tool.description
    assert "mask with several openings" in tool.description
    skill = (Path(__file__).parents[1] / "emode" / "mcp" / "SKILL.md").read_text(encoding="utf-8")
    assert "one\n  `[min, max]` pair per entry" in skill
    assert "mask with several openings" in skill


def test_a_conversion_objective_and_a_poling_period_reach_optimize() -> None:
    FakeEMode.returns["optimize"] = _optimization()
    args = {
        **OPT,
        "parameters": [{"key": "process, ppln, poling_period", "bounds": [4000, 4400]}],
        "objective": [{"kind": "conversion", "out": "right", "wavelength": 775.0}],
        "confirm": True,
    }
    result = run("emode_optimize", args)
    assert result.structured_content["status"] == "done"
    sent = last_call("optimize")
    assert sent["parameters"] == [Parameter("process, ppln, poling_period", bounds=(4000, 4400))]
    assert sent["objective"] == [Objective("conversion", out="right", wavelength=775.0)]


def test_a_band_conversion_objective_reaches_optimize() -> None:
    FakeEMode.returns["optimize"] = _optimization()
    band = {
        "kind": "conversion",
        "out": "right",
        "wavelengths": [771.0, 775.0, 779.0],
        "reduce": "soft_min",
        "temperature": 0.02,
    }
    args = {
        **OPT,
        "parameters": [{"key": "process, ppln, poling_period", "bounds": [4000, 4400]}],
        "objective": [band],
        "confirm": True,
    }
    result = run("emode_optimize", args)
    assert result.structured_content["status"] == "done"
    assert last_call("optimize")["objective"] == [
        Objective(
            "conversion",
            out="right",
            wavelengths=[771.0, 775.0, 779.0],
            reduce="soft_min",
            temperature=0.02,
        )
    ]
