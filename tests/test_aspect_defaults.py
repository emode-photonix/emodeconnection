"""Each plot's default aspect ratio, and the tab sizing the plot to its width (emodeconnection#160).

Eric's defaults: the S-matrix 1:1, an x-y cross section at the window's true
ratio, every other plot at sqrt(2), wider than tall (Eric, 2026-11-15, the
root-2 rectangle of ISO 216 paper, as the old plot window was). ``aspect_ratio``
still wins. The plot box's height over its width is ``AxesSpec.box_aspect``,
which both renderers use, and the tab takes the plot's height from its width and
that ratio rather than filling a tall phone frame.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from emode.ui.figure import PLOT_RATIO, PlotOptions, compose, figure_aspect
from emode.ui.renderers import mpl
from emode.ui.server import UIServer
from emode.ui.views import ViewRegistry

from js_harness import needs_jsc, run_app
from plot_fixtures import (
    layout_view,
    material_view,
    schematic,
    smatrix_view,
    xy_view,
    zx_view,
)
from test_ui_server import request


def test_the_plot_ratio_is_root_two():
    assert PLOT_RATIO == pytest.approx(math.sqrt(2))


def test_the_smatrix_is_square():
    assert compose(smatrix_view()).axes.box_aspect == pytest.approx(1.0)


def test_an_xy_cross_section_is_root_two_too():
    """Every field plot is root-2, x-y included (Eric, 2026-11-13 and 15)."""
    assert compose(xy_view()).axes.box_aspect == pytest.approx(1 / PLOT_RATIO)


@pytest.mark.parametrize(
    "make", [zx_view, layout_view, material_view, schematic], ids=lambda f: f.__name__
)
def test_every_other_plot_is_root_two_and_wider_than_tall(make):
    assert compose(make()).axes.box_aspect == pytest.approx(1 / PLOT_RATIO)


@pytest.mark.parametrize(
    "make", [zx_view, xy_view, smatrix_view, material_view], ids=lambda f: f.__name__
)
def test_an_explicit_aspect_ratio_wins(make):
    assert compose(
        make(), PlotOptions(aspect_ratio=0.25)
    ).axes.box_aspect == pytest.approx(0.25)


def test_real_is_the_limits_own_ratio():
    view = zx_view()
    spec = compose(view, PlotOptions(aspect_ratio="real"))
    (x0, x1), (y0, y1) = spec.axes.xrange, spec.axes.yrange
    assert spec.axes.box_aspect == pytest.approx(abs(y1 - y0) / abs(x1 - x0))


@pytest.mark.parametrize(
    "make, ratio",
    [
        (smatrix_view, 1.0),
        (zx_view, 1 / PLOT_RATIO),
        (layout_view, 1 / PLOT_RATIO),
        (schematic, 1 / PLOT_RATIO),
    ],
    ids=["smatrix", "zx", "layout", "schematic"],
)
def test_matplotlib_draws_the_same_box(make, ratio):
    fig = mpl.to_figure(compose(make()))
    ax = fig.axes[0]
    fig.canvas.draw()
    box = ax.get_position()
    w, h = fig.get_size_inches()
    assert (box.height * h) / (box.width * w) == pytest.approx(ratio, rel=0.02)


def test_the_xy_box_in_matplotlib_is_root_two():
    fig = mpl.to_figure(compose(xy_view()))
    fig.canvas.draw()
    box = fig.axes[0].get_position()
    w, h = fig.get_size_inches()
    assert (box.height * h) / (box.width * w) == pytest.approx(1 / PLOT_RATIO, rel=0.02)


def test_figure_aspect_reads_the_box():
    assert figure_aspect(compose(smatrix_view())) == pytest.approx(1.0)
    assert figure_aspect(compose(zx_view())) == pytest.approx(1 / PLOT_RATIO)


def test_the_tab_reply_carries_the_aspect():
    registry = ViewRegistry()
    view = registry.add(zx_view(), {"plane": "z-x"}, PlotOptions(), (1200, 750))
    server = UIServer(registry, lambda v, a, p: zx_view()).start()
    try:
        _, _, body = request(
            server, "POST", f"/api/views/{view.id}/data", body={"controls": {}}
        )
        assert json.loads(body)["aspect"] == pytest.approx(1 / PLOT_RATIO)
    finally:
        server.stop()


@needs_jsc
def test_the_tab_sets_the_plots_height_from_its_width():
    got = run_app(
        """
var fig = document.getElementById("figure");
fig.clientWidth = 400;
var layouts = [];
Plotly.react = function (el, data, layout) { layouts.push(layout); };
buildControls = function () {};
draw({id: "p1", aspect: 0.5, figure: {data: [], layout: {margin: {l: 60, r: 20, t: 40, b: 50}}}});
return {height: layouts[0].height, style: fig.style.height};
"""
    )
    # the plot box is 400 - 60 - 20 = 320 wide, so 160 tall, plus 40 + 50 of margins
    assert got["height"] == 250
    assert got["style"] == "250px"


PHONE = """
var stage = document.getElementById("stage");
stage.clientWidth = 375;
var fig = document.getElementById("figure");
fig.clientWidth = 700;  // a figure that has grown to Plotly's default width
var drawn = [];
Plotly.react = function (el, data, layout, config) { drawn.push({layout: layout, config: config}); };
Plotly.relayout = function (el, update) { drawn.push({layout: update}); };
buildControls = function () {};
"""


@needs_jsc
def test_the_plot_is_never_wider_than_a_375_px_container():
    got = run_app(
        PHONE
        + """
var reply = {id: "p1", aspect: 0.7071, figure: {data: [], layout: {margin: {l: 60, r: 20, t: 40, b: 50}}}};
draw(reply);
state.reply = reply;
fitFigure();
return drawn;
"""
    )
    assert got[0]["config"]["responsive"] is True
    for call in got:
        assert call["layout"]["width"] <= 375
    # the height follows the width: a 295 px box, root-2, plus the margins
    assert got[0]["layout"]["height"] == round(295 * 0.7071 + 90)


@needs_jsc
def test_a_desktop_plot_takes_the_figures_own_width():
    got = run_app(
        """
document.getElementById("stage").clientWidth = 1400;
state.plotSize = "Fit width";
var fig = document.getElementById("figure");
fig.clientWidth = 1000;
var drawn = [];
Plotly.react = function (el, data, layout) { drawn.push(layout); };
buildControls = function () {};
draw({id: "p1", aspect: 0.5, figure: {data: [], layout: {}}});
return drawn[0].width;
"""
    )
    assert got == 1000


def test_no_rule_lets_the_figure_outgrow_its_container():
    css = (
        Path(__file__).resolve().parents[1] / "emode" / "ui" / "static" / "emode.css"
    ).read_text(encoding="utf-8")
    stage = re.search(r"#stage\s*\{([^}]*)\}", css).group(1)
    assert "align-items: flex-start" not in stage
    figure = re.search(r"#figure\s*\{([^}]*)\}", css).group(1)
    assert "max-width: 100%" in figure
    # a button's touch size is fine, a width that pushes the layout (100 px and up) is not
    assert not re.search(r"min-width:\s*[1-9]\d{2,}px", css)
