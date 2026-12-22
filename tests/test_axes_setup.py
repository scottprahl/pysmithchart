# pylint: disable=protected-access
"""Tests of creating, configuring, and transforming a Smith chart."""

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, NullLocator

from pysmithchart import NORM_Y_DOMAIN, NORM_Z_DOMAIN, R_DOMAIN, Y_DOMAIN, Z_DOMAIN
from pysmithchart.constants import RC_DEFAULT_PARAMS, SC_INFINITY
from pysmithchart.formatters import ImagFormatter, RealFormatter
from pysmithchart.locators import MajorXLocator, MinorLocator
from pysmithchart.moebius_transform import BaseMoebiusTransform, MoebiusTransform
from pysmithchart.polar_transform import BasePolarTransform, PolarTranslate
from pysmithchart.utils import moebius_transform


@pytest.fixture(name="chart")
def fixture_chart():
    """Return a function that creates a Smith chart."""

    def create(**kwargs):
        return plt.figure().add_subplot(projection="smith", **kwargs)

    yield create
    plt.close("all")


def labels(ax):
    """Return the text on a chart."""
    return [text.get_text() for text in ax.texts]


class TestParameters:
    """Parameters given when a chart is created or changed later."""

    @pytest.mark.parametrize(
        "grid, impedance, admittance",
        [(None, True, False), ("Impedance", True, False), ("Admittance", False, True), ("both", True, True)],
    )
    def test_grid(self, chart, grid, impedance, admittance):
        """The grid is chosen by name, in upper or lower case."""
        ax = chart(grid=grid)
        assert ax._get_key("grid.Z.major.enable") is impedance
        assert ax._get_key("grid.Y.major.enable") is admittance

    def test_invalid_parameters(self, chart):
        """Mistakes are reported instead of ignored."""
        with pytest.raises(ValueError, match="Invalid 'grid'"):
            chart(grid="other")
        with pytest.raises(TypeError, match="dictionary"):
            chart(smith_style=["grid.fancy"])
        with pytest.raises(KeyError, match="not a valid scParams key"):
            chart(**{"grid.Z.minor_enable": True})

    def test_get_key(self, chart):
        """Matplotlib's parameters are used for names that are not in the chart's own."""
        ax = chart()
        assert ax._get_key("figure.dpi") == mpl.rcParams["figure.dpi"]
        with pytest.raises(KeyError, match="not a valid key"):
            ax._get_key("no.such.key")

    def test_update_and_reset(self, chart):
        """A color applies to both directions, and everything can be reset."""
        ax = chart()
        default = ax._get_key("grid.Z.major.color")
        ax.update_scParams({"grid.Z.major.color": "red"}, **{"grid.Z.minor.color": "blue"})
        assert ax._get_key("grid.Z.major.color.x") == ax._get_key("grid.Z.major.color.y") == "red"
        assert ax._get_key("grid.Z.minor.color.x") == ax._get_key("grid.Z.minor.color.y") == "blue"
        ax.update_scParams(reset=True)
        assert ax._get_key("grid.Z.major.color") == default

    def test_rc_params_are_a_copy(self, chart):
        """Changing the returned defaults does not change the package."""
        params = chart().get_rc_params()
        assert params == RC_DEFAULT_PARAMS
        params.clear()
        assert RC_DEFAULT_PARAMS

    @pytest.mark.parametrize("update", [True, False])
    def test_updating_matplotlib_is_optional(self, chart, update):
        """Matplotlib's own settings are only changed when init.updaterc is set."""
        with mpl.rc_context():
            mpl.rcParams["lines.markersize"] = mpl.rcParamsDefault["lines.markersize"]
            chart(**{"init.updaterc": update})
            assert (mpl.rcParams["lines.markersize"] == RC_DEFAULT_PARAMS["lines.markersize"]) is update

    def test_normalization_label(self, chart):
        """The label with the reference impedance can be hidden."""
        assert "Z₀ = 75 Ω" in labels(chart(Z0=75))
        assert not any("Ω" in text for text in labels(chart(Z0=75, **{"axes.normalize.label": False})))

    @pytest.mark.parametrize("enable", [True, False])
    def test_outer_boundary(self, chart, enable):
        """The outer circle can be hidden."""
        ax = chart(**{"grid.outer.enable": enable, "grid.outer.color": "red"})
        expected = to_rgba("red") if enable else to_rgba("none")
        assert ax.spines["smith"].get_edgecolor() == expected
        assert ax._gen_axes_patch().get_edgecolor() == expected


class TestFixedView:
    """A Smith chart always shows the same region."""

    def test_limits_cannot_change(self, chart):
        """New limits are ignored."""
        ax = chart()
        before = ax.get_xlim(), ax.get_ylim()
        ax.set_xlim(1, 2)
        ax.set_ylim(1, 2)
        assert (ax.get_xlim(), ax.get_ylim()) == before
        assert ax.get_data_ratio() == 1

    def test_only_linear_scales(self, chart):
        """There are no logarithmic charts."""
        ax = chart()
        for set_scale in (ax.set_xscale, ax.set_yscale):
            set_scale("linear")
            for args in ((), ("log",)):
                with pytest.raises(NotImplementedError, match="linear"):
                    set_scale(*args)

    def test_no_zoom_or_pan(self, chart):
        """The mouse cannot move the chart."""
        ax = chart()
        assert not ax.can_zoom()
        before = ax.get_xlim(), ax.get_ylim()
        ax.start_pan(0, 0, 1)
        ax.drag_pan(1, None, 50, 50)
        ax.end_pan()
        assert (ax.get_xlim(), ax.get_ylim()) == before

    def test_coordinates_below_the_chart(self, chart):
        """The position of the mouse is shown as a complex number, if it is in the chart."""
        ax = chart()
        assert ax.format_coord(1, 2) == "1.00000 + 2.00000j"
        assert ax.format_coord(1, -2) == "1.00000 - 2.00000j"
        assert ax.format_coord(-1, 2) == ""


class TestDomains:
    """Conversion of each domain to normalized impedance."""

    @pytest.mark.parametrize(
        "domain, value, expected",
        [
            (None, 100 + 50j, 2 + 1j),
            (Z_DOMAIN, 100 + 50j, 2 + 1j),
            (NORM_Z_DOMAIN, 2 + 1j, 2 + 1j),
            (R_DOMAIN, 0.5, 3),
            (Y_DOMAIN, 0.04, 0.5),
            (NORM_Y_DOMAIN, 2, 0.5),
        ],
    )
    def test_values(self, chart, domain, value, expected):
        """Numbers and arrays, complex or as x and y, all agree."""
        ax = chart()
        z = complex(value)
        for args in ((z,), (z.real, z.imag)):
            assert complex(*ax._apply_domain_transform(*args, domain=domain)) == pytest.approx(expected)
        for args in (([z],), ([z.real], [z.imag]), ([z.real], z.imag)):
            x, y = ax._apply_domain_transform(*args, domain=domain)
            np.testing.assert_allclose(x + 1j * y, [expected])

    @pytest.mark.parametrize("z", [40 - 20j, 50 + 50j, 5 + 200j, 300 + 0j])
    def test_one_load_is_one_point(self, chart, z):
        """The same load is at the same place in every domain."""
        ax = chart(Z0=75)
        same = {
            Z_DOMAIN: z,
            NORM_Z_DOMAIN: z / 75,
            R_DOMAIN: (z - 75) / (z + 75),
            Y_DOMAIN: 1 / z,
            NORM_Y_DOMAIN: 75 / z,
        }
        for domain, value in same.items():
            assert complex(*ax._apply_domain_transform(value, domain=domain)) == pytest.approx(z / 75)

    def test_missing_imaginary_part(self, chart):
        """It is zero."""
        assert chart()._apply_domain_transform(100) == (2, 0)

    @pytest.mark.parametrize(
        "domain, value, gamma",
        [
            (Z_DOMAIN, np.inf, 1),
            (NORM_Z_DOMAIN, complex(0, np.inf), 1),
            (R_DOMAIN, 1, 1),
            (Y_DOMAIN, 0, 1),
            (NORM_Y_DOMAIN, 0, 1),
            (Y_DOMAIN, np.inf, -1),
            (NORM_Y_DOMAIN, np.inf, -1),
        ],
    )
    def test_open_and_short_circuits(self, chart, domain, value, gamma):
        """An open circuit is on the right edge and a short circuit is on the left edge."""
        z = complex(*chart()._apply_domain_transform(value, domain=domain))
        assert moebius_transform(z) == pytest.approx(gamma, abs=1e-6)

    @pytest.mark.parametrize("domain", [R_DOMAIN, Z_DOMAIN, NORM_Z_DOMAIN, Y_DOMAIN, NORM_Y_DOMAIN])
    def test_missing_data(self, chart, domain):
        """NaN leaves a gap instead of becoming a point."""
        x, _ = chart()._apply_domain_transform([0.5, np.nan, 0.2], domain=domain)
        np.testing.assert_array_equal(np.isnan(x), [False, True, False])

    def test_warning_outside_the_chart(self, chart):
        """There is a warning for |S| > 1, which can be turned off."""
        ax = chart()
        with pytest.warns(UserWarning, match="magnitude"):
            ax._apply_domain_transform(2, domain=R_DOMAIN)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ax._apply_domain_transform(2, domain=R_DOMAIN, warn_s_parameter=False)

    def test_unusable_input(self, chart):
        """Ragged lists and other objects are errors."""
        ax = chart()
        with pytest.raises(ValueError):
            ax._apply_domain_transform([[1], [1, 2]])
        with pytest.raises(TypeError):
            ax._apply_domain_transform(None, 1)


class TestTransforms:
    """The transforms between impedance, reflection coefficient, and the figure."""

    def test_moebius_arguments(self, chart):
        """One complex number or two real ones can be used, with or without normalization."""
        ax = chart(Z0=75)
        assert ax.moebius_z(3) == ax.moebius_z(3, 0) == 0.5
        assert ax.moebius_z(225, normalize=False) == 0.5
        assert ax.moebius_inv_z(0.5) == ax.moebius_inv_z(0.5, 0) == 3
        assert ax.moebius_inv_z(0.5, normalize=False) == 225
        for function in (ax.moebius_z, ax.moebius_inv_z):
            with pytest.raises(ValueError, match="number of arguments"):
                function(1, 2, 3)

    def test_round_trip(self, chart):
        """The inverse of transData recovers the impedance, and inverting twice changes nothing."""
        ax = chart()
        points = np.array([[1.0, 2.0], [0.5, -3.0]])
        np.testing.assert_allclose(ax.transData.inverted().transform(ax.transData.transform(points)), points)
        assert isinstance(ax.transProjection.inverted().inverted(), MoebiusTransform)

    def test_single_point(self, chart):
        """One point gives one pair of numbers."""
        assert chart().transProjection.transform_non_affine((3, 0)) == (0.5, 0)

    @pytest.mark.parametrize(
        "kind, start, end, center, radius",
        [
            # a resistance circle, and reactance circles above and below the axis
            ("x_gridline", (1, -SC_INFINITY), (1, SC_INFINITY), 0.5, 0.5),
            ("y_gridline", (0, 2), (SC_INFINITY, 2), 1 + 0.5j, 0.5),
            ("y_gridline", (0, -2), (SC_INFINITY, -2), 1 - 0.5j, 0.5),
        ],
    )
    def test_gridlines_become_arcs(self, chart, kind, start, end, center, radius):
        """Every point is on the expected circle, inside the chart, from the start to the end."""
        path = Path([start, end])
        path._interpolation_steps = kind
        x, y = chart().transProjection.transform_path_non_affine(path).vertices.T
        gamma = x + 1j * y
        ends = [abs(moebius_transform(complex(*point)) - gamma[[0, -1]]).min() for point in (start, end)]
        np.testing.assert_allclose(ends, 0, atol=1e-6)
        # the vertices include control points, which are slightly outside the circle
        assert np.all(np.abs(np.abs(gamma - center) - radius) < 0.1 * radius)
        assert np.all(np.abs(gamma) < 1.02)

    def test_other_paths(self, chart):
        """Each point of an ordinary path is transformed, but not every interpolation is possible."""
        transform = chart().transProjection
        path = Path([(1, 0), (3, 0)])
        np.testing.assert_allclose(transform.transform_path_non_affine(path).vertices, [(0, 0), (0.5, 0)])
        path._interpolation_steps = 7
        with pytest.raises(NotImplementedError, match="path_interpolation"):
            transform.transform_path_non_affine(path)

    def test_abstract_classes(self, chart):
        """The base classes have no inverse."""
        ax = chart()
        for transform in (BaseMoebiusTransform(ax), BasePolarTransform(ax, 1, 1)):
            with pytest.raises(NotImplementedError):
                transform.inverted()

    def test_polar_translation(self, chart):
        """Points move away from the center, and the inverse moves them back."""
        ax = chart()
        x0, y0 = ax.transAxes.transform((0.5, 0.5))
        outward = PolarTranslate(ax, pad=10, font_size=0)
        assert outward.transform_non_affine((x0 + 20, y0)) == pytest.approx((x0 + 30, y0))
        above = PolarTranslate(ax, pad=10, font_size=8).transform_non_affine((x0, y0 + 20))
        assert above == pytest.approx((x0, y0 + 34))
        points = [(x0 + 20, y0 - 30), (x0 - 5, y0 + 40)]
        inward = outward.inverted()
        np.testing.assert_allclose(inward.transform_non_affine(outward.transform_non_affine(points)), points)
        assert inward.transform_non_affine((x0 + 30, y0)) == pytest.approx((x0 + 20, y0))
        assert isinstance(inward.inverted(), PolarTranslate)

    def test_text_transform_before_there_are_ticks(self, chart):
        """The font size comes from the ticks, or from the settings if there are none."""
        ax = chart()
        ax.yaxis.majorTicks[0].label1.set_size(33)
        assert ax.get_yaxis_text1_transform(0)[1:] == ("center", "center")
        with_tick = ax.get_yaxis_text1_transform(0)[0].transform((0, 1))
        ax.yaxis.majorTicks.clear()
        without_tick = ax.get_yaxis_text1_transform(0)[0].transform((0, 1))
        assert not np.allclose(with_tick, without_tick)


class TestFormatters:
    """The text for tick values."""

    def test_real(self, chart):
        """There is no text at the ends of the axis."""
        formatter = RealFormatter(chart())
        assert [formatter(x) for x in (0, 0.5, 2, SC_INFINITY)] == ["", "0.5", "2", ""]

    def test_imaginary(self, chart):
        """Values end with j, except for zero and infinity."""
        formatter = ImagFormatter(chart())
        values = (-SC_INFINITY, -0.5, -0.0, 2, SC_INFINITY)
        assert [formatter(x).strip() for x in values] == ["", "-0.5j", "0", "2j", "∞"]


class TestLocators:
    """The positions of ticks."""

    def test_major_ticks(self, chart):
        """Ticks go from zero to infinity, include one, and are symmetric on the imaginary axis."""
        ax = chart()
        x, y = ax.xaxis.get_majorticklocs(), ax.yaxis.get_majorticklocs()
        assert x[0] == pytest.approx(0, abs=1e-6) and x[-1] > 1e7
        assert np.any(np.isclose(x, 1))
        assert np.all(np.diff(x) > 0)
        np.testing.assert_allclose(y, -y[::-1], atol=1e-9)

    def test_precision(self, chart):
        """The precision must be positive, and more precision gives finer values."""
        ax = chart()
        with pytest.raises(ValueError, match="precision"):
            MajorXLocator(ax, 10, precision=0)
        assert MajorXLocator(ax, 10, precision=2).nice_round(5.6) == 5
        assert MajorXLocator(ax, 10, precision=3).nice_round(5.6) == pytest.approx(5.6)

    @pytest.mark.parametrize("num", [0.1, 1.0, 0.101, 5.6, 0.034, 77])
    def test_rounding(self, chart, num):
        """Rounded values stay close to the original."""
        locator = MajorXLocator(chart(), 10)
        assert locator.nice_round(num) == pytest.approx(num, rel=0.2)
        assert locator.nice_round(num, down=False) == pytest.approx(num, rel=0.2)

    def test_fixed_minor_ticks(self, chart):
        """The same number of divisions is used everywhere."""
        ax = chart()
        ax.xaxis.set_major_locator(FixedLocator([0, 1, 3]))
        ax.xaxis.set_minor_locator(MinorLocator(2))
        np.testing.assert_allclose(ax.xaxis.minor.locator(), [0.5, 2])
        np.testing.assert_allclose(ax.xaxis.minor.locator.get_ticklocs(), [0.5, 2])
        assert ax.xaxis.minor.locator.tick_values(0, 1) is None

    def test_automatic_minor_ticks(self, chart):
        """Shorter intervals have more divisions: 5, 4, 3, and 2."""
        ax = chart()
        ax.xaxis.set_major_locator(FixedLocator([0, 0.05, 0.45, 1.45, 5.45]))
        ax.xaxis.set_minor_locator(MinorLocator())
        ticks = ax.xaxis.minor.locator()
        counts = np.histogram(ticks, [0, 0.05, 0.45, 1.45, 5.45])[0]
        np.testing.assert_array_equal(counts, [4, 3, 2, 1])


class TestAxisLabels:
    """The numbers around the edge and along the real axis."""

    @pytest.mark.parametrize("grid", ["impedance", "admittance"])
    def test_labels_are_at_their_values(self, chart, grid):
        """Each label is where its value would be plotted."""
        count = 0
        for text in chart(grid=grid).texts:
            if "Ω" in text.get_text() or text.get_text() in "0∞":
                continue
            value = complex(text.get_text())
            z = 1 / value if grid == "admittance" else value
            assert complex(*text.get_position()) == pytest.approx(z, rel=1e-5)
            count += 1
        assert count > 15

    def test_capacitive_side_of_an_admittance_chart(self, chart):
        """A capacitor has positive susceptance but is in the bottom half, as on an impedance chart."""
        (label,) = [text for text in chart(grid="admittance").texts if text.get_text() == "1j"]
        assert label.get_position() == pytest.approx((0, -1))
        assert label.get_verticalalignment() == "top"


class TestGrid:
    """The lines of the grid."""

    @staticmethod
    def redraw(ax, *args, **kwargs):
        """Draw a grid and return only its lines, as normalized impedances."""
        before = len(ax.lines)
        ax.grid(*args, **kwargs)
        return [np.array(line.get_xdata()) + 1j * np.array(line.get_ydata()) for line in ax.lines[before:]]

    def test_thresholds(self, chart):
        """A threshold is a number or a distance, for one or both directions."""
        ax = chart()
        assert ax._split_threshold(50) == (0.05, 0.05)
        assert ax._split_threshold((50, 100)) == (0.05, 0.1)
        one, two = ax._split_threshold(("1mm", "2mm"))
        assert two == pytest.approx(2 * one)
        # the whole diameter is 2
        diameter = ax.get_window_extent().width * 2 * ax._get_key("axes.radius") / ax.figure.dpi * 25.4
        assert ax._split_threshold(f"{diameter}mm")[0] == pytest.approx(2)

    @pytest.mark.parametrize("grid", ["impedance", "admittance"])
    @pytest.mark.parametrize("fancy", [True, False])
    def test_lines_are_where_the_ticks_are(self, chart, grid, fancy):
        """There is a circle for each real tick, and an arc for each imaginary tick."""
        ax = chart(**{"grid.fancy": fancy, "grid.Z.minor.enable": False})
        ax.update_scParams({"grid.Y.major.enable": True})
        lines = self.redraw(ax, grid)
        if grid == "admittance":
            lines = [1 / z for z in lines]
        drawn = {round(z[0].real, 6) for z in lines if np.ptp(z.real) < 1e-6 * abs(z[0])}
        ticks = ax.xaxis.get_majorticklocs()
        assert {round(x, 6) for x in ticks if 1e-6 < x < 1e6} <= drawn

    def test_fancy_lines_are_shorter(self, chart):
        """Lines stop where they would be too close to each other."""
        spans = {}
        for fancy in (True, False):
            ax = chart(**{"grid.fancy": fancy})
            spans[fancy] = [np.abs(np.diff(moebius_transform(z))).sum() for z in self.redraw(ax)]
        assert sum(spans[True]) < sum(spans[False])

    def test_style(self, chart):
        """The style can be changed for one grid."""
        ax = chart()
        before = len(ax.lines)
        ax.grid("impedance", color="red")
        assert {line.get_color() for line in ax.lines[before:]} == {"red"}

    def test_style_without_dashes(self, chart):
        """Minor lines do not need a dash pattern."""
        ax = chart()
        assert "dashes" in ax._get_grid_style("impedance", "minor")
        del ax.scParams["grid.Z.minor.dashes"]
        assert "dashes" not in ax._get_grid_style("impedance", "minor")

    @pytest.mark.parametrize("name", ["Z", "Y"])
    @pytest.mark.parametrize("fancy", [True, False])
    def test_number_of_divisions(self, chart, name, fancy):
        """More divisions make more minor lines."""
        counts = []
        for divisions in (1, 3):
            style = {f"grid.{name}.minor.{part}.divisions": divisions for part in ("real", "imag")}
            grid = "impedance" if name == "Z" else "admittance"
            counts.append(len(chart(grid=grid, **style, **{"grid.fancy": fancy}).lines))
        assert counts[0] < counts[1]

    def test_no_ticks(self, chart):
        """Without major ticks there are no lines."""
        ax = chart(grid="both")
        ax.xaxis.set_major_locator(NullLocator())
        ax.yaxis.set_major_locator(NullLocator())
        ax.update_scParams({"grid.fancy": False})
        assert self.redraw(ax, "both") == []

    @pytest.mark.parametrize("ticks", [[-5, 0, 1], [-1, 0, 5], [0, 1]])
    def test_ticks_that_are_not_symmetric(self, chart, ticks):
        """Then no lines are shortened, and the minor ticks come from the locators."""
        ax = chart(grid="both")
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        with pytest.raises(ValueError, match="symmetric"):
            ax._check_fancy(np.array(ticks))
        x, y = ax.xaxis.get_majorticklocs(), np.array(ticks)
        assert ax._compute_major_ranges(x, y, 10) == ([None] * len(x), [None] * len(y))
        _, minor = ax._compute_minor_ticks(x, y, None, None, 10)
        np.testing.assert_array_equal(minor, ax.yaxis.minor.locator())
        assert self.redraw(ax, "both")

    def test_no_minor_lines_near_infinity(self, chart):
        """Many divisions of an infinite interval would give lines at the right edge."""
        divisions = {f"grid.Z.minor.{part}.divisions": 20 for part in ("real", "imag")}
        ax = chart(**divisions, **{"grid.fancy": False})
        ax.yaxis.set_major_locator(FixedLocator([0, SC_INFINITY]))
        assert max(ax.xaxis.minor.locator()) > 0.9 * SC_INFINITY
        assert max(ax.yaxis.minor.locator()) > 0.9 * SC_INFINITY
        x, y = zip(*[(z[0].real, z[0].imag) for z in self.redraw(ax)])
        assert max(x) < 0.9 * SC_INFINITY and max(y) < 0.9 * SC_INFINITY

    def test_minor_lines_inherit_the_shorter_range(self, chart):
        """A minor line is as long as the shorter of its neighbors."""
        ax = chart()
        real, imag = ax._inherit_major_ranges(
            np.array([0.5, 1.5, 2.5, 3.5, 9]),
            np.array([0.5, 1.5, 2.5, 3.5, 9]),
            np.arange(5),
            np.arange(5),
            [None, (-3, 3), (-2, 2), None, None],
            [None, (0, 3), (0, 2), None, None],
        )
        assert real == [(-3, 3), (-2, 2), (-2, 2), None, None]
        assert imag == [(0, 3), (0, 2), (0, 2), None, None]
