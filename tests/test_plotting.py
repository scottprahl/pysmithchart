# pylint: disable=protected-access
"""Tests of the plotting methods, using the positions of what they draw."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pysmithchart import NORM_Y_DOMAIN, NORM_Z_DOMAIN, R_DOMAIN
from pysmithchart.utils import moebius_inverse_transform, moebius_transform


@pytest.fixture(name="ax")
def fixture_ax():
    """Create a Smith chart."""
    yield plt.figure().add_subplot(projection="smith")
    plt.close("all")


def impedance(line):
    """Return the normalized impedances of a line."""
    return np.asarray(line.get_xdata()) + 1j * np.asarray(line.get_ydata())


def reflection(line):
    """Return the reflection coefficients of a line."""
    return moebius_transform(impedance(line))


def polar(magnitude, degrees):
    """Return the normalized impedance for a reflection coefficient."""
    return complex(moebius_inverse_transform(magnitude * np.exp(1j * np.radians(degrees))))


class TestPlot:
    """Arguments of plot()."""

    @pytest.mark.parametrize(
        "args, expected",
        [
            ((50 + 100j,), [1 + 2j]),
            (([50 + 100j, 25],), [1 + 2j, 0.5]),
            ((50,), [1]),
            (([50, 100],), [1, 2]),
            ((50, 100), [1 + 2j]),
            (([50, 100], [25, 50]), [1 + 0.5j, 2 + 1j]),
            (([50, 100], "r-"), [1, 2]),
        ],
    )
    def test_ways_to_give_data(self, ax, args, expected):
        """Complex numbers, real numbers, and x and y all work."""
        (line,) = ax.plot(*args)
        np.testing.assert_allclose(impedance(line), expected)

    def test_default_marker(self, ax):
        """Points have a marker unless there is a format."""
        assert ax.plot([50, 60])[0].get_marker() == "o"
        assert ax.plot([50, 60], "r-")[0].get_marker() == "None"

    def test_zorder(self, ax):
        """Later lines are on top, unless the order is given."""
        first, second = ax.plot([50])[0], ax.plot([50])[0]
        assert second.get_zorder() > first.get_zorder()
        assert ax.plot([50], zorder=9)[0].get_zorder() == 9
        assert ax.scatter(50).get_zorder() > second.get_zorder()
        assert ax.scatter(50, zorder=9).get_zorder() == 9

    def test_unusable_data(self, ax):
        """Ragged lists are errors, and None is an empty point as in matplotlib."""
        with pytest.raises(ValueError):
            ax.plot([[1], [1, 2]])
        assert np.all(np.isnan(np.asarray(ax.plot(None)[0].get_xdata(), dtype=float)))


class TestInterpolation:
    """Extra points between the data."""

    data = np.array([0.5, 1 + 1j, 2 - 1j, 3 + 0.5j, 0.2j])

    @pytest.mark.parametrize("count", [2, 3, 4, 5])
    def test_given_points_are_kept(self, ax, count):
        """Two points are added in each interval, even when there are few points."""
        data = self.data[:count]
        (line,) = ax.plot(data, domain=NORM_Z_DOMAIN, interpolate=2)
        z = impedance(line)
        assert len(z) == 3 * (count - 1) + 1
        np.testing.assert_allclose(z[::3], data, atol=1e-9)

    def test_default_number(self, ax):
        """With True, the number of points comes from the settings."""
        ax.update_scParams({"plot.default.interpolation": 7})
        assert len(ax.plot(self.data, domain=NORM_Z_DOMAIN, interpolate=True)[0].get_xdata()) == 8 * 4 + 1

    def test_single_point(self, ax):
        """Nothing can be added to one point."""
        np.testing.assert_allclose(impedance(ax.plot(1 + 1j, domain=NORM_Z_DOMAIN, interpolate=3)[0]), [1 + 1j])

    def test_equidistant_points(self, ax):
        """The number of points is given, or is the same as in the data."""
        for equipoints, expected in ((20, 20), (True, 5)):
            (line,) = ax.plot(self.data, domain=NORM_Z_DOMAIN, equipoints=equipoints)
            assert len(line.get_xdata()) == expected
            np.testing.assert_allclose(impedance(line)[[0, -1]], self.data[[0, -1]], atol=1e-9)

    def test_markers_stay_on_the_data(self, ax):
        """The marker spacing is changed to allow for the new points."""
        assert ax.plot(self.data, interpolate=2, markevery=1)[0].get_markevery() == 3
        (line,) = ax.plot(self.data, interpolate=2, markevery=[0, 2])
        np.testing.assert_array_equal(line.get_markevery(), [0, 6])

    def test_errors(self, ax):
        """The options cannot be combined, and the default must not be negative."""
        with pytest.raises(ValueError, match="equidistant"):
            ax.plot(self.data, interpolate=2, equipoints=5)
        ax.update_scParams({"plot.default.interpolation": -1})
        with pytest.raises(ValueError, match="positive"):
            ax.plot(self.data, interpolate=True)


class TestArrows:
    """Arrows on lines."""

    @pytest.fixture(name="line")
    def fixture_line(self, ax):
        """Create a line with three points."""
        return ax.plot([1, 2 + 1j, 3], domain=NORM_Z_DOMAIN)[0]

    @pytest.mark.parametrize(
        "arrow, ends",
        [
            (True, [(3, 0)]),
            ("end", [(3, 0)]),
            ("start", [(2, 1)]),
            ("both", [(2, 1), (3, 0)]),
            ({}, []),
            ({"size": 9}, [(3, 0)]),
            ({"position": "both", "offset": 2}, [(3, 0), (3, 0)]),
            ({"position": "both", "offset": 5}, []),
            (None, []),
            (7, []),
        ],
    )
    def test_positions(self, ax, line, arrow, ends):
        """Arrows point along the line, unless there are too few points."""
        assert [arrow.xy for arrow in ax._add_arrows_to_line(line, arrow)] == ends

    def test_style(self, ax, line):
        """The arrow looks like its line."""
        (arrow,) = ax._add_arrows_to_line(line, {"size": 9, "style": "-|>"})
        assert arrow.arrowprops["mutation_scale"] == 9
        assert arrow.arrowprops["arrowstyle"] == "-|>"
        assert arrow.arrowprops["color"] == line.get_color()

    def test_one_point(self, ax):
        """A point has no direction."""
        assert ax._add_arrows_to_line(ax.plot([1])[0], True) == []

    def test_plot(self, ax):
        """The option of plot() adds the arrows."""
        before = len(ax.texts)
        ax.plot([50, 60], arrow="both")
        assert len(ax.texts) == before + 2


class TestText:
    """Positions of text and annotations."""

    def test_complex_position(self, ax):
        """The domain can be the third argument."""
        assert ax.text(100 + 50j, "a").get_position() == (2, 1)
        assert ax.text(2 + 1j, "a", NORM_Z_DOMAIN).get_position() == (2, 1)
        assert ax.text(2 + 0j, "a", NORM_Y_DOMAIN).get_position() == (0.5, 0)
        assert ax.text(100 + 50j, "a", "other").get_position() == (2, 1)

    @pytest.mark.parametrize("args, message", [((1j,), "text string"), ((1,), "both x and y"), ((1, 2), "text string")])
    def test_missing_arguments(self, ax, args, message):
        """The position and the text are both needed."""
        with pytest.raises(ValueError, match=message):
            ax.text(*args)

    def test_annotation_coordinates(self, ax):
        """Only data coordinates are converted."""
        note = ax.annotate("a", (100, 50), xytext=(50, 0))
        assert note.xy == (2, 1) and note.get_position() == (1, 0)
        note = ax.annotate("a", (100, 50), xytext=(5, 6), textcoords="offset points")
        assert note.xy == (2, 1) and note.get_position() == (5, 6)
        note = ax.annotate("a", (0.2, 0.3), xytext=(100, 50), xycoords="axes fraction", textcoords="data")
        assert note.xy == (0.2, 0.3) and note.get_position() == (2, 1)


class TestLegend:
    """Choosing the entries of a legend."""

    @staticmethod
    def labels(legend):
        """Return the text of a legend."""
        return [text.get_text() for text in legend.get_texts()]

    def test_duplicates_are_removed(self, ax):
        """Each label appears once."""
        lines = [ax.plot([50], label=label)[0] for label in ("a", "b", "a")]
        assert self.labels(ax.legend()) == ["a", "b"]
        assert self.labels(ax.legend(["x", "y", "z"])) == ["x", "y", "z"]
        assert self.labels(ax.legend(handles=lines[1:], labels=["p", "q"])) == ["p", "q"]
        assert self.labels(ax.legend(handles=lines[1:2])) == ["b"]

    def test_opacity(self, ax):
        """The legend hides the grid, unless told otherwise."""
        ax.plot([50], label="a")
        assert ax.legend().get_frame().get_alpha() == 1
        assert ax.legend(framealpha=0.5).get_frame().get_alpha() == 0.5


class TestConstantCurves:
    """Curves with one constant quantity."""

    @pytest.mark.parametrize("value", [0, 0.5, 1, 2 + 5j])
    @pytest.mark.parametrize("name", ["resistance", "conductance"])
    def test_circles(self, ax, name, value):
        """The circle for r has radius 1/(1+r) and touches the right edge; for g it is the left edge."""
        (line,) = getattr(ax, f"plot_constant_{name}")(value)
        gamma = reflection(line)
        r, side = np.real(value), 1 if name == "resistance" else -1
        np.testing.assert_allclose(np.abs(gamma - side * r / (1 + r)), 1 / (1 + r), rtol=1e-6)
        assert np.ptp(gamma.imag) == pytest.approx(2 / (1 + r), rel=0.01)

    @pytest.mark.parametrize("value", [0.5, -2, 9 + 1j])
    @pytest.mark.parametrize("name", ["reactance", "susceptance"])
    def test_arcs(self, ax, name, value):
        """Only the imaginary part is used, and it is the same everywhere."""
        (line,) = getattr(ax, f"plot_constant_{name}")(value)
        z = impedance(line)
        if name == "susceptance":
            z = 1 / z
        np.testing.assert_allclose(z.imag, np.imag(value) if np.iscomplexobj(value) else value)
        np.testing.assert_allclose(z.real[[0, -1]], [0.01, 10])

    @pytest.mark.parametrize("limits", [(-1, 2), (5 - 1j, 7 + 2j)])
    @pytest.mark.parametrize("name", ["resistance", "conductance"])
    @pytest.mark.parametrize("value", [0, 0.5])
    def test_part_of_a_circle(self, ax, name, limits, value):
        """The curve goes from one limit to the other."""
        (line,) = getattr(ax, f"plot_constant_{name}")(value, range=limits)
        z = impedance(line)[[0, -1]]
        if name == "conductance":
            z = 1 / z
        np.testing.assert_allclose(z, [value - 1j, value + 2j], atol=1e-9)

    @pytest.mark.parametrize("name", ["reactance", "susceptance"])
    def test_part_of_an_arc(self, ax, name):
        """The curve goes from one limit to the other."""
        (line,) = getattr(ax, f"plot_constant_{name}")(1, range=(1, 3 + 9j), num_points=5)
        z = impedance(line)
        if name == "susceptance":
            z = 1 / z
        np.testing.assert_allclose(z, [1 + 1j, 1.5 + 1j, 2 + 1j, 2.5 + 1j, 3 + 1j])

    @pytest.mark.parametrize(
        "name", ["constant_resistance", "constant_reactance", "constant_conductance", "constant_susceptance", "vswr"]
    )
    def test_format_and_arrow(self, ax, name):
        """A format and an arrow can be given."""
        before = len(ax.texts)
        (line,) = getattr(ax, f"plot_{name}")(2, "r--", arrow="end")
        assert line.get_color() == "r" and line.get_linestyle() == "--"
        assert len(ax.texts) == before + 1

    def test_vswr(self, ax):
        """VSWR = 3 is a circle with radius 0.5, or part of one."""
        gamma = reflection(ax.plot_vswr(3)[0])
        np.testing.assert_allclose(np.abs(gamma), 0.5)
        assert gamma[0] == pytest.approx(gamma[-1])
        gamma = reflection(ax.plot_vswr(3, angle_range=(0, 90))[0])
        np.testing.assert_allclose(gamma[[0, -1]], [0.5, 0.5j], atol=1e-9)
        with pytest.raises(ValueError, match="VSWR"):
            ax.plot_vswr(0.5)


class TestRotationPath:
    """Paths from one impedance to another."""

    @pytest.mark.parametrize(
        "start, end, turn", [(10, 80, 70), (80, 10, -70), (170, -170, 20), (-170, 170, -20), (-60, 60, 120)]
    )
    def test_same_vswr(self, ax, start, end, turn):
        """There is one arc, and it goes the short way around."""
        (line,) = ax.plot_rotation_path(polar(0.4, start), polar(0.4, end), domain=NORM_Z_DOMAIN)
        gamma = reflection(line)
        np.testing.assert_allclose(np.abs(gamma), 0.4)
        assert np.degrees(np.sum(np.angle(gamma[1:] / gamma[:-1]))) == pytest.approx(turn)

    @pytest.mark.parametrize(
        "start, end, corner",
        [(60, 30, 0.7), (60, -30, 0.7), (60, 170, -0.7), (100, -170, -0.7), (-100, -170, -0.7), (-100, 170, -0.7)],
    )
    def test_different_vswr(self, ax, start, end, corner):
        """The path rotates to the side of the real axis that is closer to the end, then goes there."""
        first, second = ax.plot_rotation_path(polar(0.7, start), polar(0.3, end), domain=NORM_Z_DOMAIN)
        first, second = reflection(first), reflection(second)
        np.testing.assert_allclose(np.abs(first), 0.7)
        assert np.abs(np.sum(np.angle(first[1:] / first[:-1]))) < np.pi
        assert first[-1] == pytest.approx(corner) and second[0] == pytest.approx(corner)
        assert second[-1] == pytest.approx(moebius_transform(polar(0.3, end)))

    def test_ways_to_give_impedance(self, ax):
        """Pairs and real numbers are the same as complex numbers, in ohms by default."""
        expected = reflection(ax.plot_rotation_path(100 + 50j, 60 + 0j)[1])
        np.testing.assert_allclose(reflection(ax.plot_rotation_path((100, 50), (60, 0))[1]), expected)
        np.testing.assert_allclose(reflection(ax.plot_rotation_path((100, 50), 60)[1]), expected)
        assert reflection(ax.plot_rotation_path(100, 60)[0])[0] == pytest.approx(1 / 3)

    def test_match_is_reached_from_the_right(self, ax):
        """The center has no angle, so the positive real axis is used."""
        first, second = ax.plot_rotation_path(polar(0.7, 60), 1, domain=NORM_Z_DOMAIN)
        assert reflection(first)[-1] == pytest.approx(0.7)
        assert reflection(second)[-1] == pytest.approx(0, abs=1e-9)

    def test_format_and_label(self, ax):
        """Both parts have the format, but only one has the label."""
        lines = ax.plot_rotation_path(polar(0.7, 60), 1, "r--", domain=NORM_Z_DOMAIN, label="path")
        assert [line.get_color() for line in lines] == ["r", "r"]
        assert [line.get_label() == "path" for line in lines] == [True, False]
        (line,) = ax.plot_rotation_path(0.4j, 0.4, "g-", domain=R_DOMAIN)
        assert line.get_color() == "g"
