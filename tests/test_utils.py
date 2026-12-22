"""Tests of the functions in pysmithchart.utils."""

import numpy as np
import pytest

from pysmithchart import NORM_Y_DOMAIN, NORM_Z_DOMAIN, R_DOMAIN, Y_DOMAIN, Z_DOMAIN, utils
from pysmithchart.constants import SC_INFINITY


@pytest.mark.parametrize(
    "domain, name",
    [
        (R_DOMAIN, "R_DOMAIN"),
        (Z_DOMAIN, "Z_DOMAIN"),
        (Y_DOMAIN, "Y_DOMAIN"),
        (NORM_Z_DOMAIN, "NORM_Z_DOMAIN"),
        (NORM_Y_DOMAIN, "NORM_Y_DOMAIN"),
        ("other", "Unknown"),
    ],
)
def test_domain_names(domain, name):
    """Each name starts with the name of its constant."""
    assert utils.get_domain_name(domain).split()[0] == name


def test_validate_domain():
    """Only the five domains are accepted."""
    assert utils.validate_domain(Z_DOMAIN) == Z_DOMAIN
    with pytest.raises(ValueError, match="Invalid domain"):
        utils.validate_domain("other")


class TestReflection:
    """VSWR, reflection coefficients, and loads."""

    def test_vswr_and_gamma_are_inverses(self):
        """VSWR = 3 is |Gamma| = 0.5, and converting back gives the same values."""
        assert utils.vswr_to_gamma_mag(3) == 0.5
        assert utils.calc_vswr_from_gamma(0.5) == 3
        vswr = [1, 1.5, 10]
        np.testing.assert_allclose(utils.calc_vswr_from_gamma(utils.vswr_to_gamma_mag(vswr)), vswr)

    def test_vswr_of_a_load(self):
        """For real loads the VSWR is the ratio of the impedances."""
        assert utils.calc_vswr(50, 100) == pytest.approx(2)
        assert utils.calc_vswr(50, 25) == pytest.approx(2)
        assert utils.calc_vswr(50, 50) == 1

    def test_load_and_gamma_are_inverses(self):
        """The load is recovered from its reflection coefficient."""
        assert utils.calc_gamma(50, 150) == 0.5
        assert utils.calc_load(75, utils.calc_gamma(75, 30 - 40j)) == pytest.approx(30 - 40j)

    @pytest.mark.parametrize("function", [utils.calc_vswr, utils.calc_gamma, utils.calc_load])
    def test_zero_reference_impedance(self, function):
        """The reference impedance cannot be zero."""
        with pytest.raises(ValueError, match="non-zero"):
            function(0, 0.5)

    def test_impossible_values(self):
        """VSWR is at least 1, and a passive load has 0 <= |Gamma| < 1."""
        with pytest.raises(ValueError, match="VSWR"):
            utils.vswr_to_gamma_mag([2, 0.9])
        for gamma in (-0.1, 1):
            with pytest.raises(ValueError, match="magnitude"):
                utils.calc_vswr_from_gamma(gamma)


class TestComplexToString:
    """Formatting complex numbers."""

    @pytest.mark.parametrize(
        "z, digits, expected",
        [
            (1.5 + 2j, 3, "1.5 + 2j"),
            (1.5 - 2.25j, 3, "1.5 - 2.25j"),
            (100 + 0j, 0, "100"),
            (3 + 1e-9j, 3, "3"),
            (1e-9 - 4j, 3, "- 4j"),
            (np.pi + 0j, 2, "3.14"),
        ],
    )
    def test_scalars(self, z, digits, expected):
        """Trailing zeros and negligible parts are left out."""
        assert utils.cs(z, digits).split() == expected.split()

    def test_array(self):
        """Every element is included."""
        assert utils.cs(np.array([1 + 1j, 2 + 0j]), 2).split() == ["1", "+", "1j", "2"]

    def test_options(self):
        """Zeros can be kept, and parentheses added."""
        text = utils.cs_scalar(1 + 2j, 2, parens=True, trim_zeros=False)
        assert text[0] == "(" and text[-1] == ")"
        assert complex(text.replace(" ", "")) == 1 + 2j
        assert "1.00" in text and "2.00j" in text


class TestXY:
    """Conversion between complex numbers and x, y."""

    def test_xy_to_z(self):
        """Pairs, arrays, and rows all give complex numbers."""
        assert utils.xy_to_z(1 + 2j) == 1 + 2j
        assert utils.xy_to_z(1, 2) == 1 + 2j
        np.testing.assert_array_equal(utils.xy_to_z([1j, 2]), [1j, 2])
        np.testing.assert_array_equal(utils.xy_to_z([1, 2], [3, 4]), [1 + 3j, 2 + 4j])
        np.testing.assert_array_equal(utils.xy_to_z([[1, 2], [3, 4]]), [1 + 3j, 2 + 4j])

    def test_empty_strings_are_zero(self):
        """Empty strings, which a line may contain, count as zero."""
        np.testing.assert_array_equal(utils.xy_to_z([["1.0"], [""]]), [1])

    @pytest.mark.parametrize(
        "args, message",
        [
            ((np.zeros((3, 2)),), "shape"),
            ((np.zeros((2, 2, 2)),), "too many dimensions"),
            (([1, 2], [3]), "don't match"),
            ((1, 2, 3), "not a valid"),
        ],
    )
    def test_xy_to_z_errors(self, args, message):
        """Other shapes are rejected."""
        with pytest.raises(ValueError, match=message):
            utils.xy_to_z(*args)

    @pytest.mark.parametrize(
        "z, x, y",
        [
            (1 + 2j, 1, 2),
            (3, 3, 0),
            ([1 + 2j, 3], [1, 3], [2, 0]),
            ([1.0, 2.0], [1, 2], [0, 0]),
            ([[1, 2], [3, 4]], [1, 2], [3, 4]),
        ],
    )
    def test_z_to_xy(self, z, x, y):
        """Real and imaginary parts are separated."""
        got_x, got_y = utils.z_to_xy(z)
        np.testing.assert_array_equal(got_x, x)
        np.testing.assert_array_equal(got_y, y)

    @pytest.mark.parametrize("shape", [(3, 2), (2, 2, 2)])
    def test_z_to_xy_errors(self, shape):
        """Other shapes are rejected."""
        with pytest.raises(ValueError, match="nput array must"):
            utils.z_to_xy(np.zeros(shape))

    def test_split_complex(self):
        """The two parts are returned as a list."""
        assert utils.split_complex(1 + 2j) == [1, 2]


class TestMoebius:
    """The transform between impedance and reflection coefficient."""

    def test_special_points(self):
        """Short, match, and open are at -1, 0, and 1."""
        np.testing.assert_allclose(utils.moebius_transform(np.array([0, 1, 1e12])), [-1, 0, 1], atol=1e-9)
        assert utils.moebius_transform(50, norm=50) == 0

    def test_poles(self):
        """Values that would be infinite are replaced."""
        assert utils.moebius_transform(np.complex128(-1)) == np.inf
        assert utils.moebius_transform(np.array([-1 + 0j]))[0] == np.inf
        assert utils.moebius_inverse_transform(np.complex128(np.inf)) == SC_INFINITY
        assert utils.moebius_inverse_transform(1).real > 1e7

    def test_inverse(self):
        """The inverse recovers the impedance."""
        z = np.array([0.2, 1 + 1j, 3 - 2j])
        np.testing.assert_allclose(utils.moebius_inverse_transform(utils.moebius_transform(z)), z)


def test_angles_and_wavelengths():
    """Half a wavelength is one turn around the chart."""
    assert utils.lambda_to_rad(0.5) == pytest.approx(2 * np.pi)
    assert utils.rad_to_lambda(2 * np.pi) == pytest.approx(0.5)
    assert utils.ang_to_c(np.pi / 2, 3) == pytest.approx(3j)


class TestMinorDivider:
    """Choosing the number of divisions between major grid lines."""

    @staticmethod
    def choose(p0, p1, candidates, threshold=0, **kwargs):
        """Choose a divider for a uniform scale."""
        return utils.choose_minor_divider(p0, p1, candidates, threshold, lambda p: p, **kwargs)

    def test_spacing_limits_the_divisions(self):
        """The spacing must be more than the threshold, or the fewest divisions are used."""
        assert self.choose(0, 1, [1, 2, 5, 10], 0.15) == 5
        assert self.choose(0, 1, [2, 5], 10) == 2

    def test_nice_steps_are_preferred(self):
        """Steps of 0.5 are better than steps of 1/3, unless told otherwise."""
        assert self.choose(0, 1, [2, 3]) == 2
        assert self.choose(0, 1, [2, 3], prefer_nice=False) == 3

    def test_aligned_steps_are_preferred(self):
        """From 1 to 3, steps of 1 meet both ends but steps of 2/3 do not."""
        assert self.choose(1, 3, [2, 3], prefer_nice=False) == 2
        assert self.choose(1, 3, [2, 3], prefer_nice=False, prefer_aligned=False) == 3

    def test_max_divisions(self):
        """Larger candidates are ignored."""
        assert self.choose(0, 1, [1, 2, 5], max_divisions=2) == 2
        assert self.choose(0, 1, [5], max_divisions=2) == 2

    def test_errors(self):
        """The interval and candidates must make sense."""
        with pytest.raises(ValueError, match="greater"):
            self.choose(1, 1, [2])
        with pytest.raises(ValueError, match="positive"):
            self.choose(0, 1, [0, -2])


@pytest.mark.parametrize(
    "value, scale, unit",
    [
        (2, 1e-3, "mH"),
        (3, 1e-6, "µH"),
        (4, 1e-9, "nH"),
        (2, 1e-3, "mF"),
        (3, 1e-6, "µF"),
        (4, 1e-9, "nF"),
        (5, 1e-12, "pF"),
    ],
)
def test_reactance_to_component(value, scale, unit):
    """The component that made the reactance is found, in convenient units."""
    omega = 2 * np.pi * 1e3
    name, reactance = "Inductor", omega * value * scale
    if unit[-1] == "F":
        name, reactance = "Capacitor", -1 / reactance
    assert utils.reactance_to_component(reactance, 1e3) == (name, pytest.approx(value), unit)


def test_no_reactance_needs_no_component():
    """Zero reactance is neither."""
    assert utils.reactance_to_component(0, 1e3)[0] == "None"
