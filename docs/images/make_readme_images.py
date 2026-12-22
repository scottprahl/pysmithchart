"""Generate the images in README.rst, using the code in README.rst.

The SVG files have no date and fixed ids, so they only change when a figure does.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from pysmithchart import R_DOMAIN

IMAGES = Path(__file__).resolve().parent


def save(name):
    """Save the current figure."""
    plt.savefig(IMAGES / name, metadata={"Date": None})
    plt.close()
    print(f"wrote {IMAGES / name}")


def reflection_coefficients():
    """First example in the Quick Start section."""
    S = [0.5 + 0.3j, -0.2 - 0.1j]

    plt.figure(figsize=(6, 6))
    plt.subplot(1, 1, 1, projection="smith")
    plt.plot(S, domain=R_DOMAIN, marker="o", markersize=10, label="S₁₁")
    plt.legend()
    plt.title("Reflection Coefficients")
    save("readme_fig1.svg")


def impedances():
    """Second example in the Quick Start section."""
    ZL = [30 + 30j, 50 + 50j, 100 + 100j]

    sc = {"grid.Z.minor.enable": True}
    plt.figure(figsize=(6, 6))
    plt.subplot(1, 1, 1, projection="smith", Z0=200, **sc)
    plt.plot(ZL, "b-o", markersize=10, label="Load Impedance")
    plt.legend()
    plt.title("Impedances with Z₀ = 200Ω")
    save("readme_fig2.svg")


def arrows():
    """Image at the top, which has no code in README.rst."""
    ZL = [40 + 20j, 60 + 80j, 90 + 30j]

    plt.figure(figsize=(6, 6))
    plt.subplot(1, 1, 1, projection="smith")
    plt.plot(ZL, arrow=True)
    plt.title("Arrows")
    save("readme_fig3.svg")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    plt.rcParams["svg.hashsalt"] = "pysmithchart"
    reflection_coefficients()
    impedances()
    arrows()
