CHANGELOG
=========

0.9.1 (2026-12-24)
------------------
* fix the DOI in ``CITATION.cff``, which was for a different package
* redraw the README images with the code in the README, using ``make readme``; the first one plotted reflection coefficients as impedances
* run all of the tests on GitHub, instead of only ``tests/test_simple.py``
* test on Linux for each push, and on Linux, macOS, and Windows before a release, with the same workflow files as other packages
* measure test coverage and show it in the README
* restyle the README badges
* add tests of the values and positions that are calculated, and require 100% coverage
* fix ``Y_DOMAIN``, ``NORM_Y_DOMAIN``, and the admittance grid, which were upside down: an admittance is now at the same point as its impedance, with positive susceptance in the bottom half; remove any ``np.conjugate()`` or sign change that was used to correct for this
* fix the path of the second stub in the double-stub example in ``docs/07_impedance_matching.ipynb``
* fix infinite impedance and zero admittance, which are now on the right edge of the chart instead of at the center, and infinite admittance, which is now on the left edge
* fix ``reactance_to_component()`` for values of 1 mH, 1 mF, or more, which were 1000 times too large, with inductors called capacitors
* fix ``plot_rotation_path()``, which turned toward the wrong side of the chart when the end was just below the negative real axis
* fix ``plot_constant_resistance(0)`` and ``plot_constant_conductance(0)``, which drew nothing
* fix ``interpolate`` for two or three points, which failed, and ``interpolate=True``, which ignored ``plot.default.interpolation``
* fix ``legend()``, which ignored a list of labels and failed when given handles
* fix ``text(z, "label", NORM_Y_DOMAIN)``, which ignored the domain
* fix fancy grids with imaginary ticks that are not symmetric
* accept ``grid="Impedance"`` in upper or lower case, like the other grids
* fix the name of ``NORM_Y_DOMAIN`` in ``get_domain_name()``
* fix the second example in the README, which used an invalid name for ``grid.Z.minor.enable``
* moved Makefile workflows to ``uv run`` wrappers for dev/docs/lite
* require Python 3.11 or later, and support Python 3.15
* move the Makefile targets shared with other packages to ``common.mk``
* ``make pylint-check``, ``yaml-check``, and ``rst-check`` now fail when they find a problem
* add ``make black``, ``coverage``, ``html-check``, ``lite-check``, ``dist-check``, ``release-check``, ``update-notebooks``, and ``wheel-test-X.Y``, and run the checks in ``make rcheck`` in parallel
* add ``make citation`` and remove the citation workflow, so that a tagged release contains its own citation
* publish to PyPI only from a tag, after testing the built wheel
* replace ``tests/test_all_notebooks.py``, which was GPL-licensed, with a simpler MIT-licensed one, and test the notebooks in parallel
* write the changelog as valid GitHub Markdown, so that it can be pasted into a release
* fix the Changelog link shown on PyPI
* updated docs and lite optional dependency ranges in ``pyproject.toml``

0.9.0 (2026-01-29)
------------------
* added admittance grids
* much clearer support for domains for data
* added ``NORM_Z_DOMAIN`` and ``NORM_Y_DOMAIN``
* Renovation of jupyter notebooks for documentation
* added ``scatter()``
* improved ``text()``
* improved ``annotate()``
* added ``plot_constant_resistance``
* added ``plot_constant_reactance``
* added ``plot_constant_susceptance``
* added ``plot_constant_conductance``
* added ``plot_vswr``
* added ``plot_rotation_path``
* rationalized internal names

0.5.0 (2026-01-29)
------------------
* ``__init__.py`` is only source of version
* ``pyproject.toml`` is only source of package requirements
* update ``.readthedocs.yaml``
* update ``docs/conf.py``
* update github actions
* move ``jupyter_lite_config.json`` to pysmithchart folder
* improve README

0.4.1 (2025-11-24)
------------------
* fixing pypi deployment

0.4.0 (2025-11-16)
------------------
* added jupyterlite support
* improved readme
* simplified ``MANIFEST.in``
* use venv to build and test
* use ``requirements-dev.txt``
* Makefile has many more targets
* remove unnecessary files from pypi distributions

0.3.0 (2025-02-05)
------------------
* changed name to pysmithchart
* fix bitrot so it works with current python and matplotlib
* address deprecation warnings
* add ability to set colors for real and imaginary grids
* add docstrings to most functions
* refactor into multiple files
* standardize formatting using black
* add test cases from various people who have forked pysmithplot
* packaged for release on pypi
* added documentation on readthedocs

0.2.0 (2016-07-26)
------------------
* last release of pySmithPlot by @vMeijin
* Support for Python 3
* improved grid generation algorithm
* ``plot()`` now also handles also single numbers and purely real data
* ``plot()`` can now interpolate lines between points or generate an equidistant spacing
* changed handling of input data and renormalization; now the actual domain (S,Z,Y-Parameter) can be specified when calling ``plot()``
* changed behaviour for normalization and placement of the label
* added some parameter checks
* removed default matplotlib settings
* renamed some parameters to improve consistency
* fixed issues with Unicode symbols
* fixed issues with grid generation
* fixed issues with axis label display and placement
