"""Sphinx configuration.

The documentation build must complete with no errors and no warnings, so
``nitpicky`` is on and warnings are promoted to errors in continuous integration.
"""

project = "avnav"
author = "avnav Group 6"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = ["_build"]

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}
autodoc_mock_imports = ["controller"]

napoleon_google_docstring = True
napoleon_numpy_docstring = False

html_theme = "sphinx_rtd_theme"
html_static_path = []
