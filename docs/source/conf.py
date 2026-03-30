# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'TopoCellGeneration'
copyright = '2026, FriedParrot'
author = 'FriedParrot'
release = '1.0.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'myst_parser',
    'sphinx.ext.ifconfig'
]

def setup(app):
    app.add_config_value('include_private', False, 'env')  # Default OFF

autodoc_mock_imports = [
    "cadquery",
    "gmsh",
    "cellgen.top",
    "microgen",
    "OCP",
]

templates_path = ['_templates']
exclude_patterns = []

napoleon_google_docstring = True
napoleon_numpy_docstring = True

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'pydata_sphinx_theme'
html_theme_options = {
    "secondary_sidebar_items": ["page-toc", "edit-this-page", "sourcelink"],
    "show_nav_level": 2,
    "show_toc_level": 3,
    "navigation_with_keys": True,
}
html_static_path = ['_static']
html_css_files = [
    'private_toggle.css',
]
html_js_files = [
    'private_toggle.js',
]
html_show_sourcelink = True

suppress_warnings = [
    "autodoc.import_object",
    "autodoc.mocked_object",
    "autodoc",
]

autodoc_default_options = {
    "no-index": False,
    'members': True,
    'private-members': True,  # This includes _private methods
}

toc_object_entries = True
