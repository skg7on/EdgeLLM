# Copyright 2026 EdgeLLM contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sphinx configuration for the EdgeLLM documentation site."""

project = "EdgeLLM"
copyright = "2026, EdgeLLM contributors"
author = "EdgeLLM contributors"
version = "0.1"
release = "0.1"

extensions = [
    "sphinx.ext.extlinks",
]

extlinks = {
    "repo": ("https://github.com/skg7on/EdgeLLM/blob/main/%s", "%s"),
    "issue": ("https://github.com/skg7on/EdgeLLM/issues/%s", "#%s"),
}

source_suffix = {".rst": "restructuredtext"}
root_doc = "index"
exclude_patterns = ["_build", "html", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "EdgeLLM Documentation"
html_baseurl = "https://skg7on.github.io/EdgeLLM/"
html_logo = "_static/edgellm-wide.png"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/skg7on/EdgeLLM",
    "source_branch": "main",
    "source_directory": "docs/manual/",
    "light_css_variables": {
        "color-brand-primary": "#0048f8",
        "color-brand-content": "#1d4fd8",
    },
    "dark_css_variables": {
        "color-brand-primary": "#5ca5ff",
        "color-brand-content": "#7ab8ff",
    },
}
html_last_updated_fmt = "%Y-%m-%d"
