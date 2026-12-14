"""
Expand every section of the contents list on the index page.

The table of contents on the index page lists the pages under each section only if that
section's page has its own visible table of contents. Pages such as ``tools.md``, which list
their sub-pages by hand, with a description of each, have only a hidden one, so their
sub-pages would be missing from the index. Including hidden tables of contents in the index
(as the sidebar already does) lists them all.
"""

from sphinx import addnodes


def include_hidden_in_index(app, doctree):
    if app.env.docname == app.config.root_doc:
        for toctree in doctree.findall(addnodes.toctree):
            toctree["includehidden"] = True


def setup(app):
    app.connect("doctree-read", include_hidden_in_index)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
