"""
Mark every design note with a banner at the top of the page, saying that the notes are about
giglib's internals and needn't be read to use it. The banner is added here, rather than written
in each note, so that every note has it, including new ones.
"""

BANNER = """
:::{admonition} Design note
:class: design-note
For developers, and anyone interested in how _giglib_ works inside. You don't need to read it to
use _giglib_: for that, see {ref}`sec_concepts` and {ref}`sec_usage`.
:::

"""


def add_banner(app, docname, source):
    if docname != "design" and not docname.startswith("design/"):
        return
    text = source[0]
    # Executed notes start with front matter, which must stay at the top
    body_start = 0
    if text.startswith("---\n"):
        body_start = text.index("\n---\n", 4) + len("\n---\n")
    source[0] = text[:body_start] + BANNER + text[body_start:]


def setup(app):
    app.connect("source-read", add_banner)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
