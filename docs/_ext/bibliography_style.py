"""
A bibliography style for the docs: pybtex's "plain" style, with two changes.

* The volume of a journal article is in bold.
* ``\\emph{...}`` (or ``\\textit{...}``) in a title is shown in italics, e.g. for the names of
  species. pybtex doesn't interpret these commands itself, and would show them as text.

Select it with ``:style: giglib`` in a ``{bibliography}`` directive.
"""

from pybtex.plugin import register_plugin
from pybtex.richtext import Protected, String, Tag, Text
from pybtex.style.formatting import toplevel
from pybtex.style.formatting.plain import Style as PlainStyle
from pybtex.style.formatting.unsrt import date, pages
from pybtex.style.template import field, first_of, join, optional, optional_field, sentence, tag, words

ITALIC_COMMANDS = ("\\emph ", "\\textit ")


def italicise(text):
    """
    Show the braced argument of each italic command in ``text`` in italics. pybtex parses
    ``\\emph{Drosophila}`` as the string ``"\\emph "`` followed by the protected text
    ``"Drosophila"``.
    """
    parts = []
    italic_next = False
    for part in text.parts:
        if italic_next and isinstance(part, Protected):
            part = Tag("em", *part.parts)
        italic_next = False
        if isinstance(part, String):
            for command in ITALIC_COMMANDS:
                if part.value.endswith(command):
                    part = String(part.value[: -len(command)])
                    italic_next = True
        parts.append(part)
    return Text(*parts)


class Style(PlainStyle):
    def format_title(self, e, which_field, as_sentence=True):
        formatted_title = field(which_field, apply_func=lambda text: italicise(text.capitalize()))
        return sentence[formatted_title] if as_sentence else formatted_title

    def get_article_template(self, e):
        # As in pybtex's plain style, but with the volume in bold
        volume_and_pages = first_of[
            optional[join[tag("strong")[field("volume")], optional["(", field("number"), ")"], ":", pages]],
            words["pages", pages],
        ]
        return toplevel[
            self.format_names("author"),
            self.format_title(e, "title"),
            sentence[tag("em")[field("journal")], optional[volume_and_pages], date],
            sentence[optional_field("note")],
            self.format_web_refs(e),
        ]


def setup(app):
    register_plugin("pybtex.style.formatting", "giglib", Style)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
