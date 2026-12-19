"""
A bibliography style for the docs, based on pybtex's "plain" style, giving entries like

    Charlesworth B and Charlesworth D (1983) The population dynamics of transposable
    elements. *Genetical Research*, **42**:1-27. doi:10.1017/S0016672300021455.

* Authors are given as surname and initials, followed by the year in brackets.
* The volume of a journal article is in bold (and the issue number is left out).
* ``\\emph{...}`` (or ``\\textit{...}``) in a title is shown in italics, e.g. for the names of
  species. pybtex doesn't interpret these commands itself, and would show them as text.
* Entries are labelled by author and year (e.g. "Charlesworth and Langley, 1986"), as they are
  cited in the text, rather than numbered.

Select it with ``:style: giglib`` in a ``{bibliography}`` directive.
"""

import collections

from pybtex.plugin import register_plugin
from pybtex.richtext import Protected, String, Tag, Text
from pybtex.style.formatting import toplevel
from pybtex.style.formatting.plain import Style as PlainStyle
from pybtex.style.formatting.unsrt import pages
from pybtex.style.labels import BaseLabelStyle
from pybtex.style.template import (
    FieldIsMissing,
    field,
    first_of,
    join,
    node,
    optional,
    optional_field,
    sentence,
    tag,
    words,
)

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


def initials(person):
    """The initials of a person's first and middle names, e.g. "CH" for "Charles H." """
    names = person.first_names + person.middle_names
    return "".join("-".join(part[0] for part in str(Text.from_latex(name)).split("-")) for name in names)


@node
def surnames_and_initials(children, context, role, **kwargs):
    """Like pybtex's ``names``, but giving each person as surname and initials, e.g. "Langley CH" """
    assert not children
    try:
        persons = context["entry"].persons[role]
    except KeyError:
        raise FieldIsMissing(role, context["entry"]) from None
    return join(**kwargs)[[f"{surname(person)} {initials(person)}" for person in persons]].format_data(context)


def surname(person):
    return str(Text.from_latex(" ".join(person.last_names)))


class AuthorYearLabelStyle(BaseLabelStyle):
    """
    Label each entry by author and year, as sphinxcontrib-bibtex's author-year citations
    show it: e.g. "Kofler, 2019", "Charlesworth and Langley, 1986", or "Langley et al.,
    1988". Entries that would have the same label get "a", "b", ... after the year.
    """

    def format_labels(self, sorted_entries):
        labels = []
        for entry in sorted_entries:
            authors = [surname(person) for person in entry.persons["author"]]
            if len(authors) > 2:
                authors = f"{authors[0]} et al."
            else:
                authors = " and ".join(authors)
            labels.append(f"{authors}, {entry.fields['year']}")
        counts = collections.Counter(labels)
        seen = collections.Counter()
        for label in labels:
            if counts[label] > 1:
                seen[label] += 1
                label += "abcdefghijklmnopqrstuvwxyz"[seen[label] - 1]
            yield label


class Style(PlainStyle):
    default_label_style = "giglib"

    def format_title(self, e, which_field, as_sentence=True):
        formatted_title = field(which_field, apply_func=lambda text: italicise(text.capitalize()))
        return sentence[formatted_title] if as_sentence else formatted_title

    def get_article_template(self, e):
        authors = surnames_and_initials("author", sep=", ", sep2=" and ", last_sep=" and ")
        volume_and_pages = first_of[
            optional[join[tag("strong")[field("volume")], ":", pages]],
            words["pages", pages],
        ]
        return toplevel[
            join(sep=" ")[authors, join["(", field("year"), ")"]],
            self.format_title(e, "title"),
            sentence[tag("em")[field("journal")], optional[volume_and_pages]],
            sentence[optional_field("note")],
            self.format_web_refs(e),
        ]


def setup(app):
    register_plugin("pybtex.style.labels", "giglib", AuthorYearLabelStyle)
    register_plugin("pybtex.style.formatting", "giglib", Style)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
