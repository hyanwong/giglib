"""
A bibliography style for the docs: pybtex's "plain" style, with two changes.

* The first author's surname comes first (e.g. "Charlesworth, Brian, and Charles H. Langley"),
  so that the entries can be found from the author-year citations in the text.
* The volume of a journal article is in bold.
* Entries are labelled by author and year (e.g. "Charlesworth and Langley, 1986"), as they are
  cited in the text, rather than numbered.
* ``\\emph{...}`` (or ``\\textit{...}``) in a title is shown in italics, e.g. for the names of
  species. pybtex doesn't interpret these commands itself, and would show them as text.

Select it with ``:style: giglib`` in a ``{bibliography}`` directive.
"""

import collections

from pybtex.plugin import register_plugin
from pybtex.richtext import Protected, String, Tag, Text
from pybtex.style.formatting import toplevel
from pybtex.style.formatting.plain import Style as PlainStyle
from pybtex.style.formatting.unsrt import date, pages
from pybtex.style.labels import BaseLabelStyle
from pybtex.style.names.lastfirst import NameStyle as LastFirstNameStyle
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


@node
def names_first_author_reversed(children, context, role, **kwargs):
    """
    Like pybtex's ``names``, but with the surname of the first person first (e.g.
    "Charlesworth, Brian"), and the others as usual (e.g. "Charles H. Langley")
    """
    assert not children
    try:
        persons = context["entry"].persons[role]
    except KeyError:
        raise FieldIsMissing(role, context["entry"]) from None
    style = context["style"]
    formatted_names = [LastFirstNameStyle().format(persons[0], style.abbreviate_names)]
    formatted_names += [style.format_name(person, style.abbreviate_names) for person in persons[1:]]
    return join(**kwargs)[formatted_names].format_data(context)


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

    def format_names(self, role, as_sentence=True):
        # As in pybtex's plain style, but with the first author's surname first (so a comma
        # comes before "and" even with two authors, as the first name contains a comma)
        formatted_names = names_first_author_reversed(role, sep=", ", sep2=", and ", last_sep=", and ")
        return sentence[formatted_names] if as_sentence else formatted_names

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
    register_plugin("pybtex.style.labels", "giglib", AuthorYearLabelStyle)
    register_plugin("pybtex.style.formatting", "giglib", Style)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
