---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.12
    jupytext_version: 1.9.1
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(sec_welcome)=

# Welcome to *giglib*, the Genetic Inheritance Graph Library

This is the documentation for the
[Genetic Inheritance Graph Library (giglib)](https://github.com/hyanwong/giglib),
which stores inheritance patterns of genetic sequences
that may have undergone genomic restructuring (i.e. it stores
genetic ancestry with structural variation).
You can think of a genetic inheritance graph (GIG) as a **pangenome** with a genealogy: like a
pangenome graph, it represents many genomes that differ in structure, with no single reference
genome, but it also records how each genome was inherited. If you are familiar with
[tskit](https://tskit.dev), _giglib_ extends the same approach to genomes that rearrange.

The library is a work-in-progress, and is not yet officially released.

Please visit [https://github.com/hyanwong/giglib](https://github.com/hyanwong/giglib) to contribute to development.

The rest of this documentation is organised into the following sections:

```{tableofcontents}
```
