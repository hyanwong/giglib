(sec_design)=

# Design notes

These notes record design decisions for _giglib_, and the reasoning behind them. They are
intended for developers, and anyone interested in how _giglib_ works inside, and are a place to
refer back to when implementing or reviewing features. **You don't need to read them to use
_giglib_**: {ref}`sec_concepts` and {ref}`sec_usage` cover what you need.

Each note starts with a **status**:

- **Proposed**: under discussion, and may change substantially
- **Accepted**: agreed, but not (fully) implemented yet. The code may not match the note.
- **Implemented**: the note describes what the code does
- **Superseded**: replaced by another design, but kept (e.g. as an exact reference, or because
  it may be useful again). The note says what replaced it.
- **Deferred**: worked out (and perhaps tried), but not needed for now. The note says why, and what
  would bring it back. Deferred notes are listed at the end, under
  {ref}`sec_design_deferred`.
- **Rejected**: decided against. The note (or section) records the reasons, so that the idea
  isn't reconsidered without new information.

Discussion happens in GitHub issues and pull requests, which are linked from each note. When a
decision changes, update the note (and its status) in the same pull request as the code.

**Performance.** Decisions about speed and memory are based on measurements, made with the
scripts in the [`evaluation/`](https://github.com/hyanwong/giglib/tree/main/evaluation) folder of
the repository. Its [README](https://github.com/hyanwong/giglib/blob/main/evaluation/README.md)
explains how to run them and compare runs, and has a table of findings, each linked to the pull
request that acted on it. The rules behind these decisions, and where they are applied, are in
{ref}`sec_design_performance`.

```{tableofcontents}
```
