# papers

- `pf-ideals/pf_note.tex`: the mathematics, with proofs, the worked h11 = 4 examples, the
  conjectures and what is open, including what Griffiths transversality says about an operator
  from its top parts (the conditions at three orders, the completion of a symbol, the top parts
  of order three). The methods built on it for the classes the ladder leaves open (the tail)
  are in the development package's own note since the split of 10 Nov 2026.
- `multimodular/pf_multimodular_note.tex`: the multimodular backend: algorithms, proofs, and
  what is probabilistic.
- `pf-algorithm/pf_algorithm.tex`: the algorithm explained in layers for a newcomer, from the
  fundamental period to the proven ideal, and the methods from the naive null space to the
  current one, with what each refinement gains. Start here.
- `pf-ideals/pf_development_note.tex`: how the code developed, stage by stage (Stages 1-13, to
  the release of 5 Nov 2026, and the split), what mattered, the pitfalls, the literature, and the
  to-do list.
  Until the release it existed twice (here and in `docs/development/`); this is the merged copy.

`pf_note.tex` inputs `pf-ideals/results_table.tex` when it exists: the results of the scans,
written from the ledgers by `python scripts/results_table.py 1 5 --tex
papers/pf-ideals/results_table.tex` (tracked, so that CI builds the note with it).

The text of these notes is © the authors, all rights reserved, and is not covered by the
repository's GPL license (a journal will ask for the article's copyright or a license to it).

Build locally with `latexmk -pdf <file>.tex` in the note's directory; CI recompiles all four
whenever they change and keeps the PDFs as a build artifact. These are working notes, dated
on their title pages; each says which revision of the code it describes. Before submission:
`pf_note.tex` has no bibliography yet (its references are inline), and timings measured with the
pure-Python stand-in for python-flint need re-measuring with the real library.
