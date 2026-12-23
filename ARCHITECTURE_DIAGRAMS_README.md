# Architecture diagrams

These root-folder files are documentation, not changes to the application.

- BASE_PAPER_ARCHITECTURE.svg / .png: workflow described by the 2021 paper, including its 196-expression-pathway description and repeated CV.
- CURRENT_PROJECT_ARCHITECTURE.svg / .png: actual 1,031-feature implementation, source routing, independent observations, fitting references, optional diagnostics, biological context, reports and separately marked experiments/future work.
- .dot files are editable Graphviz sources.
- Matching `_DARK.svg` / `_DARK.png` variants provide dark-background versions; the unsuffixed diagrams use a light palette. SVG versions are best for zooming and presentations.

Regenerate with `python scripts/update_architecture_diagrams.py` (Graphviz dot required). Check watched-source changes with `python scripts/update_architecture_diagrams.py --check`. ARCHITECTURE_DIAGRAMS_MANIFEST.json records source hashes. Regeneration updates the diagram snapshot, but conceptual changes still require reviewing the generator labels; the script cannot infer new scientific architecture automatically. When making future architecture changes in this project, update the generator, regenerate these files and run the check. No background automatic monitoring is installed.

Scientific interpretation: Z is an affine standardization of log concentration; Q25/Q75 in that standardized scale are equivalent to transforming the same log-space cut points. Neither is a validated clinical sensitive/resistant threshold. MC dropout samples multiple random neuron masks, not exactly one neuron per pass. Its 30-draw spread is uncalibrated and does not establish clinical confidence by checking whether the model point falls inside its own range. Existing prediction values remain unchanged.
