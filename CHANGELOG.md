# Changelog

## 0.1.4

### Fixed
- Notebooks, jobs, CI workflow, governance doc and two policy files were generated as TODO stubs because their templates were missing.
- The bundle config referred to a wheel that was never built, jobs without parameters and a notebook that did not exist.
- Training crashed on the timestamp column that preprocessing adds.
- Regression projects had no training code, and segmentation and custom projects logged made-up metrics that could pass the quality gate.
- Model promotion used stages, which Unity Catalog does not support. It now uses the `champion` alias.
- The generated `.gitignore` excluded the project's own JSON policy files.
- The CI workflow was in a folder GitHub does not read. It is now in `.github/workflows`.

### Changed
- A missing or broken template now stops generation with an error.
- Project names and workspace URLs are checked.
- Default runtime is Databricks Runtime 15.4 LTS ML.
- Removed `requirements-lock.txt`, which was not generated from a real install.

### Added
- Working regression and NLP baselines, a batch inference step, `--version` and tests.
