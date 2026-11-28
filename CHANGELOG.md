# Changelog

All notable changes to UnifiedNewsAnalyser will be documented in this file.

## [0.2.0] - 2026-11-28
### Added
- Extracted `clean_text` and `get_stopwords` into `text_utils.py`.
- Unit tests for text preprocessing in `tests/test_text_utils.py`.
- Type hints and docstrings for prediction helpers in `news.py`.
- `requirements.txt` and `.gitignore`.

### Fixed
- Replaced bare `except:` clauses with specific `(FileNotFoundError, OSError)` handling in `load_models`.
