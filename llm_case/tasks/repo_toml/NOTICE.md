# Vendored third-party code

The `toml/` package in this directory is **unmodified source** from the
`toml` project (Python TOML parser/emitter), version **0.10.2**, redistributed
here under its original MIT license (see `toml/LICENSE`).

* Upstream: https://github.com/uiri/toml
* PyPI: https://pypi.org/project/toml/0.10.2/
* License: MIT (Copyright 2013 William Pearson and contributors)

Only the runtime `.py` modules and the `LICENSE` file are vendored; the type
stubs (`*.pyi`), packaging metadata, and the upstream test suite are omitted.
The `tests/test_smoke.py` file and the `conftest.py`/`pytest.ini` here are added
by this benchmark, not part of upstream.

The code is used **as the substrate for real code-editing tasks**: the agent
under test edits a throwaway copy of it and its correctness is decided by
running Python against the result. Vendoring genuine open-source code (rather
than synthetic filler) is what makes the token/context costs in this study real.
