
The initial reference for this implementation is ["A level set method for structural topology optimization"](https://doi.org/10.1016/S0045-7825(02)00559-5) by Y. Wang et al., 2003.

## Documentation

1. Generate RST API stubs for the `cellgen` package only (tests and `microgen` are excluded):

```bash
cd docs
PYTHONPATH=.. make apidoc
```

2. Build HTML from the generated RST files:

```bash
cd docs
PYTHONPATH=.. make html
```

Notes:
- The Makefile calls `sphinx-apidoc` against `cellgen` while excluding `cellgen/tests` and `../microgen` so that only the main package is documented.
- If the package layout changes significantly, refresh the stubs with nested apidoc from the repository root:

```bash
cd ..  # switch to project root
PYTHONPATH=. sphinx-nested-apidoc -f -o docs/source cellgen cellgen/tests microgen
```
