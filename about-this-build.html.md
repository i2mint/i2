# About this build

This documentation was built on **2026-12-29 19:53 UTC** from commit a483c65 on branch master, for **i2 0.1.105** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.105) is behind the latest release on PyPI (0.1.106): `pip install i2` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | a483c6510eda1186c1be19329b40f1ba87c79950 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/i2             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/i2                                                                     |
| Run          | 52600882848                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | a483c6510eda1186c1be19329b40f1ba87c79950 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #3752a0                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.106, newer than the documented version (0.1.105).

## Reproduce

```bash
git clone https://github.com/i2mint/i2 && cd i2
git checkout a483c6510eda1186c1be19329b40f1ba87c79950
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
