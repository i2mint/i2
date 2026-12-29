# About this build

This documentation was built on **2026-12-29 20:02 UTC** from commit df589f6 on branch master, for **i2 0.1.107** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | df589f65587fdcf68aad0699e9a82189b1ebfee8 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/i2             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/i2                                                                     |
| Run          | 52602401707                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | df589f65587fdcf68aad0699e9a82189b1ebfee8 (in the history of the built commit) |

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

Latest release: 0.1.107, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/i2 && cd i2
git checkout df589f65587fdcf68aad0699e9a82189b1ebfee8
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
