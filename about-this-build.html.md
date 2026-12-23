# About this build

This documentation was built on **2026-12-23 15:07 UTC** from commit 59dc31b on branch master, for **i2 0.1.104** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 59dc31b0c2cf0b40343d40d3ceacb59f322f8d7b |
| Branch              | master                                   |
| Tags at this commit | 0.1.104                                  |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/i2             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/i2                                                                     |
| Run          | 51363670755                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | a86d302987df04978cae5d2df056087ae7ac90c3 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.1.104, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/i2 && cd i2
git checkout 59dc31b0c2cf0b40343d40d3ceacb59f322f8d7b
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
