# Third-party notices

Parts of this repository are adapted from **EvEMTBench** (benchmark code,
https://github.com/EvEMTBench/evemtbench-benchmark, release 1.3.0), MIT License,
Copyright (c) 2026 Julian Oelhaf:

- `code/train_base.py`: the reference networks (CNN, ResNet, TST, GRU, MLP) and their training recipe.
- `code/impedance_fl.py`: the one- and two-ended impedance-based fault locator (reimplemented after
  `src/evemtbench/baselines/impedance.py`).

The MIT License text of EvEMTBench applies to those parts:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
> associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions: The above copyright notice and this
> permission notice shall be included in all copies or substantial portions of the Software.
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

The **EvEMTBench dataset** (version 0.1, https://doi.org/10.48742/fau.abpd-r521) is licensed under
CC BY 4.0. It is not included here; download it as described in the README.
