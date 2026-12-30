# Third-party software

The project's own code is under the [MIT License](LICENSE). It imports, and does not redistribute, simulators, models and
assets such as RoboCasa, robosuite, MuJoCo, RoboTwin, LeRobot and Ollama models. Each has its own licence; check it before use.

Three parts of this repository use other people's MIT-licensed work:

| File | Source | Notice |
|---|---|---|
| `m8_gepa_select.py` | three functions copied unmodified from GEPA | [GEPA-LICENSE](docs/scale001/m8/licences/GEPA-LICENSE) |
| `m8_loop.py` | control flow adapted from Meta-Harness | [META-HARNESS-LICENSE](docs/scale001/m8/licences/META-HARNESS-LICENSE) |
| `f042_e1d_worker.py` | arm controller re-implemented from robosuite | below |

## Re-implemented controller

`f042_e1d_worker.py` contains a re-implementation of robosuite's operational-space arm controller in delta mode,
written from reading the installed robosuite source, for use on a scratch copy of the simulation. The control law is the
operational-space formulation of Khatib (1987). Where the structure follows robosuite, the following notice applies:

> Portions adapted from robosuite. Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and
> Learning Lab. Licensed under the MIT License:
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

