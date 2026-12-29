# Third-party components

The RoboDojo control harness builds on the synchronous proposal, review and correction protocol and memory design from GPT-as-Policy. The corresponding upstream license is included in [licenses/GPT-as-Policy.txt](licenses/GPT-as-Policy.txt). [GPT-as-Policy source at the reference revision](https://github.com/anonymous-report-421/GPT-as-Policy/tree/8f3d362b077d8efb77e2a7274d5b2c20e2243846)

The vendored JustRUA observation modules provide measured gripper feedback. Their license and source revision accompany the code. [License](priora/robodojo/justrua_sensors/LICENSE) · [Provenance](priora/robodojo/justrua_sensors/PROVENANCE.md)

RoboDojo, Isaac Sim, Isaac Lab, cuRobo, Wall-X, WALL weights and Codex are external dependencies distributed by their respective providers. The bundled benchmark patch modifies RoboDojo task instruction text. The applicable upstream notice is included in [licenses/RoboDojo.txt](licenses/RoboDojo.txt). [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)

The RoboColiseum II adapter interfaces with [Genie Sim](https://github.com/AgibotTech/genie_sim/releases/tag/v3.6.0). The task catalog contains public identifiers and routing metadata. Users provide the simulator, robot descriptions, assets and optional Depth Pro 2-H implementation and weights under their respective terms. The geometry export utility builds local caches from the user's installation.

The [libuipc finish patch](priora/robocoliseum/libuipc_finish.patch) modifies the termination handshake in [Genie Sim v3.6.0 runner.py](https://github.com/AgibotTech/genie_sim/blob/v3.6.0/source/geniesim_benchmark/src/geniesim_benchmark/libuipc/runner.py), copyright 2026 AgiBot Inc., Genie Sim Team. The patch is distributed under the [Mozilla Public License 2.0](https://www.mozilla.org/MPL/2.0/). Jev is an optional external service provided by TypeSafe.

The BEHAVIOR-1K adapter interfaces with [StanfordVL/BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K/tree/v3.9.4) and OmniGibson. The user supplies the simulator, task definitions, scene assets and R1Pro robot description under the upstream terms. The preparation command derives a local geometry cache from those assets.
