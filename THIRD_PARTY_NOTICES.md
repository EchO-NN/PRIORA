# Third-party components

The RoboDojo control harness builds on the synchronous proposal, review and correction protocol and memory design from GPT-as-Policy. The corresponding upstream license is included in [licenses/GPT-as-Policy.txt](licenses/GPT-as-Policy.txt). [GPT-as-Policy source at the reference revision](https://github.com/anonymous-report-421/GPT-as-Policy/tree/8f3d362b077d8efb77e2a7274d5b2c20e2243846)

The repository retains the JustRUA observation modules and their attribution. The RGB controller uses the public gripper opening signal and leaves simulator contact sensors disabled. Their license and source revision accompany the code. [License](priora/robodojo/justrua_sensors/LICENSE) · [Provenance](priora/robodojo/justrua_sensors/PROVENANCE.md)

RoboDojo, Isaac Sim, Isaac Lab, cuRobo, Wall-X, WALL weights and Codex are external dependencies distributed by their respective providers. The RGB controller uses the official instruction fields supplied by RoboDojo at reset. The applicable upstream notice is included in [licenses/RoboDojo.txt](licenses/RoboDojo.txt). [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)

DA3 FT7 uses Depth Anything 3 by ByteDance Seed with a fine-tune by the Roboscience team. The [model card](https://modelscope.cn/models/zzyroboscience/bennufork-rd-depth-ft7) lists CC BY-NC 4.0. Users obtain the checkpoint and [BennuFork inference code](https://github.com/Embodion/BennuFork/tree/3b8125ea7c4e8ec33d490043f9630993d08a7e1e/policy/BennuFork/vendor/rd_depth) separately. This checkout does not distribute them.
