# Plan for Expeditionary AI

1. Fully define BBM-DCF
   Bird Brain Method + Dual-Cursor Framework.

2. Develop the BBM-DCF software harness
   Memory, plan trees, MCP/tool use, observation logs, replay, and self-improvement loop.

3. Build the initial model interface
   Use an existing small model first to validate the BBM-DCF loop.

4. Develop an optimized BBM-DCF model
   Train on synthetic planning/action/replanning data. Target small, fast, offline operation.

5. Prototype acceleration on FPGA
   Implement key inference blocks in Verilog and test small fixed models.

6. Plan the custom chip architecture
   Define fixed model layout, quantization, memory, KV/context strategy, host interface, and power targets.

7. Develop ASIC-target Verilog
   Generate or hand-write the chip RTL after FPGA validation.

8. Run verification and simulation
   Formal checks, testbenches, timing, power estimates, and failure cases.

9. Send design to shuttle/fab
   Only after the FPGA prototype and simulations are convincing.

10. Integrate with a RISC-V board
   RISC-V runs BBM-DCF, robot control, MCPs, memory, and peripheral orchestration.

11. Integrate TTS/STT and visual identification
   Offline speech and vision services, preferably with separate accelerators if needed.

12. Test and demo
   Show disconnected operation: perceive, plan, act, remember, replan, and explain.
