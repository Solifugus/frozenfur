# Open-Source Verilog Toolchain Starter Guide

This is a practical Linux/Kubuntu-oriented toolchain for learning Verilog, simulating designs, targeting small open-source-friendly FPGAs, and eventually exploring ASIC-style flows.

## 1. Recommended Strategy

Use Verilog/SystemVerilog as the hardware language, but treat it as a compilation target later.

For now:

```text
Write Verilog
    ↓
Simulate
    ↓
View waveforms
    ↓
Synthesize
    ↓
Place and route
    ↓
Program FPGA
```

Later, for the BBM / tiny-model accelerator project:

```text
Model / BBM graph
    ↓
Custom hardware IR
    ↓
Generated Verilog
    ↓
FPGA or ASIC flow
```

The goal is not to hand-write giant RTL forever. The goal is to learn enough Verilog and hardware flow to eventually generate RTL automatically.

---

## 2. Core Tools

### Simulation

#### Icarus Verilog

Good for simple Verilog simulation.

Install:

```bash
sudo apt install iverilog
```

Run:

```bash
iverilog -o sim.out testbench.v design.v
vvp sim.out
```

Use this for early experiments.

#### Verilator

Fast simulator for larger Verilog/SystemVerilog designs. It compiles HDL into C++.

Install:

```bash
sudo apt install verilator
```

Basic lint check:

```bash
verilator --lint-only design.v
```

For serious simulation, Verilator is usually better than Icarus once the design grows.

---

### Waveform Viewer

#### GTKWave

Used to inspect signal traces from simulation.

Install:

```bash
sudo apt install gtkwave
```

In your Verilog testbench, emit a VCD file:

```verilog
initial begin
    $dumpfile("wave.vcd");
    $dumpvars(0, testbench);
end
```

Then open it:

```bash
gtkwave wave.vcd
```

This is your microscope. Without waveforms, debugging hardware feels like listening to a submarine through a wall.

---

### Synthesis

#### Yosys

Converts Verilog RTL into a gate-level netlist or FPGA logic.

Install:

```bash
sudo apt install yosys
```

Basic synthesis check:

```bash
yosys
```

Inside Yosys:

```tcl
read_verilog design.v
synth
stat
```

For a specific FPGA family, you use a target command such as:

```tcl
synth_ice40 -top top -json top.json
```

or:

```tcl
synth_ecp5 -top top -json top.json
```

---

## 3. Open-Source-Friendly FPGA Targets

Open-source FPGA support is best for Lattice parts.

### Good first FPGA families

| FPGA Family | Open Tool Support | Notes |
|---|---:|---|
| Lattice iCE40 | Excellent | Small, cheap, great for learning |
| Lattice ECP5 | Good | Larger, more useful for serious experiments |
| Gowin | Improving | Possible, but less beginner-friendly |
| Xilinx 7-series | Partial/community | Interesting but more complicated |
| Intel/Altera | Mostly vendor tools | Less open-source-friendly |

For this project, I would start with **Lattice ECP5** if you want room to grow, or **iCE40** if you want the simplest learning path.

---

## 4. FPGA Place and Route

### nextpnr

Places synthesized logic onto the actual FPGA fabric and routes the signals.

Install:

```bash
sudo apt install nextpnr-ice40
sudo apt install nextpnr-ecp5
```

For iCE40:

```bash
nextpnr-ice40 --hx8k --json top.json --asc top.asc
```

For ECP5:

```bash
nextpnr-ecp5 --25k --package CABGA256 --json top.json --textcfg top.config
```

Exact options depend on the board and chip.

---

## 5. Bitstream Tools

### iCE40

Install:

```bash
sudo apt install fpga-icestorm
```

Build bitstream:

```bash
icepack top.asc top.bin
```

Program board:

```bash
iceprog top.bin
```

### ECP5

Common tools:

```bash
sudo apt install fpga-trellis
```

Build bitstream:

```bash
ecppack top.config top.bit
```

Programming depends on the board. Some use `openFPGALoader`.

Install:

```bash
sudo apt install openfpgaloader
```

Program:

```bash
openFPGALoader top.bit
```

---

## 6. Easier Install Option: OSS CAD Suite

Instead of installing packages one by one, you can use **OSS CAD Suite** from YosysHQ.

It bundles many tools:

- Yosys
- nextpnr
- Verilator
- Icarus Verilog
- GTKWave
- Project IceStorm
- Project Trellis
- openFPGALoader
- SymbiYosys

This may be the cleanest path because distro packages can be old.

Typical setup:

```bash
mkdir -p ~/tools
cd ~/tools
# Download the Linux x64 archive from the OSS CAD Suite releases page
# Extract it here, then:
source ~/tools/oss-cad-suite/environment
```

Add that `source` line to `~/.bashrc` if you want it always available.

Check tools:

```bash
yosys -V
verilator --version
nextpnr-ice40 --version
gtkwave --version
```

---

## 7. Formal Verification

### SymbiYosys

Formal verification can prove properties about your hardware instead of merely testing examples.

Install via OSS CAD Suite, or package manager if available.

Useful later for BBM hardware blocks:

- FIFOs
- memory controllers
- arithmetic units
- handshake protocols
- generated hardware modules

Example command:

```bash
sby -f proof.sby
```

This is not required on day one, but it becomes extremely valuable once you generate hardware automatically.

---

## 8. ASIC Exploration Path

For ASIC-style experiments, use:

### OpenLane

Automated RTL-to-GDSII flow.

Uses:

- Yosys
- OpenROAD
- Magic
- Netgen
- KLayout
- SkyWater 130nm PDK or other supported PDKs

Conceptual flow:

```text
Verilog RTL
    ↓
Synthesis
    ↓
Floorplanning
    ↓
Placement
    ↓
Clock tree synthesis
    ↓
Routing
    ↓
DRC/LVS checks
    ↓
GDSII
```

This is for learning and proof-of-concept. Do not jump to fabrication until the FPGA design and verification story are strong.

### OpenROAD

OpenROAD is the underlying open-source physical design flow used by OpenLane.

For your purposes, start with OpenLane rather than raw OpenROAD.

---

## 9. Suggested Project Structure

```text
bbm-hw/
├── rtl/
│   ├── top.v
│   ├── mac.v
│   ├── fifo.v
│   └── memory.v
├── sim/
│   ├── tb_top.v
│   └── tb_mac.v
├── formal/
│   └── fifo.sby
├── boards/
│   ├── ice40/
│   └── ecp5/
├── scripts/
│   ├── sim.sh
│   ├── synth_ice40.sh
│   ├── synth_ecp5.sh
│   └── program.sh
└── docs/
    └── notes.md
```

Keep RTL, simulation, formal proofs, and board-specific files separate from the start.

---

## 10. First Minimal Test

Create `rtl/blink.v`:

```verilog
module blink (
    input wire clk,
    output reg led
);

    reg [23:0] counter = 0;

    always @(posedge clk) begin
        counter <= counter + 1;
        led <= counter[23];
    end

endmodule
```

This is the hardware equivalent of "Hello, world."

Then learn:

1. Simulate it.
2. View the waveform.
3. Synthesize it.
4. Place and route it.
5. Program it onto a board.

Once the LED blinks, the toolchain dragon has accepted your offering.

---

## 11. Recommended Learning Path

### Phase 1: Simulation only

Learn:

- modules
- wires
- regs / logic
- always blocks
- clocks
- reset
- testbenches
- VCD waveforms

Tools:

- Icarus Verilog
- Verilator
- GTKWave

### Phase 2: Small FPGA designs

Build:

- LED blink
- UART transmitter
- counter
- FIFO
- simple memory
- SPI controller

Tools:

- Yosys
- nextpnr
- IceStorm / Trellis
- openFPGALoader

### Phase 3: Compute blocks

Build:

- fixed-point adder
- fixed-point multiplier
- multiply-accumulate unit
- small matrix-vector engine
- quantized dot product block

### Phase 4: BBM accelerator prototype

Build:

- tiny fixed model
- fixed-point inference engine
- external memory interface
- host command interface
- MCP/harness bridge running on CPU side

### Phase 5: Hardware generation

Build a generator that emits Verilog from a higher-level BBM/model description.

---

## 12. Practical Recommendation

Start with:

```bash
sudo apt install iverilog verilator gtkwave yosys
```

Then install OSS CAD Suite when you are ready for FPGA boards.

Buy an FPGA board only after you have simulated a few small designs.

Best beginner-friendly open-source target:

- Lattice iCE40 board for very small experiments
- Lattice ECP5 board for more serious accelerator experiments

For your BBM accelerator ambitions, ECP5 is the better first serious target.

---

## 13. Key Rule

Do not begin with the neural model.

Begin with the data path:

```text
input vector
    ↓
quantized multiply-accumulate
    ↓
activation / threshold
    ↓
output vector
```

Once that works, wrap it in increasingly intelligent machinery.

The model is the passenger. The datapath is the engine.
