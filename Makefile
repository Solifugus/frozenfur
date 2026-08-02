RTL := rtl/qlinear_static.sv
TB := sim/tb_qlinear_static.sv
ENGINE_RTL := rtl/qlinear_engine.sv
SYNC_ENGINE_RTL := rtl/qlinear_sync_engine.sv
ROW_REQUANT_ENGINE_RTL := rtl/qlinear_sync_engine_row_requant.sv
RMSNORM_RTL := rtl/rmsnorm_static.sv
RMSNORM_ENGINE_RTL := rtl/rmsnorm_engine.sv
RMSNORM_SERIAL_ENGINE_RTL := rtl/rmsnorm_serial_engine.sv
RMSNORM_TB := sim/tb_rmsnorm_static.sv
RMSNORM_SERIAL_RTL := rtl/rmsnorm_serial_static.sv
RMSNORM_SERIAL_TB := sim/tb_rmsnorm_serial_static.sv
BUILD := build
GEN := generated/linear
SMOLLM2_GEN := generated/smollm2_linear
SMOLLM2_RMSNORM_GEN := generated/smollm2_rmsnorm
SMOLLM2_COMPOSED_GEN := generated/smollm2_composed
SMOLLM2_PARTITION_GEN := generated/smollm2_partitioned_graph
SMOLLM2_BLOCK_PLAN_GEN := generated/smollm2_block_plan
SMOLLM2_BLOCK_TRACE_GEN := generated/smollm2_block_trace
SMOLLM2_BLOCK_SLICE_GEN := generated/smollm2_block_slice
SMOLLM2_BLOCK_FULL_ROW_GEN := generated/smollm2_block_full_row
SMOLLM2_BLOCK_QKV_GEN := generated/smollm2_block_qkv
SMOLLM2_BLOCK_QKV_KVFULL_GEN := generated/smollm2_block_qkv_kvfull
SMOLLM2_BLOCK_ATTENTION_INPUT_GEN := generated/smollm2_block_attention_input
SMOLLM2_BLOCK_ATTENTION_FULL_GEN := generated/smollm2_block_attention_full
SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN := generated/smollm2_block_attention_kvfull
SMOLLM2_BLOCK_ATTENTION_CALIBRATION_GEN := generated/smollm2_block_attention_calibration
SMOLLM2_BLOCK_O_PROJ_GEN := generated/smollm2_block_o_proj
SMOLLM2_BLOCK_O_PROJ_ROWS ?= 64
SMOLLM2_BLOCK_O_PROJ_ROWS128_GEN := generated/smollm2_block_o_proj_rows128
SMOLLM2_BLOCK_O_PROJ_FULL_GEN := generated/smollm2_block_o_proj_full
SMOLLM2_BLOCK_O_PROJ_FULL_PERROW_GEN := generated/smollm2_block_o_proj_full_perrow
SMOLLM2_BLOCK_O_PROJ_CALIBRATION_GEN := generated/smollm2_block_o_proj_calibration
SMOLLM2_BLOCK_O_PROJ_BUILD ?= smollm2_block_o_proj
SMOLLM2_BLOCK_O_PROJ_ECP5_MIN ?= 16
SMOLLM2_BLOCK_O_PROJ_ENGINE_RTL ?= $(SYNC_ENGINE_RTL)
SMOLLM2_BLOCK_O_PROJ_PER_ROW_ARG ?=
SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN := generated/smollm2_block_attention_residual
SMOLLM2_BLOCK_MLP_NORM_GEN := generated/smollm2_block_mlp_norm
SMOLLM2_BLOCK_MLP_PROJ_GEN := generated/smollm2_block_mlp_proj
SMOLLM2_BLOCK_MLP_PROJ_FULL_GEN := generated/smollm2_block_mlp_proj_full
SMOLLM2_BLOCK_MLP_PROJ_ROWS ?= 64
SMOLLM2_BLOCK_MLP_PROJ_BUILD ?= smollm2_block_mlp_proj
SMOLLM2_BLOCK_MLP_PROJ_ECP5_MIN ?= 32
SMOLLM2_BLOCK_SWIGLU_GEN := generated/smollm2_block_swiglu
SMOLLM2_BLOCK_DOWN_PROJ_GEN := generated/smollm2_block_down_proj
SMOLLM2_BLOCK_MLP_RESIDUAL_GEN := generated/smollm2_block_mlp_residual
SMOLLM2_BLOCK_AGGREGATE_GEN := generated/smollm2_block_aggregate
TINY_AUTOREGRESSIVE_GEN := generated/tiny_autoregressive
TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN := generated/tiny_autoregressive_memory_scale
CAPACITY_PLANNER_GEN := generated/capacity_planner
SMOLLM2_BLOCK_CALIBRATED_ROW_GEN := generated/smollm2_block_calibrated_row
SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN := generated/smollm2_block_calibrated_rows4
SMOLLM2_BLOCK_CALIBRATED_ROWS ?= 64
SMOLLM2_BLOCK_CALIBRATED_PROJECTION ?= q_proj
SMOLLM2_BLOCK_CALIBRATED_BRIDGE_MUL ?= 2
SMOLLM2_BLOCK_CALIBRATED_BRIDGE_SHIFT ?= 0
SMOLLM2_BLOCK_CALIBRATED_REQUANT_MUL ?= 311
SMOLLM2_BLOCK_CALIBRATED_REQUANT_SHIFT ?= 17
SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN ?= generated/smollm2_block_calibrated_rows$(SMOLLM2_BLOCK_CALIBRATED_ROWS)
SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD ?= smollm2_block_calibrated_rows$(SMOLLM2_BLOCK_CALIBRATED_ROWS)
SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN ?= 16
SMOLLM2_BLOCK_CALIBRATED_K_ROWS_GEN := generated/smollm2_block_calibrated_k_rows64
SMOLLM2_BLOCK_CALIBRATED_V_ROWS_GEN := generated/smollm2_block_calibrated_v_rows64
SMOLLM2_BLOCK_CALIBRATION_GEN := generated/smollm2_block_calibration
SMOLLM2_BLOCK_CALIBRATION_PROJECTION ?= q_proj
SMOLLM2_BLOCK_K_CALIBRATION_GEN := generated/smollm2_block_k_calibration
SMOLLM2_BLOCK_V_CALIBRATION_GEN := generated/smollm2_block_v_calibration
PYTHON ?= $(shell if [ -x .venv-export/bin/python ]; then printf .venv-export/bin/python; else printf python3; fi)

.PHONY: all sim lint synth rmsnorm-all sim-rmsnorm lint-rmsnorm synth-rmsnorm rmsnorm-serial-all sim-rmsnorm-serial lint-rmsnorm-serial synth-rmsnorm-serial export-sample validate-generated sim-generated lint-generated synth-generated generated-all export-smollm2-linear validate-smollm2-linear sim-smollm2-linear lint-smollm2-linear synth-smollm2-linear smollm2-linear-all export-smollm2-rmsnorm validate-smollm2-rmsnorm sim-smollm2-rmsnorm lint-smollm2-rmsnorm synth-smollm2-rmsnorm smollm2-rmsnorm-all export-smollm2-composed validate-smollm2-composed sim-smollm2-composed lint-smollm2-composed synth-smollm2-composed smollm2-composed-all export-smollm2-partition validate-smollm2-partition smollm2-partition-all export-smollm2-block-plan validate-smollm2-block-plan smollm2-block-plan-all export-smollm2-block-trace validate-smollm2-block-trace smollm2-block-trace-all export-smollm2-block-slice validate-smollm2-block-slice sim-smollm2-block-slice lint-smollm2-block-slice synth-smollm2-block-slice smollm2-block-slice-all export-smollm2-block-full-row validate-smollm2-block-full-row sim-smollm2-block-full-row lint-smollm2-block-full-row synth-smollm2-block-full-row smollm2-block-full-row-all export-smollm2-block-qkv validate-smollm2-block-qkv sim-smollm2-block-qkv lint-smollm2-block-qkv check-smollm2-block-qkv-memory check-smollm2-block-qkv-ecp5-memory smollm2-block-qkv-all export-smollm2-block-qkv-kvfull validate-smollm2-block-qkv-kvfull sim-smollm2-block-qkv-kvfull lint-smollm2-block-qkv-kvfull check-smollm2-block-qkv-kvfull-memory check-smollm2-block-qkv-kvfull-ecp5-memory smollm2-block-qkv-kvfull-all export-smollm2-block-attention-input validate-smollm2-block-attention-input sim-smollm2-block-attention-input lint-smollm2-block-attention-input check-smollm2-block-attention-input-memory check-smollm2-block-attention-input-ecp5-memory smollm2-block-attention-input-all export-smollm2-block-attention-full validate-smollm2-block-attention-full sim-smollm2-block-attention-full lint-smollm2-block-attention-full check-smollm2-block-attention-full-memory check-smollm2-block-attention-full-ecp5-memory smollm2-block-attention-full-all export-smollm2-block-attention-kvfull validate-smollm2-block-attention-kvfull sim-smollm2-block-attention-kvfull lint-smollm2-block-attention-kvfull check-smollm2-block-attention-kvfull-memory check-smollm2-block-attention-kvfull-ecp5-memory smollm2-block-attention-kvfull-all export-smollm2-block-attention-calibration validate-smollm2-block-attention-calibration smollm2-block-attention-calibration-all export-smollm2-block-o-proj validate-smollm2-block-o-proj sim-smollm2-block-o-proj lint-smollm2-block-o-proj check-smollm2-block-o-proj-memory check-smollm2-block-o-proj-ecp5-memory smollm2-block-o-proj-all smollm2-block-o-proj-rows128-all smollm2-block-o-proj-full-all smollm2-block-o-proj-full-perrow-all export-smollm2-block-o-proj-calibration validate-smollm2-block-o-proj-calibration smollm2-block-o-proj-calibration-all export-smollm2-block-calibrated-rows validate-smollm2-block-calibrated-rows sim-smollm2-block-calibrated-rows lint-smollm2-block-calibrated-rows check-smollm2-block-calibrated-rows-memory check-smollm2-block-calibrated-rows-ecp5-memory smollm2-block-calibrated-rows-all export-smollm2-block-calibrated-row validate-smollm2-block-calibrated-row sim-smollm2-block-calibrated-row lint-smollm2-block-calibrated-row check-smollm2-block-calibrated-row-memory check-smollm2-block-calibrated-row-ecp5-memory synth-smollm2-block-calibrated-row smollm2-block-calibrated-row-all export-smollm2-block-calibrated-rows4 validate-smollm2-block-calibrated-rows4 sim-smollm2-block-calibrated-rows4 lint-smollm2-block-calibrated-rows4 check-smollm2-block-calibrated-rows4-memory check-smollm2-block-calibrated-rows4-ecp5-memory smollm2-block-calibrated-rows4-all smollm2-block-calibrated-k-rows-all smollm2-block-calibrated-v-rows-all export-smollm2-block-calibration validate-smollm2-block-calibration smollm2-block-calibration-all smollm2-block-k-calibration-all smollm2-block-v-calibration-all clean
.PHONY: export-smollm2-block-attention-residual validate-smollm2-block-attention-residual sim-smollm2-block-attention-residual lint-smollm2-block-attention-residual synth-smollm2-block-attention-residual smollm2-block-attention-residual-all
.PHONY: export-smollm2-block-mlp-norm validate-smollm2-block-mlp-norm sim-smollm2-block-mlp-norm lint-smollm2-block-mlp-norm synth-smollm2-block-mlp-norm smollm2-block-mlp-norm-all
.PHONY: export-smollm2-block-mlp-proj validate-smollm2-block-mlp-proj sim-smollm2-block-mlp-proj lint-smollm2-block-mlp-proj check-smollm2-block-mlp-proj-memory check-smollm2-block-mlp-proj-ecp5-memory smollm2-block-mlp-proj-all smollm2-block-mlp-proj-full-all
.PHONY: export-smollm2-block-swiglu validate-smollm2-block-swiglu sim-smollm2-block-swiglu lint-smollm2-block-swiglu synth-smollm2-block-swiglu smollm2-block-swiglu-all
.PHONY: export-smollm2-block-down-proj validate-smollm2-block-down-proj sim-smollm2-block-down-proj lint-smollm2-block-down-proj check-smollm2-block-down-proj-memory check-smollm2-block-down-proj-ecp5-memory smollm2-block-down-proj-all
.PHONY: export-smollm2-block-mlp-residual validate-smollm2-block-mlp-residual sim-smollm2-block-mlp-residual lint-smollm2-block-mlp-residual synth-smollm2-block-mlp-residual smollm2-block-mlp-residual-all
.PHONY: export-smollm2-block-aggregate validate-smollm2-block-aggregate sim-smollm2-block-aggregate lint-smollm2-block-aggregate synth-smollm2-block-aggregate smollm2-block-aggregate-all
.PHONY: export-tiny-autoregressive validate-tiny-autoregressive sim-tiny-autoregressive lint-tiny-autoregressive synth-tiny-autoregressive tiny-autoregressive-all
.PHONY: sim-tiny-autoregressive-serial lint-tiny-autoregressive-serial synth-tiny-autoregressive-serial tiny-autoregressive-serial-all
.PHONY: sim-tiny-autoregressive-serial-rom lint-tiny-autoregressive-serial-rom synth-tiny-autoregressive-serial-rom check-tiny-autoregressive-serial-rom-memory check-tiny-autoregressive-serial-rom-ecp5-memory tiny-autoregressive-serial-rom-all
.PHONY: export-tiny-autoregressive-memory-scale validate-tiny-autoregressive-memory-scale sim-tiny-autoregressive-memory-scale lint-tiny-autoregressive-memory-scale check-tiny-autoregressive-memory-scale-ecp5-memory tiny-autoregressive-memory-scale-all
.PHONY: export-capacity-planner validate-capacity-planner capacity-planner-all

all: sim lint synth

rmsnorm-all: sim-rmsnorm lint-rmsnorm synth-rmsnorm

rmsnorm-serial-all: sim-rmsnorm-serial lint-rmsnorm-serial synth-rmsnorm-serial

generated-all: export-sample validate-generated sim-generated lint-generated synth-generated

smollm2-linear-all: export-smollm2-linear validate-smollm2-linear sim-smollm2-linear lint-smollm2-linear synth-smollm2-linear

smollm2-rmsnorm-all: export-smollm2-rmsnorm validate-smollm2-rmsnorm sim-smollm2-rmsnorm lint-smollm2-rmsnorm synth-smollm2-rmsnorm

smollm2-composed-all: export-smollm2-composed validate-smollm2-composed sim-smollm2-composed lint-smollm2-composed synth-smollm2-composed

smollm2-partition-all: export-smollm2-partition validate-smollm2-partition

smollm2-block-plan-all: export-smollm2-block-plan validate-smollm2-block-plan

smollm2-block-trace-all: export-smollm2-block-plan export-smollm2-block-trace validate-smollm2-block-trace

smollm2-block-slice-all: export-smollm2-block-slice validate-smollm2-block-slice sim-smollm2-block-slice lint-smollm2-block-slice synth-smollm2-block-slice

smollm2-block-full-row-all: export-smollm2-block-full-row validate-smollm2-block-full-row sim-smollm2-block-full-row lint-smollm2-block-full-row synth-smollm2-block-full-row

smollm2-block-qkv-all: export-smollm2-block-qkv validate-smollm2-block-qkv sim-smollm2-block-qkv lint-smollm2-block-qkv check-smollm2-block-qkv-memory check-smollm2-block-qkv-ecp5-memory

smollm2-block-qkv-kvfull-all: export-smollm2-block-qkv-kvfull validate-smollm2-block-qkv-kvfull sim-smollm2-block-qkv-kvfull lint-smollm2-block-qkv-kvfull check-smollm2-block-qkv-kvfull-memory check-smollm2-block-qkv-kvfull-ecp5-memory

smollm2-block-attention-input-all: export-smollm2-block-attention-input validate-smollm2-block-attention-input sim-smollm2-block-attention-input lint-smollm2-block-attention-input check-smollm2-block-attention-input-memory check-smollm2-block-attention-input-ecp5-memory

smollm2-block-attention-full-all: export-smollm2-block-attention-full validate-smollm2-block-attention-full sim-smollm2-block-attention-full lint-smollm2-block-attention-full check-smollm2-block-attention-full-memory check-smollm2-block-attention-full-ecp5-memory

smollm2-block-attention-kvfull-all: export-smollm2-block-attention-kvfull validate-smollm2-block-attention-kvfull sim-smollm2-block-attention-kvfull lint-smollm2-block-attention-kvfull check-smollm2-block-attention-kvfull-memory check-smollm2-block-attention-kvfull-ecp5-memory

smollm2-block-attention-calibration-all: export-smollm2-block-attention-calibration validate-smollm2-block-attention-calibration

smollm2-block-o-proj-all: export-smollm2-block-o-proj validate-smollm2-block-o-proj sim-smollm2-block-o-proj lint-smollm2-block-o-proj check-smollm2-block-o-proj-memory check-smollm2-block-o-proj-ecp5-memory

smollm2-block-o-proj-rows128-all:
	$(MAKE) smollm2-block-o-proj-all SMOLLM2_BLOCK_O_PROJ_ROWS=128 SMOLLM2_BLOCK_O_PROJ_GEN=$(SMOLLM2_BLOCK_O_PROJ_ROWS128_GEN) SMOLLM2_BLOCK_O_PROJ_BUILD=smollm2_block_o_proj_rows128 SMOLLM2_BLOCK_O_PROJ_ECP5_MIN=32

smollm2-block-o-proj-full-all:
	$(MAKE) smollm2-block-o-proj-all SMOLLM2_BLOCK_O_PROJ_ROWS=576 SMOLLM2_BLOCK_O_PROJ_GEN=$(SMOLLM2_BLOCK_O_PROJ_FULL_GEN) SMOLLM2_BLOCK_O_PROJ_BUILD=smollm2_block_o_proj_full SMOLLM2_BLOCK_O_PROJ_ECP5_MIN=144

smollm2-block-o-proj-full-perrow-all: smollm2-block-o-proj-calibration-all
	$(MAKE) smollm2-block-o-proj-all SMOLLM2_BLOCK_O_PROJ_ROWS=576 SMOLLM2_BLOCK_O_PROJ_GEN=$(SMOLLM2_BLOCK_O_PROJ_FULL_PERROW_GEN) SMOLLM2_BLOCK_O_PROJ_BUILD=smollm2_block_o_proj_full_perrow SMOLLM2_BLOCK_O_PROJ_ECP5_MIN=144 SMOLLM2_BLOCK_O_PROJ_ENGINE_RTL="$(ROW_REQUANT_ENGINE_RTL)" SMOLLM2_BLOCK_O_PROJ_PER_ROW_ARG="--per-row-calibration $(SMOLLM2_BLOCK_O_PROJ_CALIBRATION_GEN)"

smollm2-block-o-proj-calibration-all: export-smollm2-block-o-proj-calibration validate-smollm2-block-o-proj-calibration

smollm2-block-attention-residual-all: export-smollm2-block-attention-residual validate-smollm2-block-attention-residual sim-smollm2-block-attention-residual lint-smollm2-block-attention-residual synth-smollm2-block-attention-residual

smollm2-block-mlp-norm-all: export-smollm2-block-mlp-norm validate-smollm2-block-mlp-norm sim-smollm2-block-mlp-norm lint-smollm2-block-mlp-norm synth-smollm2-block-mlp-norm

smollm2-block-mlp-proj-all: export-smollm2-block-mlp-proj validate-smollm2-block-mlp-proj sim-smollm2-block-mlp-proj lint-smollm2-block-mlp-proj check-smollm2-block-mlp-proj-memory check-smollm2-block-mlp-proj-ecp5-memory

smollm2-block-mlp-proj-full-all:
	$(MAKE) smollm2-block-mlp-proj-all SMOLLM2_BLOCK_MLP_PROJ_ROWS=1536 SMOLLM2_BLOCK_MLP_PROJ_GEN=$(SMOLLM2_BLOCK_MLP_PROJ_FULL_GEN) SMOLLM2_BLOCK_MLP_PROJ_BUILD=smollm2_block_mlp_proj_full SMOLLM2_BLOCK_MLP_PROJ_ECP5_MIN=768

smollm2-block-swiglu-all: export-smollm2-block-swiglu validate-smollm2-block-swiglu sim-smollm2-block-swiglu lint-smollm2-block-swiglu

smollm2-block-down-proj-all: export-smollm2-block-down-proj validate-smollm2-block-down-proj sim-smollm2-block-down-proj lint-smollm2-block-down-proj check-smollm2-block-down-proj-memory check-smollm2-block-down-proj-ecp5-memory

smollm2-block-mlp-residual-all: export-smollm2-block-mlp-residual validate-smollm2-block-mlp-residual sim-smollm2-block-mlp-residual lint-smollm2-block-mlp-residual synth-smollm2-block-mlp-residual

smollm2-block-aggregate-all: export-smollm2-block-aggregate validate-smollm2-block-aggregate sim-smollm2-block-aggregate lint-smollm2-block-aggregate synth-smollm2-block-aggregate

tiny-autoregressive-all: export-tiny-autoregressive validate-tiny-autoregressive sim-tiny-autoregressive lint-tiny-autoregressive synth-tiny-autoregressive

tiny-autoregressive-serial-all: export-tiny-autoregressive validate-tiny-autoregressive sim-tiny-autoregressive-serial lint-tiny-autoregressive-serial synth-tiny-autoregressive-serial

tiny-autoregressive-serial-rom-all: export-tiny-autoregressive validate-tiny-autoregressive sim-tiny-autoregressive-serial-rom lint-tiny-autoregressive-serial-rom check-tiny-autoregressive-serial-rom-memory check-tiny-autoregressive-serial-rom-ecp5-memory synth-tiny-autoregressive-serial-rom

tiny-autoregressive-memory-scale-all: export-tiny-autoregressive-memory-scale validate-tiny-autoregressive-memory-scale sim-tiny-autoregressive-memory-scale lint-tiny-autoregressive-memory-scale check-tiny-autoregressive-memory-scale-ecp5-memory

capacity-planner-all: export-capacity-planner validate-capacity-planner

smollm2-block-calibrated-row-all:
	$(MAKE) smollm2-block-calibrated-rows-all SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=1 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_row SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=1

smollm2-block-calibrated-rows4-all:
	$(MAKE) smollm2-block-calibrated-rows-all SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=4 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_rows4 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=2

smollm2-block-calibrated-rows-all: export-smollm2-block-calibrated-rows validate-smollm2-block-calibrated-rows sim-smollm2-block-calibrated-rows lint-smollm2-block-calibrated-rows check-smollm2-block-calibrated-rows-memory check-smollm2-block-calibrated-rows-ecp5-memory

smollm2-block-calibrated-k-rows-all:
	$(MAKE) smollm2-block-calibrated-rows-all SMOLLM2_BLOCK_CALIBRATED_PROJECTION=k_proj SMOLLM2_BLOCK_CALIBRATED_BRIDGE_MUL=2 SMOLLM2_BLOCK_CALIBRATED_BRIDGE_SHIFT=0 SMOLLM2_BLOCK_CALIBRATED_REQUANT_MUL=275 SMOLLM2_BLOCK_CALIBRATED_REQUANT_SHIFT=17 SMOLLM2_BLOCK_CALIBRATED_ROWS=64 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_K_ROWS_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_k_rows64 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=16

smollm2-block-calibrated-v-rows-all:
	$(MAKE) smollm2-block-calibrated-rows-all SMOLLM2_BLOCK_CALIBRATED_PROJECTION=v_proj SMOLLM2_BLOCK_CALIBRATED_BRIDGE_MUL=2 SMOLLM2_BLOCK_CALIBRATED_BRIDGE_SHIFT=0 SMOLLM2_BLOCK_CALIBRATED_REQUANT_MUL=677 SMOLLM2_BLOCK_CALIBRATED_REQUANT_SHIFT=18 SMOLLM2_BLOCK_CALIBRATED_ROWS=64 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_V_ROWS_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_v_rows64 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=16

smollm2-block-calibration-all: export-smollm2-block-calibration validate-smollm2-block-calibration

smollm2-block-k-calibration-all:
	$(MAKE) smollm2-block-calibration-all SMOLLM2_BLOCK_CALIBRATION_PROJECTION=k_proj SMOLLM2_BLOCK_CALIBRATION_GEN=$(SMOLLM2_BLOCK_K_CALIBRATION_GEN)

smollm2-block-v-calibration-all:
	$(MAKE) smollm2-block-calibration-all SMOLLM2_BLOCK_CALIBRATION_PROJECTION=v_proj SMOLLM2_BLOCK_CALIBRATION_GEN=$(SMOLLM2_BLOCK_V_CALIBRATION_GEN)

$(BUILD):
	mkdir -p $(BUILD)

sim: $(BUILD)
	iverilog -g2012 -Wall -o $(BUILD)/qlinear_static_sim $(TB) $(RTL)
	vvp $(BUILD)/qlinear_static_sim

lint:
	verilator --lint-only --timing -Wall $(RTL) $(TB)

synth: $(BUILD)
	yosys -q -p "read_verilog -sv $(RTL); synth -top qlinear_static; stat" \
		-l $(BUILD)/qlinear_static_yosys.log

sim-rmsnorm: $(BUILD)
	iverilog -g2012 -Wall -o $(BUILD)/rmsnorm_static_sim $(RMSNORM_TB) $(RMSNORM_RTL)
	vvp $(BUILD)/rmsnorm_static_sim

lint-rmsnorm:
	verilator --lint-only --timing -Wall $(RMSNORM_RTL) $(RMSNORM_TB)

synth-rmsnorm: $(BUILD)
	yosys -q -p "read_verilog -sv $(RMSNORM_RTL); synth -top rmsnorm_static; stat" \
		-l $(BUILD)/rmsnorm_static_yosys.log

sim-rmsnorm-serial: $(BUILD)
	iverilog -g2012 -Wall -o $(BUILD)/rmsnorm_serial_static_sim $(RMSNORM_SERIAL_TB) $(RMSNORM_SERIAL_RTL)
	vvp $(BUILD)/rmsnorm_serial_static_sim

lint-rmsnorm-serial:
	verilator --lint-only --timing -Wall $(RMSNORM_SERIAL_RTL) $(RMSNORM_SERIAL_TB)

synth-rmsnorm-serial: $(BUILD)
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_RTL); synth -top rmsnorm_serial_static; stat" \
		-l $(BUILD)/rmsnorm_serial_static_yosys.log

export-sample:
	$(PYTHON) scripts/export_linear.py --source sample --out-dir $(GEN)

validate-generated: export-sample
	$(PYTHON) scripts/validate_linear_ir.py $(GEN)

sim-generated: $(BUILD) export-sample
	iverilog -g2012 -Wall -o $(BUILD)/qlinear_generated_sim \
		$(GEN)/tb_qlinear_generated.sv $(GEN)/qlinear_generated.sv $(ENGINE_RTL)
	vvp $(BUILD)/qlinear_generated_sim

lint-generated: export-sample
	verilator --lint-only --timing -Wall \
		$(ENGINE_RTL) $(GEN)/qlinear_generated.sv $(GEN)/tb_qlinear_generated.sv

synth-generated: $(BUILD) export-sample
	yosys -q -p "read_verilog -sv $(ENGINE_RTL) $(GEN)/qlinear_generated.sv; synth -top qlinear_generated; stat" \
		-l $(BUILD)/qlinear_generated_yosys.log

export-smollm2-linear:
	$(PYTHON) scripts/export_linear.py \
		--source hf \
		--model-dir models/SmolLM2-135M \
		--tensor model.layers.0.mlp.down_proj.weight \
		--row-limit 3 \
		--col-limit 4 \
		--out-dir $(SMOLLM2_GEN)

validate-smollm2-linear: export-smollm2-linear
	$(PYTHON) scripts/validate_linear_ir.py $(SMOLLM2_GEN)

sim-smollm2-linear: $(BUILD) export-smollm2-linear
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_linear_sim \
		$(SMOLLM2_GEN)/tb_qlinear_generated.sv $(SMOLLM2_GEN)/qlinear_generated.sv $(ENGINE_RTL)
	vvp $(BUILD)/smollm2_linear_sim

lint-smollm2-linear: export-smollm2-linear
	verilator --lint-only --timing -Wall \
		$(ENGINE_RTL) $(SMOLLM2_GEN)/qlinear_generated.sv $(SMOLLM2_GEN)/tb_qlinear_generated.sv

synth-smollm2-linear: $(BUILD) export-smollm2-linear
	yosys -q -p "read_verilog -sv $(ENGINE_RTL) $(SMOLLM2_GEN)/qlinear_generated.sv; synth -top qlinear_generated; stat" \
		-l $(BUILD)/smollm2_linear_yosys.log

export-smollm2-rmsnorm:
	$(PYTHON) scripts/export_rmsnorm.py \
		--model-dir models/SmolLM2-135M \
		--tensor model.layers.0.input_layernorm.weight \
		--dim 4 \
		--out-dir $(SMOLLM2_RMSNORM_GEN)

validate-smollm2-rmsnorm: export-smollm2-rmsnorm
	$(PYTHON) scripts/validate_rmsnorm_ir.py $(SMOLLM2_RMSNORM_GEN)

sim-smollm2-rmsnorm: $(BUILD) export-smollm2-rmsnorm
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_rmsnorm_sim \
		$(SMOLLM2_RMSNORM_GEN)/tb_rmsnorm_generated.sv $(SMOLLM2_RMSNORM_GEN)/rmsnorm_generated.sv $(RMSNORM_ENGINE_RTL) $(RMSNORM_SERIAL_ENGINE_RTL)
	vvp $(BUILD)/smollm2_rmsnorm_sim

lint-smollm2-rmsnorm: export-smollm2-rmsnorm
	verilator --lint-only --timing -Wall --top-module tb_rmsnorm_generated \
		$(RMSNORM_ENGINE_RTL) $(RMSNORM_SERIAL_ENGINE_RTL) $(SMOLLM2_RMSNORM_GEN)/rmsnorm_generated.sv $(SMOLLM2_RMSNORM_GEN)/tb_rmsnorm_generated.sv

synth-smollm2-rmsnorm: $(BUILD) export-smollm2-rmsnorm
	yosys -q -p "read_verilog -sv $(RMSNORM_ENGINE_RTL) $(RMSNORM_SERIAL_ENGINE_RTL) $(SMOLLM2_RMSNORM_GEN)/rmsnorm_generated.sv; synth -noabc -top rmsnorm_generated; stat" \
		-l $(BUILD)/smollm2_rmsnorm_yosys.log

export-smollm2-composed: export-smollm2-rmsnorm export-smollm2-linear
	$(PYTHON) scripts/export_composed.py \
		--rmsnorm-dir $(SMOLLM2_RMSNORM_GEN) \
		--linear-dir $(SMOLLM2_GEN) \
		--out-dir $(SMOLLM2_COMPOSED_GEN)

validate-smollm2-composed: export-smollm2-composed
	$(PYTHON) scripts/validate_composed_ir.py $(SMOLLM2_COMPOSED_GEN)
	$(PYTHON) scripts/validate_graph_ir.py $(SMOLLM2_COMPOSED_GEN)

sim-smollm2-composed: $(BUILD) export-smollm2-composed
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_composed_sim \
		$(SMOLLM2_COMPOSED_GEN)/tb_composed_generated.sv $(SMOLLM2_COMPOSED_GEN)/composed_generated.sv \
		$(SMOLLM2_RMSNORM_GEN)/rmsnorm_generated.sv $(SMOLLM2_GEN)/qlinear_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(RMSNORM_ENGINE_RTL) $(ENGINE_RTL)
	vvp $(BUILD)/smollm2_composed_sim

lint-smollm2-composed: export-smollm2-composed
	verilator --lint-only --timing -Wall --top-module tb_composed_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(RMSNORM_ENGINE_RTL) $(ENGINE_RTL) \
		$(SMOLLM2_RMSNORM_GEN)/rmsnorm_generated.sv $(SMOLLM2_GEN)/qlinear_generated.sv \
		$(SMOLLM2_COMPOSED_GEN)/composed_generated.sv $(SMOLLM2_COMPOSED_GEN)/tb_composed_generated.sv

synth-smollm2-composed: $(BUILD) export-smollm2-composed
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(RMSNORM_ENGINE_RTL) $(ENGINE_RTL) $(SMOLLM2_RMSNORM_GEN)/rmsnorm_generated.sv $(SMOLLM2_GEN)/qlinear_generated.sv $(SMOLLM2_COMPOSED_GEN)/composed_generated.sv; synth -noabc -top composed_generated; stat" \
		-l $(BUILD)/smollm2_composed_yosys.log

export-smollm2-partition: export-smollm2-composed
	$(PYTHON) scripts/export_partition_example.py \
		--source-dir $(SMOLLM2_COMPOSED_GEN) \
		--out-dir $(SMOLLM2_PARTITION_GEN)

validate-smollm2-partition: export-smollm2-partition
	$(PYTHON) scripts/validate_graph_ir.py $(SMOLLM2_PARTITION_GEN)

export-smollm2-block-plan:
	$(PYTHON) scripts/export_block_plan.py \
		--config models/SmolLM2-135M/config.json \
		--out-dir $(SMOLLM2_BLOCK_PLAN_GEN)

validate-smollm2-block-plan: export-smollm2-block-plan
	$(PYTHON) scripts/validate_block_plan.py $(SMOLLM2_BLOCK_PLAN_GEN)

export-smollm2-block-trace: export-smollm2-block-plan
	$(PYTHON) scripts/export_block_trace.py \
		--model-dir models/SmolLM2-135M \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--out-dir $(SMOLLM2_BLOCK_TRACE_GEN)

validate-smollm2-block-trace: export-smollm2-block-trace
	$(PYTHON) scripts/validate_block_trace.py \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN)

export-smollm2-block-slice: export-smollm2-block-trace
	$(PYTHON) scripts/export_block_slice.py \
		--model-dir models/SmolLM2-135M \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_SLICE_GEN)

validate-smollm2-block-slice: export-smollm2-block-slice
	$(PYTHON) scripts/validate_block_slice.py $(SMOLLM2_BLOCK_SLICE_GEN)

sim-smollm2-block-slice: $(BUILD) export-smollm2-block-slice
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_slice_sim \
		$(SMOLLM2_BLOCK_SLICE_GEN)/tb_block_slice_generated.sv $(SMOLLM2_BLOCK_SLICE_GEN)/block_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_slice_sim

lint-smollm2-block-slice: export-smollm2-block-slice
	verilator --lint-only --timing -Wall --top-module tb_block_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) \
		$(SMOLLM2_BLOCK_SLICE_GEN)/block_slice_generated.sv $(SMOLLM2_BLOCK_SLICE_GEN)/tb_block_slice_generated.sv

synth-smollm2-block-slice: $(BUILD) export-smollm2-block-slice
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) $(SMOLLM2_BLOCK_SLICE_GEN)/block_slice_generated.sv; synth -noabc -top block_slice_generated; stat" \
		-l $(BUILD)/smollm2_block_slice_yosys.log

export-smollm2-block-full-row: export-smollm2-block-trace
	$(PYTHON) scripts/export_block_slice.py \
		--model-dir models/SmolLM2-135M \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_FULL_ROW_GEN) \
		--in-dim 576 \
		--out-dim 1

validate-smollm2-block-full-row: export-smollm2-block-full-row
	$(PYTHON) scripts/validate_block_slice.py $(SMOLLM2_BLOCK_FULL_ROW_GEN)

sim-smollm2-block-full-row: $(BUILD) export-smollm2-block-full-row
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_full_row_sim \
		$(SMOLLM2_BLOCK_FULL_ROW_GEN)/tb_block_slice_generated.sv $(SMOLLM2_BLOCK_FULL_ROW_GEN)/block_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_full_row_sim

lint-smollm2-block-full-row: export-smollm2-block-full-row
	verilator --lint-only --timing -Wall --top-module tb_block_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) \
		$(SMOLLM2_BLOCK_FULL_ROW_GEN)/block_slice_generated.sv $(SMOLLM2_BLOCK_FULL_ROW_GEN)/tb_block_slice_generated.sv

synth-smollm2-block-full-row: $(BUILD) export-smollm2-block-full-row
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) $(SMOLLM2_BLOCK_FULL_ROW_GEN)/block_slice_generated.sv; synth -noabc -top block_slice_generated; stat" \
		-l $(BUILD)/smollm2_block_full_row_yosys.log

export-smollm2-block-qkv: export-smollm2-block-trace
	$(PYTHON) scripts/export_qkv_slice.py \
		--model-dir models/SmolLM2-135M \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_QKV_GEN) \
		--rows 64

validate-smollm2-block-qkv: export-smollm2-block-qkv
	$(PYTHON) scripts/validate_qkv_slice.py $(SMOLLM2_BLOCK_QKV_GEN)

sim-smollm2-block-qkv: $(BUILD) export-smollm2-block-qkv
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_qkv_sim \
		$(SMOLLM2_BLOCK_QKV_GEN)/tb_qkv_slice_generated.sv $(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_qkv_sim

lint-smollm2-block-qkv: export-smollm2-block-qkv
	verilator --lint-only --timing -Wall --top-module tb_qkv_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_QKV_GEN)/tb_qkv_slice_generated.sv

check-smollm2-block-qkv-memory: $(BUILD) export-smollm2-block-qkv
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv; hierarchy -top qkv_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/smollm2_block_qkv_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_qkv_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_qkv_memory_nomap_stat.json \
		--top qkv_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 3

check-smollm2-block-qkv-ecp5-memory: $(BUILD) export-smollm2-block-qkv
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv; synth_ecp5 -top qkv_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/smollm2_block_qkv_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_qkv_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_qkv_ecp5_memory_stat.json \
		--top qkv_slice_generated \
		--cell-type DP16KD \
		--min-count 48

export-smollm2-block-qkv-kvfull: export-smollm2-block-trace
	$(PYTHON) scripts/export_qkv_slice.py \
		--model-dir models/SmolLM2-135M \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_QKV_KVFULL_GEN) \
		--rows 64 \
		--q-rows 64 \
		--k-rows 192 \
		--v-rows 192

validate-smollm2-block-qkv-kvfull: export-smollm2-block-qkv-kvfull
	$(PYTHON) scripts/validate_qkv_slice.py $(SMOLLM2_BLOCK_QKV_KVFULL_GEN)

sim-smollm2-block-qkv-kvfull: $(BUILD) export-smollm2-block-qkv-kvfull
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_qkv_kvfull_sim \
		$(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/tb_qkv_slice_generated.sv $(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_qkv_kvfull_sim

lint-smollm2-block-qkv-kvfull: export-smollm2-block-qkv-kvfull
	verilator --lint-only --timing -Wall --top-module tb_qkv_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/tb_qkv_slice_generated.sv

check-smollm2-block-qkv-kvfull-memory: $(BUILD) export-smollm2-block-qkv-kvfull
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv; hierarchy -top qkv_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/smollm2_block_qkv_kvfull_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_qkv_kvfull_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_qkv_kvfull_memory_nomap_stat.json \
		--top qkv_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 3

check-smollm2-block-qkv-kvfull-ecp5-memory: $(BUILD) export-smollm2-block-qkv-kvfull
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv; synth_ecp5 -top qkv_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/smollm2_block_qkv_kvfull_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_qkv_kvfull_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_qkv_kvfull_ecp5_memory_stat.json \
		--top qkv_slice_generated \
		--cell-type DP16KD \
		--min-count 112

export-smollm2-block-attention-input: export-smollm2-block-qkv
	$(PYTHON) scripts/export_attention_input_slice.py \
		--qkv-dir $(SMOLLM2_BLOCK_QKV_GEN) \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)

validate-smollm2-block-attention-input: export-smollm2-block-attention-input
	$(PYTHON) scripts/validate_attention_input_slice.py $(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)

sim-smollm2-block-attention-input: $(BUILD) export-smollm2-block-attention-input
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_attention_input_sim \
		$(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)/tb_attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)/attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_attention_input_sim

lint-smollm2-block-attention-input: export-smollm2-block-attention-input
	verilator --lint-only --timing -Wall --top-module tb_attention_input_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)/attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)/tb_attention_input_slice_generated.sv

check-smollm2-block-attention-input-memory: $(BUILD) export-smollm2-block-attention-input
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)/attention_input_slice_generated.sv; hierarchy -top attention_input_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/smollm2_block_attention_input_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_attention_input_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_attention_input_memory_nomap_stat.json \
		--top attention_input_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 3 \
		--hierarchical

check-smollm2-block-attention-input-ecp5-memory: $(BUILD) export-smollm2-block-attention-input
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_ATTENTION_INPUT_GEN)/attention_input_slice_generated.sv; synth_ecp5 -top attention_input_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/smollm2_block_attention_input_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_attention_input_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_attention_input_ecp5_memory_stat.json \
		--top attention_input_slice_generated \
		--cell-type DP16KD \
		--min-count 48 \
		--hierarchical

export-smollm2-block-attention-full: export-smollm2-block-qkv
	$(PYTHON) scripts/export_attention_input_slice.py \
		--qkv-dir $(SMOLLM2_BLOCK_QKV_GEN) \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_ATTENTION_FULL_GEN) \
		--attention-rows 576

validate-smollm2-block-attention-full: export-smollm2-block-attention-full
	$(PYTHON) scripts/validate_attention_input_slice.py $(SMOLLM2_BLOCK_ATTENTION_FULL_GEN)

sim-smollm2-block-attention-full: $(BUILD) export-smollm2-block-attention-full
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_attention_full_sim \
		$(SMOLLM2_BLOCK_ATTENTION_FULL_GEN)/tb_attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_FULL_GEN)/attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_attention_full_sim

lint-smollm2-block-attention-full: export-smollm2-block-attention-full
	verilator --lint-only --timing -Wall --top-module tb_attention_input_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_FULL_GEN)/attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_FULL_GEN)/tb_attention_input_slice_generated.sv

check-smollm2-block-attention-full-memory: $(BUILD) export-smollm2-block-attention-full
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_ATTENTION_FULL_GEN)/attention_input_slice_generated.sv; hierarchy -top attention_input_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/smollm2_block_attention_full_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_attention_full_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_attention_full_memory_nomap_stat.json \
		--top attention_input_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 3 \
		--hierarchical

check-smollm2-block-attention-full-ecp5-memory: $(BUILD) export-smollm2-block-attention-full
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_ATTENTION_FULL_GEN)/attention_input_slice_generated.sv; synth_ecp5 -top attention_input_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/smollm2_block_attention_full_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_attention_full_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_attention_full_ecp5_memory_stat.json \
		--top attention_input_slice_generated \
		--cell-type DP16KD \
		--min-count 48 \
		--hierarchical

export-smollm2-block-attention-kvfull: export-smollm2-block-qkv-kvfull
	$(PYTHON) scripts/export_attention_input_slice.py \
		--qkv-dir $(SMOLLM2_BLOCK_QKV_KVFULL_GEN) \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN) \
		--attention-rows 576 \
		--attention-output-requant-multiplier 2 \
		--attention-output-requant-shift 0

validate-smollm2-block-attention-kvfull: export-smollm2-block-attention-kvfull
	$(PYTHON) scripts/validate_attention_input_slice.py $(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN)

sim-smollm2-block-attention-kvfull: $(BUILD) export-smollm2-block-attention-kvfull
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_attention_kvfull_sim \
		$(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN)/tb_attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN)/attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_attention_kvfull_sim

lint-smollm2-block-attention-kvfull: export-smollm2-block-attention-kvfull
	verilator --lint-only --timing -Wall --top-module tb_attention_input_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN)/attention_input_slice_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN)/tb_attention_input_slice_generated.sv

check-smollm2-block-attention-kvfull-memory: $(BUILD) export-smollm2-block-attention-kvfull
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN)/attention_input_slice_generated.sv; hierarchy -top attention_input_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/smollm2_block_attention_kvfull_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_attention_kvfull_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_attention_kvfull_memory_nomap_stat.json \
		--top attention_input_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 3 \
		--hierarchical

check-smollm2-block-attention-kvfull-ecp5-memory: $(BUILD) export-smollm2-block-attention-kvfull
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_QKV_KVFULL_GEN)/qkv_slice_generated.sv $(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN)/attention_input_slice_generated.sv; synth_ecp5 -top attention_input_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/smollm2_block_attention_kvfull_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_attention_kvfull_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_attention_kvfull_ecp5_memory_stat.json \
		--top attention_input_slice_generated \
		--cell-type DP16KD \
		--min-count 112 \
		--hierarchical

export-smollm2-block-attention-calibration: export-smollm2-block-attention-kvfull
	$(PYTHON) scripts/export_attention_calibration.py \
		--attention-dir $(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN) \
		--out-dir $(SMOLLM2_BLOCK_ATTENTION_CALIBRATION_GEN)

validate-smollm2-block-attention-calibration: export-smollm2-block-attention-calibration
	$(PYTHON) scripts/validate_attention_calibration.py $(SMOLLM2_BLOCK_ATTENTION_CALIBRATION_GEN)

export-smollm2-block-o-proj: export-smollm2-block-attention-kvfull
	$(PYTHON) scripts/export_o_proj_slice.py \
		--model-dir models/SmolLM2-135M \
		--attention-dir $(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_O_PROJ_GEN) \
		--rows $(SMOLLM2_BLOCK_O_PROJ_ROWS) \
		$(SMOLLM2_BLOCK_O_PROJ_PER_ROW_ARG)

validate-smollm2-block-o-proj: export-smollm2-block-o-proj
	$(PYTHON) scripts/validate_o_proj_slice.py $(SMOLLM2_BLOCK_O_PROJ_GEN)

sim-smollm2-block-o-proj: $(BUILD) export-smollm2-block-o-proj
	iverilog -g2012 -Wall -o $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_sim \
		$(SMOLLM2_BLOCK_O_PROJ_GEN)/tb_o_proj_slice_generated.sv \
		$(SMOLLM2_BLOCK_O_PROJ_GEN)/o_proj_slice_generated.sv \
		$(SMOLLM2_BLOCK_O_PROJ_ENGINE_RTL)
	vvp $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_sim

lint-smollm2-block-o-proj: export-smollm2-block-o-proj
	verilator --lint-only --timing -Wall --top-module tb_o_proj_slice_generated \
		$(SMOLLM2_BLOCK_O_PROJ_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_O_PROJ_GEN)/o_proj_slice_generated.sv \
		$(SMOLLM2_BLOCK_O_PROJ_GEN)/tb_o_proj_slice_generated.sv

check-smollm2-block-o-proj-memory: $(BUILD) export-smollm2-block-o-proj
	yosys -q -p "read_verilog -sv $(SMOLLM2_BLOCK_O_PROJ_ENGINE_RTL) $(SMOLLM2_BLOCK_O_PROJ_GEN)/o_proj_slice_generated.sv; hierarchy -top o_proj_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_memory_nomap_stat.json \
		--top o_proj_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 1 \
		--hierarchical

check-smollm2-block-o-proj-ecp5-memory: $(BUILD) export-smollm2-block-o-proj
	yosys -q -p "read_verilog -sv $(SMOLLM2_BLOCK_O_PROJ_ENGINE_RTL) $(SMOLLM2_BLOCK_O_PROJ_GEN)/o_proj_slice_generated.sv; synth_ecp5 -top o_proj_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/$(SMOLLM2_BLOCK_O_PROJ_BUILD)_ecp5_memory_stat.json \
		--top o_proj_slice_generated \
		--cell-type DP16KD \
		--min-count $(SMOLLM2_BLOCK_O_PROJ_ECP5_MIN) \
		--hierarchical

export-smollm2-block-o-proj-calibration: smollm2-block-o-proj-full-all
	$(PYTHON) scripts/export_o_proj_calibration.py \
		--o-proj-dir $(SMOLLM2_BLOCK_O_PROJ_FULL_GEN) \
		--out-dir $(SMOLLM2_BLOCK_O_PROJ_CALIBRATION_GEN)

validate-smollm2-block-o-proj-calibration: export-smollm2-block-o-proj-calibration
	$(PYTHON) scripts/validate_o_proj_calibration.py $(SMOLLM2_BLOCK_O_PROJ_CALIBRATION_GEN)

export-smollm2-block-attention-residual: smollm2-block-o-proj-full-perrow-all
	$(PYTHON) scripts/export_attention_residual_slice.py \
		--o-proj-dir $(SMOLLM2_BLOCK_O_PROJ_FULL_PERROW_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN)

validate-smollm2-block-attention-residual: export-smollm2-block-attention-residual
	$(PYTHON) scripts/validate_attention_residual_slice.py $(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN)

sim-smollm2-block-attention-residual: $(BUILD) export-smollm2-block-attention-residual
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_attention_residual_sim \
		$(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN)/tb_attention_residual_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN)/attention_residual_generated.sv
	vvp $(BUILD)/smollm2_block_attention_residual_sim

lint-smollm2-block-attention-residual: export-smollm2-block-attention-residual
	verilator --lint-only --timing -Wall --top-module tb_attention_residual_generated \
		$(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN)/attention_residual_generated.sv \
		$(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN)/tb_attention_residual_generated.sv

synth-smollm2-block-attention-residual: $(BUILD) export-smollm2-block-attention-residual
	yosys -q -p "read_verilog -sv $(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN)/attention_residual_generated.sv; synth -noabc -top attention_residual_generated; stat" \
		-l $(BUILD)/smollm2_block_attention_residual_yosys.log

export-smollm2-block-mlp-norm: smollm2-block-attention-residual-all
	$(PYTHON) scripts/export_mlp_norm_slice.py \
		--model-dir models/SmolLM2-135M \
		--residual-dir $(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_MLP_NORM_GEN)

validate-smollm2-block-mlp-norm: export-smollm2-block-mlp-norm
	$(PYTHON) scripts/validate_mlp_norm_slice.py $(SMOLLM2_BLOCK_MLP_NORM_GEN)

sim-smollm2-block-mlp-norm: $(BUILD) export-smollm2-block-mlp-norm
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_mlp_norm_sim \
		$(SMOLLM2_BLOCK_MLP_NORM_GEN)/tb_mlp_norm_generated.sv \
		$(SMOLLM2_BLOCK_MLP_NORM_GEN)/mlp_norm_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_mlp_norm_sim

lint-smollm2-block-mlp-norm: export-smollm2-block-mlp-norm
	verilator --lint-only --timing -Wall --top-module tb_mlp_norm_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_MLP_NORM_GEN)/mlp_norm_generated.sv \
		$(SMOLLM2_BLOCK_MLP_NORM_GEN)/tb_mlp_norm_generated.sv

synth-smollm2-block-mlp-norm: $(BUILD) export-smollm2-block-mlp-norm
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(SMOLLM2_BLOCK_MLP_NORM_GEN)/mlp_norm_generated.sv; synth -noabc -top mlp_norm_generated; stat" \
		-l $(BUILD)/smollm2_block_mlp_norm_yosys.log

export-smollm2-block-mlp-proj: validate-smollm2-block-mlp-norm
	$(PYTHON) scripts/export_mlp_proj_slice.py \
		--model-dir models/SmolLM2-135M \
		--mlp-norm-dir $(SMOLLM2_BLOCK_MLP_NORM_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_MLP_PROJ_GEN) \
		--rows $(SMOLLM2_BLOCK_MLP_PROJ_ROWS)

validate-smollm2-block-mlp-proj: export-smollm2-block-mlp-proj
	$(PYTHON) scripts/validate_mlp_proj_slice.py $(SMOLLM2_BLOCK_MLP_PROJ_GEN)

sim-smollm2-block-mlp-proj: $(BUILD) export-smollm2-block-mlp-proj
	iverilog -g2012 -Wall -o $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_sim \
		$(SMOLLM2_BLOCK_MLP_PROJ_GEN)/tb_mlp_proj_slice_generated.sv \
		$(SMOLLM2_BLOCK_MLP_PROJ_GEN)/mlp_proj_slice_generated.sv \
		$(SYNC_ENGINE_RTL)
	vvp $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_sim

lint-smollm2-block-mlp-proj: export-smollm2-block-mlp-proj
	verilator --lint-only --timing -Wall --top-module tb_mlp_proj_slice_generated \
		$(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_MLP_PROJ_GEN)/mlp_proj_slice_generated.sv \
		$(SMOLLM2_BLOCK_MLP_PROJ_GEN)/tb_mlp_proj_slice_generated.sv

check-smollm2-block-mlp-proj-memory: $(BUILD) export-smollm2-block-mlp-proj
	yosys -q -p "read_verilog -sv $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_MLP_PROJ_GEN)/mlp_proj_slice_generated.sv; hierarchy -top mlp_proj_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_memory_nomap_stat.json \
		--top mlp_proj_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 2 \
		--hierarchical

check-smollm2-block-mlp-proj-ecp5-memory: $(BUILD) export-smollm2-block-mlp-proj
	yosys -q -p "read_verilog -sv $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_MLP_PROJ_GEN)/mlp_proj_slice_generated.sv; synth_ecp5 -top mlp_proj_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/$(SMOLLM2_BLOCK_MLP_PROJ_BUILD)_ecp5_memory_stat.json \
		--top mlp_proj_slice_generated \
		--cell-type DP16KD \
		--min-count $(SMOLLM2_BLOCK_MLP_PROJ_ECP5_MIN) \
		--hierarchical

export-smollm2-block-swiglu: smollm2-block-mlp-proj-full-all
	$(PYTHON) scripts/export_swiglu_slice.py \
		--mlp-proj-dir $(SMOLLM2_BLOCK_MLP_PROJ_FULL_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_SWIGLU_GEN)

validate-smollm2-block-swiglu: export-smollm2-block-swiglu
	$(PYTHON) scripts/validate_swiglu_slice.py $(SMOLLM2_BLOCK_SWIGLU_GEN)

sim-smollm2-block-swiglu: $(BUILD) export-smollm2-block-swiglu
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_swiglu_sim \
		$(SMOLLM2_BLOCK_SWIGLU_GEN)/tb_swiglu_generated.sv \
		$(SMOLLM2_BLOCK_SWIGLU_GEN)/swiglu_generated.sv
	vvp $(BUILD)/smollm2_block_swiglu_sim

lint-smollm2-block-swiglu: export-smollm2-block-swiglu
	verilator --lint-only --timing -Wall --top-module tb_swiglu_generated \
		$(SMOLLM2_BLOCK_SWIGLU_GEN)/swiglu_generated.sv \
		$(SMOLLM2_BLOCK_SWIGLU_GEN)/tb_swiglu_generated.sv

synth-smollm2-block-swiglu: $(BUILD) export-smollm2-block-swiglu
	yosys -q -p "read_verilog -sv $(SMOLLM2_BLOCK_SWIGLU_GEN)/swiglu_generated.sv; synth -noabc -top swiglu_generated; stat" \
		-l $(BUILD)/smollm2_block_swiglu_yosys.log

export-smollm2-block-down-proj: validate-smollm2-block-swiglu
	$(PYTHON) scripts/export_down_proj_slice.py \
		--model-dir models/SmolLM2-135M \
		--swiglu-dir $(SMOLLM2_BLOCK_SWIGLU_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_DOWN_PROJ_GEN)

validate-smollm2-block-down-proj: export-smollm2-block-down-proj
	$(PYTHON) scripts/validate_down_proj_slice.py $(SMOLLM2_BLOCK_DOWN_PROJ_GEN)

sim-smollm2-block-down-proj: $(BUILD) export-smollm2-block-down-proj
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_down_proj_sim \
		$(SMOLLM2_BLOCK_DOWN_PROJ_GEN)/tb_down_proj_generated.sv \
		$(SMOLLM2_BLOCK_DOWN_PROJ_GEN)/down_proj_generated.sv \
		$(SYNC_ENGINE_RTL)
	vvp $(BUILD)/smollm2_block_down_proj_sim

lint-smollm2-block-down-proj: export-smollm2-block-down-proj
	verilator --lint-only --timing -Wall --top-module tb_down_proj_generated \
		$(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_DOWN_PROJ_GEN)/down_proj_generated.sv \
		$(SMOLLM2_BLOCK_DOWN_PROJ_GEN)/tb_down_proj_generated.sv

check-smollm2-block-down-proj-memory: $(BUILD) export-smollm2-block-down-proj
	yosys -q -p "read_verilog -sv $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_DOWN_PROJ_GEN)/down_proj_generated.sv; hierarchy -top down_proj_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/smollm2_block_down_proj_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_down_proj_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_down_proj_memory_nomap_stat.json \
		--top down_proj_generated \
		--cell-type '$$mem_v2' \
		--min-count 1 \
		--hierarchical

check-smollm2-block-down-proj-ecp5-memory: $(BUILD) export-smollm2-block-down-proj
	yosys -q -p "read_verilog -sv $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_DOWN_PROJ_GEN)/down_proj_generated.sv; synth_ecp5 -top down_proj_generated -run coarse:map_ffram; tee -q -o $(BUILD)/smollm2_block_down_proj_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/smollm2_block_down_proj_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/smollm2_block_down_proj_ecp5_memory_stat.json \
		--top down_proj_generated \
		--cell-type DP16KD \
		--min-count 384 \
		--hierarchical

export-smollm2-block-mlp-residual: validate-smollm2-block-attention-residual validate-smollm2-block-down-proj
	$(PYTHON) scripts/export_mlp_residual_slice.py \
		--attn-residual-dir $(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN) \
		--down-proj-dir $(SMOLLM2_BLOCK_DOWN_PROJ_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN)

validate-smollm2-block-mlp-residual: export-smollm2-block-mlp-residual
	$(PYTHON) scripts/validate_mlp_residual_slice.py $(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN)

sim-smollm2-block-mlp-residual: $(BUILD) export-smollm2-block-mlp-residual
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_mlp_residual_sim \
		$(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN)/tb_mlp_residual_generated.sv \
		$(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN)/mlp_residual_generated.sv
	vvp $(BUILD)/smollm2_block_mlp_residual_sim

lint-smollm2-block-mlp-residual: export-smollm2-block-mlp-residual
	verilator --lint-only --timing -Wall --top-module tb_mlp_residual_generated \
		$(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN)/mlp_residual_generated.sv \
		$(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN)/tb_mlp_residual_generated.sv

synth-smollm2-block-mlp-residual: $(BUILD) export-smollm2-block-mlp-residual
	yosys -q -p "read_verilog -sv $(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN)/mlp_residual_generated.sv; synth -noabc -top mlp_residual_generated; stat" \
		-l $(BUILD)/smollm2_block_mlp_residual_yosys.log

export-smollm2-block-aggregate: validate-smollm2-block-mlp-residual
	$(PYTHON) scripts/export_block_aggregate.py \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--qkv-dir $(SMOLLM2_BLOCK_QKV_KVFULL_GEN) \
		--attention-dir $(SMOLLM2_BLOCK_ATTENTION_KVFULL_GEN) \
		--o-proj-dir $(SMOLLM2_BLOCK_O_PROJ_FULL_PERROW_GEN) \
		--attn-residual-dir $(SMOLLM2_BLOCK_ATTENTION_RESIDUAL_GEN) \
		--mlp-norm-dir $(SMOLLM2_BLOCK_MLP_NORM_GEN) \
		--mlp-proj-dir $(SMOLLM2_BLOCK_MLP_PROJ_FULL_GEN) \
		--swiglu-dir $(SMOLLM2_BLOCK_SWIGLU_GEN) \
		--down-proj-dir $(SMOLLM2_BLOCK_DOWN_PROJ_GEN) \
		--mlp-residual-dir $(SMOLLM2_BLOCK_MLP_RESIDUAL_GEN) \
		--out-dir $(SMOLLM2_BLOCK_AGGREGATE_GEN)

validate-smollm2-block-aggregate: export-smollm2-block-aggregate
	$(PYTHON) scripts/validate_block_aggregate.py $(SMOLLM2_BLOCK_AGGREGATE_GEN)

sim-smollm2-block-aggregate: $(BUILD) export-smollm2-block-aggregate
	iverilog -g2012 -Wall -o $(BUILD)/smollm2_block_aggregate_sim \
		$(SMOLLM2_BLOCK_AGGREGATE_GEN)/tb_smollm2_block_generated.sv \
		$(SMOLLM2_BLOCK_AGGREGATE_GEN)/smollm2_block_generated.sv
	vvp $(BUILD)/smollm2_block_aggregate_sim

lint-smollm2-block-aggregate: export-smollm2-block-aggregate
	verilator --lint-only --timing -Wall --top-module tb_smollm2_block_generated \
		$(SMOLLM2_BLOCK_AGGREGATE_GEN)/smollm2_block_generated.sv \
		$(SMOLLM2_BLOCK_AGGREGATE_GEN)/tb_smollm2_block_generated.sv

synth-smollm2-block-aggregate: $(BUILD) export-smollm2-block-aggregate
	yosys -q -p "read_verilog -sv $(SMOLLM2_BLOCK_AGGREGATE_GEN)/smollm2_block_generated.sv; synth -noabc -top smollm2_block_generated; stat" \
		-l $(BUILD)/smollm2_block_aggregate_yosys.log

export-tiny-autoregressive:
	$(PYTHON) scripts/export_tiny_autoregressive.py \
		--out-dir $(TINY_AUTOREGRESSIVE_GEN)

validate-tiny-autoregressive: export-tiny-autoregressive
	$(PYTHON) scripts/validate_tiny_autoregressive.py $(TINY_AUTOREGRESSIVE_GEN)

sim-tiny-autoregressive: $(BUILD) export-tiny-autoregressive
	iverilog -g2012 -Wall -o $(BUILD)/tiny_autoregressive_sim \
		$(TINY_AUTOREGRESSIVE_GEN)/tb_tiny_autoregressive_generated.sv \
		$(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_generated.sv
	vvp $(BUILD)/tiny_autoregressive_sim

lint-tiny-autoregressive: export-tiny-autoregressive
	verilator --lint-only --timing -Wall --top-module tb_tiny_autoregressive_generated \
		$(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_generated.sv \
		$(TINY_AUTOREGRESSIVE_GEN)/tb_tiny_autoregressive_generated.sv

synth-tiny-autoregressive: $(BUILD) export-tiny-autoregressive
	yosys -q -p "read_verilog -sv $(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_generated.sv; synth -noabc -top tiny_autoregressive_generated; stat" \
		-l $(BUILD)/tiny_autoregressive_yosys.log

sim-tiny-autoregressive-serial: $(BUILD) export-tiny-autoregressive
	iverilog -g2012 -Wall -o $(BUILD)/tiny_autoregressive_serial_sim \
		$(TINY_AUTOREGRESSIVE_GEN)/tb_tiny_autoregressive_serial_generated.sv \
		$(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_generated.sv
	vvp $(BUILD)/tiny_autoregressive_serial_sim

lint-tiny-autoregressive-serial: export-tiny-autoregressive
	verilator --lint-only --timing -Wall --top-module tb_tiny_autoregressive_serial_generated \
		$(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_generated.sv \
		$(TINY_AUTOREGRESSIVE_GEN)/tb_tiny_autoregressive_serial_generated.sv

synth-tiny-autoregressive-serial: $(BUILD) export-tiny-autoregressive
	yosys -q -p "read_verilog -sv $(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_generated.sv; synth -noabc -top tiny_autoregressive_serial_generated; stat" \
		-l $(BUILD)/tiny_autoregressive_serial_yosys.log

sim-tiny-autoregressive-serial-rom: $(BUILD) export-tiny-autoregressive
	iverilog -g2012 -Wall -o $(abspath $(BUILD))/tiny_autoregressive_serial_rom_sim \
		$(TINY_AUTOREGRESSIVE_GEN)/tb_tiny_autoregressive_serial_rom_generated.sv \
		$(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_rom_generated.sv
	cd $(TINY_AUTOREGRESSIVE_GEN) && $(abspath $(BUILD))/tiny_autoregressive_serial_rom_sim

lint-tiny-autoregressive-serial-rom: export-tiny-autoregressive
	verilator --lint-only --timing -Wall --top-module tb_tiny_autoregressive_serial_rom_generated \
		$(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_rom_generated.sv \
		$(TINY_AUTOREGRESSIVE_GEN)/tb_tiny_autoregressive_serial_rom_generated.sv

check-tiny-autoregressive-serial-rom-memory: $(BUILD) export-tiny-autoregressive
	yosys -q -p "read_verilog -sv $(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_rom_generated.sv; hierarchy -top tiny_autoregressive_serial_rom_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/tiny_autoregressive_serial_rom_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/tiny_autoregressive_serial_rom_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/tiny_autoregressive_serial_rom_memory_nomap_stat.json \
		--top tiny_autoregressive_serial_rom_generated \
		--cell-type '$$mem_v2' \
		--min-count 4 \
		--hierarchical

check-tiny-autoregressive-serial-rom-ecp5-memory: $(BUILD) export-tiny-autoregressive
	yosys -q -p "read_verilog -sv $(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_rom_generated.sv; synth_ecp5 -top tiny_autoregressive_serial_rom_generated -run coarse:map_ffram; tee -q -o $(BUILD)/tiny_autoregressive_serial_rom_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/tiny_autoregressive_serial_rom_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/tiny_autoregressive_serial_rom_ecp5_memory_stat.json \
		--top tiny_autoregressive_serial_rom_generated \
		--cell-type '$$mem_v2' \
		--min-count 7 \
		--max-count 7
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/tiny_autoregressive_serial_rom_ecp5_memory_stat.json \
		--top tiny_autoregressive_serial_rom_generated \
		--cell-type DP16KD \
		--min-count 0 \
		--max-count 0

synth-tiny-autoregressive-serial-rom: $(BUILD) export-tiny-autoregressive
	yosys -q -p "read_verilog -sv $(TINY_AUTOREGRESSIVE_GEN)/tiny_autoregressive_serial_rom_generated.sv; synth -noabc -top tiny_autoregressive_serial_rom_generated; stat" \
		-l $(BUILD)/tiny_autoregressive_serial_rom_yosys.log

export-tiny-autoregressive-memory-scale:
	$(PYTHON) scripts/export_tiny_memory_scale.py \
		--out-dir $(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN)

validate-tiny-autoregressive-memory-scale: export-tiny-autoregressive-memory-scale
	$(PYTHON) scripts/validate_tiny_memory_scale.py $(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN)

sim-tiny-autoregressive-memory-scale: $(BUILD) export-tiny-autoregressive-memory-scale
	iverilog -g2012 -Wall -o $(abspath $(BUILD))/tiny_autoregressive_memory_scale_sim \
		$(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN)/tb_tiny_autoregressive_memory_scale_generated.sv \
		$(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN)/tiny_autoregressive_memory_scale_generated.sv
	cd $(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN) && $(abspath $(BUILD))/tiny_autoregressive_memory_scale_sim

lint-tiny-autoregressive-memory-scale: export-tiny-autoregressive-memory-scale
	verilator --lint-only --timing -Wall --top-module tb_tiny_autoregressive_memory_scale_generated \
		$(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN)/tiny_autoregressive_memory_scale_generated.sv \
		$(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN)/tb_tiny_autoregressive_memory_scale_generated.sv

check-tiny-autoregressive-memory-scale-ecp5-memory: $(BUILD) export-tiny-autoregressive-memory-scale
	yosys -q -p "read_verilog -sv $(TINY_AUTOREGRESSIVE_MEMORY_SCALE_GEN)/tiny_autoregressive_memory_scale_generated.sv; synth_ecp5 -top tiny_autoregressive_memory_scale_generated -run coarse:map_ffram; tee -q -o $(BUILD)/tiny_autoregressive_memory_scale_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/tiny_autoregressive_memory_scale_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/tiny_autoregressive_memory_scale_ecp5_memory_stat.json \
		--top tiny_autoregressive_memory_scale_generated \
		--cell-type DP16KD \
		--min-count 74 \
		--max-count 74

export-capacity-planner:
	$(PYTHON) scripts/export_capacity_planner.py \
		--out-dir $(CAPACITY_PLANNER_GEN)

validate-capacity-planner: export-capacity-planner
	$(PYTHON) scripts/validate_capacity_planner.py $(CAPACITY_PLANNER_GEN)

export-smollm2-block-calibrated-rows: export-smollm2-block-trace
	$(PYTHON) scripts/export_block_slice.py \
		--model-dir models/SmolLM2-135M \
		--plan-dir $(SMOLLM2_BLOCK_PLAN_GEN) \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN) \
		--projection $(SMOLLM2_BLOCK_CALIBRATED_PROJECTION) \
		--in-dim 576 \
		--out-dim $(SMOLLM2_BLOCK_CALIBRATED_ROWS) \
		--weight-scale-rows 64 \
		--bridge-multiplier $(SMOLLM2_BLOCK_CALIBRATED_BRIDGE_MUL) \
		--bridge-shift $(SMOLLM2_BLOCK_CALIBRATED_BRIDGE_SHIFT) \
		--qlinear-requant-multiplier $(SMOLLM2_BLOCK_CALIBRATED_REQUANT_MUL) \
		--qlinear-shift $(SMOLLM2_BLOCK_CALIBRATED_REQUANT_SHIFT) \
		--weight-storage readmemh_sync

validate-smollm2-block-calibrated-rows: export-smollm2-block-calibrated-rows
	$(PYTHON) scripts/validate_block_slice.py $(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN)

sim-smollm2-block-calibrated-rows: $(BUILD) export-smollm2-block-calibrated-rows
	iverilog -g2012 -Wall -o $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_sim \
		$(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN)/tb_block_slice_generated.sv $(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN)/block_slice_generated.sv \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) $(SYNC_ENGINE_RTL)
	vvp $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_sim

lint-smollm2-block-calibrated-rows: export-smollm2-block-calibrated-rows
	verilator --lint-only --timing -Wall --top-module tb_block_slice_generated \
		$(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) $(SYNC_ENGINE_RTL) \
		$(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN)/block_slice_generated.sv $(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN)/tb_block_slice_generated.sv

check-smollm2-block-calibrated-rows-memory: $(BUILD) export-smollm2-block-calibrated-rows
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN)/block_slice_generated.sv; hierarchy -top block_slice_generated; proc; opt; memory -nomap; opt; tee -q -o $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_memory_nomap_stat.json stat -json" \
		-l $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_memory_nomap.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_memory_nomap_stat.json \
		--top block_slice_generated \
		--cell-type '$$mem_v2' \
		--min-count 1

check-smollm2-block-calibrated-rows-ecp5-memory: $(BUILD) export-smollm2-block-calibrated-rows
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN)/block_slice_generated.sv; synth_ecp5 -top block_slice_generated -run coarse:map_ffram; tee -q -o $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_ecp5_memory_stat.json stat -json" \
		-l $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_ecp5_memory.log
	$(PYTHON) scripts/validate_yosys_memory.py $(BUILD)/$(SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD)_ecp5_memory_stat.json \
		--top block_slice_generated \
		--cell-type DP16KD \
		--min-count $(SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN)

synth-smollm2-block-calibrated-row: $(BUILD) export-smollm2-block-calibrated-row
	yosys -q -p "read_verilog -sv $(RMSNORM_SERIAL_ENGINE_RTL) $(ENGINE_RTL) $(SYNC_ENGINE_RTL) $(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN)/block_slice_generated.sv; synth -noabc -top block_slice_generated; stat" \
		-l $(BUILD)/smollm2_block_calibrated_row_yosys.log

export-smollm2-block-calibrated-row:
	$(MAKE) export-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=1 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_row SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=1

validate-smollm2-block-calibrated-row:
	$(MAKE) validate-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=1 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_row SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=1

sim-smollm2-block-calibrated-row:
	$(MAKE) sim-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=1 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_row SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=1

lint-smollm2-block-calibrated-row:
	$(MAKE) lint-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=1 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_row SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=1

check-smollm2-block-calibrated-row-memory:
	$(MAKE) check-smollm2-block-calibrated-rows-memory SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=1 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_row SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=1

check-smollm2-block-calibrated-row-ecp5-memory:
	$(MAKE) check-smollm2-block-calibrated-rows-ecp5-memory SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=1 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROW_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_row SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=1

export-smollm2-block-calibrated-rows4:
	$(MAKE) export-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=4 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_rows4 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=2

validate-smollm2-block-calibrated-rows4:
	$(MAKE) validate-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=4 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_rows4 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=2

sim-smollm2-block-calibrated-rows4:
	$(MAKE) sim-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=4 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_rows4 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=2

lint-smollm2-block-calibrated-rows4:
	$(MAKE) lint-smollm2-block-calibrated-rows SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=4 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_rows4 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=2

check-smollm2-block-calibrated-rows4-memory:
	$(MAKE) check-smollm2-block-calibrated-rows-memory SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=4 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_rows4 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=2

check-smollm2-block-calibrated-rows4-ecp5-memory:
	$(MAKE) check-smollm2-block-calibrated-rows-ecp5-memory SMOLLM2_BLOCK_CALIBRATED_PROJECTION=q_proj SMOLLM2_BLOCK_CALIBRATED_ROWS=4 SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN=$(SMOLLM2_BLOCK_CALIBRATED_ROWS4_GEN) SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD=smollm2_block_calibrated_rows4 SMOLLM2_BLOCK_CALIBRATED_ROWS_ECP5_MIN=2

export-smollm2-block-calibration: export-smollm2-block-trace
	$(PYTHON) scripts/export_block_calibration.py \
		--model-dir models/SmolLM2-135M \
		--trace-dir $(SMOLLM2_BLOCK_TRACE_GEN) \
		--out-dir $(SMOLLM2_BLOCK_CALIBRATION_GEN) \
		--projection $(SMOLLM2_BLOCK_CALIBRATION_PROJECTION)

validate-smollm2-block-calibration: export-smollm2-block-calibration
	$(PYTHON) scripts/validate_block_calibration.py $(SMOLLM2_BLOCK_CALIBRATION_GEN)

clean:
	rm -rf $(BUILD)
