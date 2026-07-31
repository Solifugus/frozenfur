`timescale 1ns/1ps

module qlinear_sync_engine_row_requant #(
    parameter int IN_DIM = 4,
    parameter int OUT_DIM = 3,
    parameter int IN_W = 8,
    parameter int W_W = 8,
    parameter int ACC_W = 32,
    parameter int OUT_W = 16,
    parameter int REQUANT_MUL_W = 16,
    parameter int SHIFT_W = 6,
    parameter int ROW_ADDR_W = (OUT_DIM <= 2) ? 1 : $clog2(OUT_DIM),
    parameter int COL_ADDR_W = (IN_DIM <= 2) ? 1 : $clog2(IN_DIM)
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [IN_DIM*IN_W-1:0] input_vec,
    input  logic signed [W_W-1:0] weight_value,
    input  logic signed [ACC_W-1:0] bias_value,
    input  logic signed [REQUANT_MUL_W-1:0] requant_mul_value,
    input  logic [SHIFT_W-1:0] requant_shift_value,
    output logic [ROW_ADDR_W-1:0] weight_row,
    output logic [COL_ADDR_W-1:0] weight_col,
    output logic [ROW_ADDR_W-1:0] bias_row,
    output logic [ROW_ADDR_W-1:0] requant_row,
    output logic busy,
    output logic done,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    localparam int IN_IDX_W = (IN_DIM <= 2) ? 1 : $clog2(IN_DIM);
    localparam int OUT_IDX_W = (OUT_DIM <= 2) ? 1 : $clog2(OUT_DIM);

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_WAIT_WEIGHT
    } state_t;

    state_t state;
    logic signed [ACC_W-1:0] acc;
    logic [IN_IDX_W-1:0] in_idx;
    logic [OUT_IDX_W-1:0] out_idx;
    logic [1:0] weight_wait;

    assign weight_row = ROW_ADDR_W'(out_idx);
    assign weight_col = COL_ADDR_W'(in_idx);
    assign requant_row = ROW_ADDR_W'(out_idx);
    always_comb begin
        bias_row = ROW_ADDR_W'(out_idx);
        if (start && !busy) begin
            bias_row = '0;
        end else if (
            state == ST_WAIT_WEIGHT &&
            weight_wait <= 2'd1 &&
            int'(in_idx) == IN_DIM - 1 &&
            int'(out_idx) != OUT_DIM - 1
        ) begin
            bias_row = ROW_ADDR_W'(out_idx + 1'b1);
        end
    end

    function automatic logic signed [IN_W-1:0] input_at(
        input logic signed [IN_DIM*IN_W-1:0] vec,
        input int idx
    );
        input_at = vec[idx*IN_W +: IN_W];
    endfunction

    function automatic logic signed [OUT_W-1:0] quantize_sat(
        input logic signed [ACC_W-1:0] value,
        input logic signed [REQUANT_MUL_W-1:0] multiplier,
        input logic [SHIFT_W-1:0] shift
    );
        localparam int REQUANT_W = ACC_W + REQUANT_MUL_W;
        logic signed [REQUANT_W-1:0] scaled;
        logic signed [ACC_W-1:0] shifted;
        logic signed [ACC_W-1:0] out_max;
        logic signed [ACC_W-1:0] out_min;
        begin
            scaled = value * REQUANT_W'(multiplier);
            shifted = ACC_W'(scaled >>> shift);
            out_max = {{(ACC_W-OUT_W){1'b0}}, 1'b0, {(OUT_W-1){1'b1}}};
            out_min = {{(ACC_W-OUT_W){1'b1}}, 1'b1, {(OUT_W-1){1'b0}}};
            if (shifted > out_max) begin
                quantize_sat = {1'b0, {(OUT_W-1){1'b1}}};
            end else if (shifted < out_min) begin
                quantize_sat = {1'b1, {(OUT_W-1){1'b0}}};
            end else begin
                quantize_sat = shifted[OUT_W-1:0];
            end
        end
    endfunction

    always_ff @(posedge clk) begin
        logic signed [ACC_W-1:0] next_acc;

        if (rst) begin
            state <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            in_idx <= '0;
            out_idx <= '0;
            weight_wait <= '0;
            acc <= '0;
            output_vec <= '0;
        end else begin
            done <= 1'b0;

            case (state)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        in_idx <= '0;
                        out_idx <= '0;
                        acc <= bias_value;
                        weight_wait <= 2'd2;
                        state <= ST_WAIT_WEIGHT;
                    end
                end

                ST_WAIT_WEIGHT: begin
                    busy <= 1'b1;
                    if (weight_wait > 2'd1) begin
                        weight_wait <= weight_wait - 1'b1;
                    end else begin
                        next_acc = acc + (input_at(input_vec, int'(in_idx)) * weight_value);

                        if (int'(in_idx) == IN_DIM - 1) begin
                            output_vec[out_idx*OUT_W +: OUT_W] <=
                                quantize_sat(next_acc, requant_mul_value, requant_shift_value);
                            in_idx <= '0;

                            if (int'(out_idx) == OUT_DIM - 1) begin
                                busy <= 1'b0;
                                done <= 1'b1;
                                out_idx <= '0;
                                acc <= '0;
                                state <= ST_IDLE;
                            end else begin
                                out_idx <= out_idx + 1'b1;
                                acc <= bias_value;
                                weight_wait <= 2'd2;
                            end
                        end else begin
                            acc <= next_acc;
                            in_idx <= in_idx + 1'b1;
                            weight_wait <= 2'd2;
                        end
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end
endmodule
