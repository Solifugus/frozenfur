`timescale 1ns/1ps

module rmsnorm_serial_engine #(
    parameter int DIM = 4,
    parameter int IN_W = 16,
    parameter int WEIGHT_W = 16,
    parameter int OUT_W = 16,
    parameter int ACC_W = 48,
    parameter int EPS = 1
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [DIM*IN_W-1:0] input_vec,
    input  logic signed [DIM*WEIGHT_W-1:0] weight_vec,
    output logic busy,
    output logic done,
    output logic signed [DIM*OUT_W-1:0] output_vec
);

    localparam int IDX_W = (DIM <= 2) ? 1 : $clog2(DIM);

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_SUM,
        ST_OUT
    } state_t;

    state_t state;
    logic [IDX_W-1:0] idx;
    logic signed [DIM*IN_W-1:0] input_latched;
    logic [ACC_W-1:0] sum_square;
    logic [7:0] denom_shift;

    function automatic logic signed [IN_W-1:0] input_at(
        input logic signed [DIM*IN_W-1:0] vec,
        input int pos
    );
        input_at = vec[pos*IN_W +: IN_W];
    endfunction

    function automatic logic signed [WEIGHT_W-1:0] weight_at(
        input logic signed [DIM*WEIGHT_W-1:0] vec,
        input int pos
    );
        weight_at = vec[pos*WEIGHT_W +: WEIGHT_W];
    endfunction

    function automatic logic [ACC_W-1:0] abs_square(input logic signed [IN_W-1:0] value);
        logic signed [IN_W-1:0] neg_value;
        logic [IN_W-1:0] magnitude;
        begin
            neg_value = -value;
            magnitude = value < 0 ? neg_value[IN_W-1:0] : value[IN_W-1:0];
            abs_square = magnitude * magnitude;
        end
    endfunction

    function automatic logic [7:0] rms_power2_shift(input logic [ACC_W-1:0] mean_square);
        logic [7:0] msb;
        begin
            msb = 8'd0;
            for (int bit_idx = 0; bit_idx < ACC_W; bit_idx++) begin
                if (mean_square[bit_idx]) begin
                    msb = 8'(bit_idx);
                end
            end
            rms_power2_shift = (msb + 8'd1) >> 1;
        end
    endfunction

    function automatic logic signed [OUT_W-1:0] saturate_out(input logic signed [ACC_W-1:0] value);
        logic signed [ACC_W-1:0] out_max;
        logic signed [ACC_W-1:0] out_min;
        begin
            out_max = {{(ACC_W-OUT_W){1'b0}}, 1'b0, {(OUT_W-1){1'b1}}};
            out_min = {{(ACC_W-OUT_W){1'b1}}, 1'b1, {(OUT_W-1){1'b0}}};
            if (value > out_max) begin
                saturate_out = {1'b0, {(OUT_W-1){1'b1}}};
            end else if (value < out_min) begin
                saturate_out = {1'b1, {(OUT_W-1){1'b0}}};
            end else begin
                saturate_out = value[OUT_W-1:0];
            end
        end
    endfunction

    always_ff @(posedge clk) begin
        logic [ACC_W-1:0] square;
        logic [ACC_W-1:0] mean_square;
        logic signed [ACC_W-1:0] product;

        if (rst) begin
            state <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            idx <= '0;
            input_latched <= '0;
            sum_square <= '0;
            denom_shift <= '0;
            /* verilator lint_off WIDTHCONCAT */
            output_vec <= '0;
            /* verilator lint_on WIDTHCONCAT */
        end else begin
            done <= 1'b0;

            case (state)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        input_latched <= input_vec;
                        sum_square <= '0;
                        idx <= '0;
                        state <= ST_SUM;
                    end
                end

                ST_SUM: begin
                    square = abs_square(input_at(input_latched, int'(idx)));
                    if (int'(idx) == DIM - 1) begin
                        mean_square = ((sum_square + square) / ACC_W'(DIM)) + ACC_W'(EPS);
                        denom_shift <= rms_power2_shift(mean_square);
                        idx <= '0;
                        state <= ST_OUT;
                    end else begin
                        sum_square <= sum_square + square;
                        idx <= idx + 1'b1;
                    end
                end

                ST_OUT: begin
                    product = input_at(input_latched, int'(idx)) * weight_at(weight_vec, int'(idx));
                    output_vec[idx*OUT_W +: OUT_W] <= saturate_out(product >>> denom_shift);

                    if (int'(idx) == DIM - 1) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        idx <= '0;
                        state <= ST_IDLE;
                    end else begin
                        idx <= idx + 1'b1;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end
endmodule
