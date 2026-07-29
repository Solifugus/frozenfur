`timescale 1ns/1ps

module rmsnorm_static #(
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
    output logic done,
    output logic signed [DIM*OUT_W-1:0] output_vec
);

    function automatic logic signed [IN_W-1:0] input_at(
        input logic signed [DIM*IN_W-1:0] vec,
        input int idx
    );
        input_at = vec[idx*IN_W +: IN_W];
    endfunction

    function automatic logic signed [WEIGHT_W-1:0] weight_at(input logic [7:0] idx);
        case (idx)
            8'd0:    weight_at = 16'sd256;
            8'd1:    weight_at = 16'sd384;
            8'd2:    weight_at = 16'sd128;
            8'd3:    weight_at = 16'sd256;
            default: weight_at = 16'sd0;
        endcase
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

    function automatic logic [ACC_W-1:0] sum_squares(input logic signed [DIM*IN_W-1:0] vec);
        logic [ACC_W-1:0] sum;
        begin
            sum = '0;
            for (int i = 0; i < DIM; i++) begin
                sum = sum + abs_square(input_at(vec, i));
            end
            sum_squares = sum;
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
        logic [ACC_W-1:0] mean_square;
        logic [7:0] denom_shift;
        logic signed [ACC_W-1:0] product;

        if (rst) begin
            done <= 1'b0;
            output_vec <= '0;
        end else begin
            done <= 1'b0;
            if (start) begin
                mean_square = (sum_squares(input_vec) / ACC_W'(DIM)) + ACC_W'(EPS);
                denom_shift = rms_power2_shift(mean_square);

                for (int i = 0; i < DIM; i++) begin
                    product = input_at(input_vec, i) * weight_at(8'(i));
                    output_vec[i*OUT_W +: OUT_W] <= saturate_out(product >>> denom_shift);
                end
                done <= 1'b1;
            end
        end
    end
endmodule
