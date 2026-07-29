`timescale 1ns/1ps

module qlinear_static #(
    parameter int IN_DIM = 4,
    parameter int OUT_DIM = 3,
    parameter int IN_W = 8,
    parameter int W_W = 8,
    parameter int ACC_W = 32,
    parameter int OUT_W = 16,
    parameter int SHIFT = 4
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [IN_DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    localparam int IN_IDX_W = (IN_DIM <= 2) ? 1 : $clog2(IN_DIM);
    localparam int OUT_IDX_W = (OUT_DIM <= 2) ? 1 : $clog2(OUT_DIM);

    logic signed [ACC_W-1:0] acc;
    logic [IN_IDX_W-1:0] in_idx;
    logic [OUT_IDX_W-1:0] out_idx;

    function automatic logic signed [IN_W-1:0] input_at(
        input logic signed [IN_DIM*IN_W-1:0] vec,
        input int idx
    );
        input_at = vec[idx*IN_W +: IN_W];
    endfunction

    function automatic logic signed [W_W-1:0] weight_at(
        input logic [7:0] row,
        input logic [7:0] col
    );
        case ({row[7:0], col[7:0]})
            16'h0000: weight_at =  8'sd3;
            16'h0001: weight_at = -8'sd2;
            16'h0002: weight_at =  8'sd1;
            16'h0003: weight_at =  8'sd4;
            16'h0100: weight_at = -8'sd1;
            16'h0101: weight_at =  8'sd5;
            16'h0102: weight_at =  8'sd2;
            16'h0103: weight_at = -8'sd3;
            16'h0200: weight_at =  8'sd2;
            16'h0201: weight_at =  8'sd2;
            16'h0202: weight_at = -8'sd4;
            16'h0203: weight_at =  8'sd1;
            default:  weight_at =  8'sd0;
        endcase
    endfunction

    function automatic logic signed [ACC_W-1:0] bias_at(input logic [7:0] row);
        case (row)
            0:       bias_at = 32'sd16;
            1:       bias_at = -32'sd8;
            2:       bias_at = 32'sd4;
            default: bias_at = 32'sd0;
        endcase
    endfunction

    function automatic logic signed [OUT_W-1:0] quantize_sat(
        input logic signed [ACC_W-1:0] value
    );
        logic signed [ACC_W-1:0] shifted;
        logic signed [ACC_W-1:0] out_max;
        logic signed [ACC_W-1:0] out_min;
        begin
            shifted = value >>> SHIFT;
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
        if (rst) begin
            busy <= 1'b0;
            done <= 1'b0;
            in_idx <= '0;
            out_idx <= '0;
            acc <= '0;
            output_vec <= '0;
        end else begin
            done <= 1'b0;

            if (start && !busy) begin
                busy <= 1'b1;
                in_idx <= '0;
                out_idx <= '0;
                acc <= bias_at(0);
            end else if (busy) begin
                acc <= acc + (input_at(input_vec, int'(in_idx)) * weight_at(8'(out_idx), 8'(in_idx)));

                if (int'(in_idx) == IN_DIM - 1) begin
                    output_vec[out_idx*OUT_W +: OUT_W] <=
                        quantize_sat(acc + (input_at(input_vec, int'(in_idx)) * weight_at(8'(out_idx), 8'(in_idx))));
                    in_idx <= '0;

                    if (int'(out_idx) == OUT_DIM - 1) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        out_idx <= '0;
                        acc <= '0;
                    end else begin
                        out_idx <= out_idx + 1'b1;
                        acc <= bias_at(8'(out_idx + 1'b1));
                    end
                end else begin
                    in_idx <= in_idx + 1'b1;
                end
            end
        end
    end
endmodule
