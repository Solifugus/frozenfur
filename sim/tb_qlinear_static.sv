`timescale 1ns/1ps

module tb_qlinear_static;
    localparam int IN_DIM = 4;
    localparam int OUT_DIM = 3;
    localparam int IN_W = 8;
    localparam int OUT_W = 16;

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic signed [IN_DIM*IN_W-1:0] input_vec;
    logic signed [OUT_DIM*OUT_W-1:0] output_vec;

    qlinear_static dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
        .busy(busy),
        .done(done),
        .output_vec(output_vec)
    );

    initial clk = 1'b0;

    /* verilator lint_off BLKSEQ */
    always #5 clk = ~clk;
    /* verilator lint_on BLKSEQ */

    function automatic logic signed [OUT_W-1:0] out_at(input int idx);
        out_at = output_vec[idx*OUT_W +: OUT_W];
    endfunction

    task automatic set_input(
        input logic signed [7:0] x0,
        input logic signed [7:0] x1,
        input logic signed [7:0] x2,
        input logic signed [7:0] x3
    );
        begin
            input_vec[0*IN_W +: IN_W] = x0;
            input_vec[1*IN_W +: IN_W] = x1;
            input_vec[2*IN_W +: IN_W] = x2;
            input_vec[3*IN_W +: IN_W] = x3;
        end
    endtask

    task automatic run_case(
        input logic signed [7:0] x0,
        input logic signed [7:0] x1,
        input logic signed [7:0] x2,
        input logic signed [7:0] x3,
        input logic signed [15:0] y0,
        input logic signed [15:0] y1,
        input logic signed [15:0] y2
    );
        begin
            set_input(x0, x1, x2, x3);
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            wait (busy);
            wait (done);
            @(posedge clk);

            $display("input=(%0d,%0d,%0d,%0d) output=(%0d,%0d,%0d)",
                     x0, x1, x2, x3, out_at(0), out_at(1), out_at(2));

            if (out_at(0) !== y0 || out_at(1) !== y1 || out_at(2) !== y2) begin
                $display("FAIL expected=(%0d,%0d,%0d)", y0, y1, y2);
                $fatal;
            end
        end
    endtask

    initial begin
        $dumpfile("build/qlinear_static.vcd");
        $dumpvars(0, tb_qlinear_static);

        set_input(0, 0, 0, 0);
        repeat (2) @(negedge clk);
        rst = 1'b0;

        // y = ((W*x) + b) >>> 4
        run_case(8'sd10, -8'sd3, 8'sd4, 8'sd2, 16'sd4, -16'sd2, -16'sd0);
        run_case(-8'sd8, 8'sd7, -8'sd2, 8'sd5, -16'sd1, 16'sd1, 16'sd0);

        $display("PASS");
        $finish;
    end
endmodule
