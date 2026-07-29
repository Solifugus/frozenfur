`timescale 1ns/1ps

module tb_rmsnorm_serial_static;
    localparam int DIM = 4;
    localparam int IN_W = 16;
    localparam int OUT_W = 16;

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic signed [DIM*IN_W-1:0] input_vec;
    logic signed [DIM*OUT_W-1:0] output_vec;

    rmsnorm_serial_static dut (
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

    function automatic logic signed [OUT_W-1:0] out_at(input int pos);
        out_at = output_vec[pos*OUT_W +: OUT_W];
    endfunction

    task automatic set_input(
        input logic signed [15:0] x0,
        input logic signed [15:0] x1,
        input logic signed [15:0] x2,
        input logic signed [15:0] x3
    );
        begin
            input_vec[0*IN_W +: IN_W] = x0;
            input_vec[1*IN_W +: IN_W] = x1;
            input_vec[2*IN_W +: IN_W] = x2;
            input_vec[3*IN_W +: IN_W] = x3;
        end
    endtask

    task automatic run_case(
        input logic signed [15:0] x0,
        input logic signed [15:0] x1,
        input logic signed [15:0] x2,
        input logic signed [15:0] x3,
        input logic signed [15:0] y0,
        input logic signed [15:0] y1,
        input logic signed [15:0] y2,
        input logic signed [15:0] y3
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

            $display("output=(%0d,%0d,%0d,%0d)", out_at(0), out_at(1), out_at(2), out_at(3));
            if (out_at(0) !== y0 || out_at(1) !== y1 || out_at(2) !== y2 || out_at(3) !== y3) begin
                $display("FAIL expected=(%0d,%0d,%0d,%0d)", y0, y1, y2, y3);
                $fatal;
            end
        end
    endtask

    initial begin
        $dumpfile("build/rmsnorm_serial_static.vcd");
        $dumpvars(0, tb_rmsnorm_serial_static);
        input_vec = '0;
        repeat (2) @(negedge clk);
        rst = 1'b0;

        run_case(16'sd120, -16'sd80, 16'sd40, -16'sd160,
                 16'sd240, -16'sd240, 16'sd40, -16'sd320);
        run_case(16'sd64, 16'sd64, -16'sd64, -16'sd64,
                 16'sd256, 16'sd384, -16'sd128, -16'sd256);

        $display("PASS");
        $finish;
    end
endmodule
