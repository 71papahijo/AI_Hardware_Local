`timescale 1ns/1ps
module tb_mac;
    reg clk = 0, reset = 1, clear = 0, enable = 0;
    reg signed [7:0] a = 0, b = 0;
    wire signed [31:0] sum;
    mac dut(clk, reset, clear, enable, a, b, sum);
    always #5 clk = !clk;

    task check(input integer expected);
        @(negedge clk);
        if (sum !== expected)
            $fatal(1, "MAC: expected %0d, got %0d", expected, sum);
    endtask

    initial begin
        check(0);
        reset = 0;
        enable = 1;
        a = -128;
        b = -128;
        check(16384);
        b = 127;
        check(128);
        enable = 0;
        check(128);
        enable = 1;
        clear = 1;
        check(0);
        $display("PASS tb_mac");
        $finish;
    end
endmodule
