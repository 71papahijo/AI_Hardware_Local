`timescale 1ns/1ps
module tb_gemm;
    reg clk = 0, reset = 1, start = 0, write_a = 0, write_b = 0;
    reg [3:0] m = 0, n = 0, k = 0;
    reg [5:0] load_address = 0, result_address = 0;
    reg [7:0] load_data = 0;
    wire [31:0] result;
    wire busy, done;
    integer a_values [0:63];
    integer b_values [0:63];

    gemm_engine dut(clk, reset, start, m, n, k, write_a, write_b,
                    load_address, result_address, load_data, result, busy, done);
    always #5 clk = !clk;
    initial begin
        #100000;
        $fatal(1, "GEMM test timed out");
    end

    task run_matrix(input integer rows, columns, inner, extremes);
        integer row, col, t, expected;
        begin
            m = rows;
            n = columns;
            k = inner;
            for (row = 0; row < rows; row = row + 1)
                for (t = 0; t < inner; t = t + 1) begin
                    load_address = row * 8 + t;
                    a_values[load_address] = extremes ? -128 : (row * 7 - t * 3 - 2);
                    load_data = a_values[load_address];
                    write_a = 1;
                    @(negedge clk);
                end
            write_a = 0;
            for (t = 0; t < inner; t = t + 1)
                for (col = 0; col < columns; col = col + 1) begin
                    load_address = t * 8 + col;
                    b_values[load_address] = extremes ? -128 : (col * 2 + t - 3);
                    load_data = b_values[load_address];
                    write_b = 1;
                    @(negedge clk);
                end
            write_b = 0;
            start = 1;
            @(negedge clk);
            start = 0;
            if (busy !== 1 || done !== 0)
                $fatal(1, "Start did not set busy and clear done");
            wait (done);
            @(negedge clk);
            if (busy !== 0)
                $fatal(1, "Busy stayed high");
            for (row = 0; row < rows; row = row + 1)
                for (col = 0; col < columns; col = col + 1) begin
                    expected = 0;
                    for (t = 0; t < inner; t = t + 1)
                        expected = expected + a_values[row * 8 + t] * b_values[t * 8 + col];
                    result_address = row * 8 + col;
                    @(negedge clk);
                    if (result !== expected)
                        $fatal(1, "GEMM [%0d,%0d]: expected %0d, got %0d",
                               row, col, expected, $signed(result));
                end
        end
    endtask

    initial begin
        @(negedge clk);
        reset = 0;
        run_matrix(2, 3, 4, 0);
        run_matrix(8, 8, 8, 1);
        run_matrix(1, 1, 1, 0);
        $display("PASS tb_gemm");
        $finish;
    end
endmodule
