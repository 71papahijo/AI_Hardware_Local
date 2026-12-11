`timescale 1ns/1ps
module tb_top;
    reg clk = 0, sck = 0, cs_n = 1, mosi = 0;
    wire miso;
    reg [7:0] received, status;
    reg signed [31:0] result;
    integer lane, poll;
    top dut(clk, sck, cs_n, mosi, miso);
    always #5 clk = !clk;
    initial begin
        #2000000;
        $fatal(1, "SPI test timed out");
    end

    task frame(input [31:0] tx, input integer count, output reg [7:0] rx);
        integer bit_index;
        begin
            rx = 0;
            cs_n = 0;
            #250;
            for (bit_index = 31; bit_index > 31 - count; bit_index = bit_index - 1) begin
                mosi = tx[bit_index];
                #500;
                sck = 1;
                rx = {rx[6:0], miso};
                #500;
                sck = 0;
            end
            cs_n = 1;
            #500;
            if (miso !== 1'bz)
                $fatal(1, "MISO should release when deselected");
        end
    endtask

    task write_reg(input [7:0] address, data);
        frame({8'h00, address, data, 8'h00}, 32, received);
    endtask

    task check_result(input [7:0] address, input integer expected);
        begin
            for (lane = 0; lane < 4; lane = lane + 1) begin
                frame({8'h10 + lane[7:0], address, 16'h0}, 32, received);
                result[lane * 8 +: 8] = received;
            end
            if (result !== expected)
                $fatal(1, "SPI result %02x: expected %0d, got %0d", address, expected, result);
        end
    endtask

    initial begin
        #1000;
        frame(32'h01040000, 32, received);
        if (received !== 8'ha5)
            $fatal(1, "Bad SPI signature %02x", received);

        write_reg(1, 1);
        write_reg(2, 2);
        write_reg(3, 9);
        write_reg(0, 1);
        frame(32'h01000000, 32, status);
        if (status !== 8'h04)
            $fatal(1, "Expected invalid dimensions, got %02x", status);

        frame(32'h00030100, 24, received);
        frame(32'h01030000, 32, received);
        if (received !== 0)
            $fatal(1, "Aborted write changed dimension");

        write_reg(3, 2);
        write_reg(8'h40, -2);
        write_reg(8'h41, 3);
        write_reg(8'h80, 4);
        write_reg(8'h81, 7);
        write_reg(8'h88, -5);
        write_reg(8'h89, 6);
        write_reg(0, 1);
        status = 0;
        for (poll = 0; poll < 5 && status != 2; poll = poll + 1)
            frame(32'h01000000, 32, status);
        if (status !== 2)
            $fatal(1, "Expected done, got %02x", status);
        check_result(8'hc0, -23);
        check_result(8'hc1, 4);
        $display("PASS tb_top");
        $finish;
    end
endmodule
