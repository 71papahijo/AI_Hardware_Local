module top (
    input wire clk_100mhz, spi_sck, spi_cs_n, spi_mosi,
    output wire spi_miso
);
    reg [1:0] clock_divider = 0;
    always @(posedge clk_100mhz)
        clock_divider <= clock_divider + 1'b1;

    wire clk = clock_divider[1];
    reg [3:0] startup_reset = 4'hf;
    always @(posedge clk)
        startup_reset <= {startup_reset[2:0], 1'b0};

    wire reset = startup_reset[3];
    wire [7:0] opcode, address, write_data, read_data;
    wire frame_valid, busy, done, start, write_a, write_b;
    wire [3:0] m, n, k;
    wire [5:0] result_address;
    wire [31:0] result;

    spi_slave spi(clk, reset, spi_sck, spi_cs_n, spi_mosi, spi_miso,
                  opcode, address, write_data, frame_valid, read_data);
    command_decoder decode(clk, reset, frame_valid, opcode, address, write_data,
                           busy, done, result, read_data, m, n, k,
                           start, write_a, write_b, result_address);
    gemm_engine gemm(clk, reset, start, m, n, k, write_a, write_b,
                     address[5:0], result_address, write_data, result, busy, done);
endmodule
