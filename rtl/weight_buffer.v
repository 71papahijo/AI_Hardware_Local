module weight_buffer (
    input wire clk, write_enable,
    input wire [5:0] write_address, read_address,
    input wire [7:0] data_in,
    output wire signed [7:0] data_out
);
    input_buffer storage(clk, write_enable, write_address, read_address, data_in, data_out);
endmodule
