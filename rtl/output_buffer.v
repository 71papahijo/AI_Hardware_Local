module output_buffer (
    input wire clk, write_enable,
    input wire [5:0] write_address, read_address,
    input wire signed [31:0] data_in,
    output reg [31:0] data_out
);
    reg [31:0] memory [0:63];
    always @(posedge clk) begin
        if (write_enable)
            memory[write_address] <= data_in;
        data_out <= memory[read_address];
    end
endmodule
