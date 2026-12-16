// Sixteen row-major A tiles. Reads are registered for the GEMM prefetch.
module input_buffer (
    input wire clk, write_enable,
    input wire [9:0] write_address, read_address,
    input wire [7:0] write_data,
    output reg signed [7:0] read_data
);
    reg [7:0] memory [0:1023];

    always @(posedge clk) begin
        if (write_enable)
            memory[write_address] <= write_data;
        read_data <= memory[read_address];
    end
endmodule
