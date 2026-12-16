// One output column across sixteen C tiles.
module output_buffer (
    input wire clk, write_enable,
    input wire [6:0] write_address, read_address,
    input wire [31:0] write_data,
    output reg signed [31:0] read_data
);
    reg [31:0] memory [0:127];

    always @(posedge clk) begin
        read_data <= memory[read_address];
        if (write_enable)
            memory[write_address] <= write_data;
    end
endmodule
