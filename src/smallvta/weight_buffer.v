// One output column's weights across sixteen B tiles.
module weight_buffer (
    input wire clk, write_enable,
    input wire [6:0] write_address, read_address,
    input wire [7:0] write_data,
    output reg signed [7:0] read_data
);
    reg [7:0] memory [0:127];

    always @(posedge clk) begin
        if (write_enable)
            memory[write_address] <= write_data;
        read_data <= memory[read_address];
    end
endmodule
