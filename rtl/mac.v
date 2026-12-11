module mac (
    input wire clk, reset, clear, enable,
    input wire signed [7:0] a, b,
    output reg signed [31:0] sum
);
    wire signed [15:0] product = a * b;
    always @(posedge clk) begin
        if (reset || clear)
            sum <= 0;
        else if (enable)
            sum <= sum + {{16{product[15]}}, product};
    end
endmodule
