// One signed INT8 multiply-accumulate lane with an INT32 accumulator.
module mac (
    input wire clk, run, first_term, accumulate,
    input wire signed [7:0] a, b,
    input wire signed [31:0] previous_sum,
    output reg signed [31:0] accumulator
);
    wire signed [15:0] product = a * b;
    wire signed [31:0] base = first_term ?
                            (accumulate ? previous_sum : 32'sd0) : accumulator;

    always @(posedge clk)
        if (run)
            accumulator <= base + product;
endmodule
