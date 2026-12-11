module gemm_engine (
    input wire clk, reset, start,
    input wire [3:0] m, n, k,
    input wire write_a, write_b,
    input wire [5:0] load_address, result_address,
    input wire [7:0] load_data,
    output wire [31:0] result,
    output wire busy, done
);
    reg [2:0] row, column, term;
    wire clear, accumulate, store;
    wire last_term = {1'b0, term} == k - 4'd1;
    wire last_column = {1'b0, column} == n - 4'd1;
    wire last_cell = ({1'b0, row} == m - 4'd1) && last_column;
    wire signed [7:0] a, b;
    wire signed [31:0] sum;

    controller_fsm control(clk, reset, start, last_term, last_cell,
                           busy, clear, accumulate, store, done);
    input_buffer inputs(clk, write_a, load_address, {row, term}, load_data, a);
    weight_buffer weights(clk, write_b, load_address, {term, column}, load_data, b);
    mac multiply(clk, reset, clear, accumulate, a, b, sum);
    output_buffer outputs(clk, store, {row, column}, result_address, sum, result);

    always @(posedge clk) begin
        if (reset || (!busy && start)) begin
            row <= 0;
            column <= 0;
            term <= 0;
        end else if (store) begin
            term <= 0;
            if (last_column) begin
                column <= 0;
                row <= row + 1'b1;
            end else begin
                column <= column + 1'b1;
            end
        end else if (accumulate && !last_term) begin
            term <= term + 1'b1;
        end
    end
endmodule
