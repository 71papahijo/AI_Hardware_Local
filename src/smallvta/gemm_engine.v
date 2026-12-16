// SmallVTA V4 datapath. Eight parallel columns share one row/term schedule.
module gemm_engine (
    input wire clk, reset, start, copy,
    input wire [3:0] m, n, k,
    input wire write_a, write_b,
    input wire [9:0] load_address, result_address,
    input wire [7:0] load_data, quantized,
    output reg [31:0] result,
    output wire busy, done,
    output wire [31:0] cycles,
    input wire preserve, feedback, batch,
    input wire [15:0] count,
    input wire [3:0] last_a, last_b,
    input wire pool
);
    wire priming, running, storing, copying, batching;
    wire [2:0] row, term;
    wire [3:0] a_slot, b_slot, c_slot;
    wire [6:0] copy_position;

    controller_fsm controller (
        .clk(clk), .reset(reset), .start(start), .copy(copy),
        .m(m), .k(k), .feedback(feedback), .batch(batch),
        .count(count), .last_a(last_a), .last_b(last_b),
        .busy(busy), .priming(priming), .running(running), .storing(storing),
        .copying(copying), .done(done), .cycles(cycles),
        .row(row), .term(term), .a_slot(a_slot), .b_slot(b_slot), .c_slot(c_slot),
        .copy_position(copy_position), .batching(batching)
    );

    wire [2:0] fetch_term = running ? term + 3'd1 : 3'd0;
    wire [9:0] read_address = copying ? {4'd0, copy_position[5:0]} : result_address;
    wire [6:0] c_read = priming ? {c_slot, row} : read_address[9:3];
    wire accumulate = preserve || b_slot != 0;
    wire pooling = batching && pool && b_slot == last_b;

    wire copy_write = copying && copy_position >= 2;
    wire [6:0] copy_destination = copy_position - 2;
    wire [9:0] a_write = copy_write ? {4'd0, copy_destination[5:0]} : load_address;
    wire signed [7:0] a;
    input_buffer input_tiles (
        .clk(clk), .write_enable(write_a || copy_write), .write_address(a_write),
        .write_data(copy_write ? quantized : load_data),
        .read_address({a_slot, row, fetch_term}), .read_data(a)
    );

    reg [2:0] selected_column;
    wire [31:0] column_data [0:7];
    always @(posedge clk) begin
        selected_column <= read_address[2:0];
        result <= column_data[selected_column];
    end

    genvar j;
    generate for (j = 0; j < 8; j = j + 1) begin: lane
        wire signed [7:0] b;
        wire signed [31:0] acc, previous;
        reg signed [31:0] maximum;
        wire store_column = storing && j < n;
        // Four consecutive rows encode one 2x2 pooling window per channel.
        wire signed [31:0] peak = (row[1:0] == 0 || acc > maximum) ? acc : maximum;

        weight_buffer weight_tiles (
            .clk(clk), .write_enable(write_b && load_address[2:0] == j),
            .write_address(load_address[9:3]), .write_data(load_data),
            .read_address({b_slot, fetch_term}), .read_data(b)
        );

        mac compute (
            .clk(clk), .run(running), .first_term(term == 0), .accumulate(accumulate),
            .a(a), .b(b), .previous_sum(previous), .accumulator(acc)
        );

        output_buffer output_tiles (
            .clk(clk), .write_enable(store_column), .write_address({c_slot, row}),
            .write_data(pooling ? peak : acc), .read_address(c_read),
            .read_data(previous)
        );

        always @(posedge clk)
            if (store_column)
                maximum <= peak;

        assign column_data[j] = previous;
    end endgenerate
endmodule
