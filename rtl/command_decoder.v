module command_decoder (
    input wire clk, reset, frame_valid,
    input wire [7:0] opcode, address, write_data,
    input wire busy, done,
    input wire [31:0] result,
    output reg [7:0] read_data,
    output reg [3:0] m, n, k,
    output wire start, write_a, write_b,
    output wire [5:0] result_address
);
    reg bad_dimension;
    wire write_register = frame_valid && opcode == 8'h00 && !busy;
    wire valid_dimensions = m >= 1 && m <= 8 && n >= 1 && n <= 8 && k >= 1 && k <= 8;
    wire start_request = write_register && address == 8'h00 && write_data[0];
    assign start = start_request && valid_dimensions;
    assign write_a = write_register && address[7:6] == 2'b01;
    assign write_b = write_register && address[7:6] == 2'b10;

    // Result addresses C0..FF select one cell. Opcode 01 reads registers;
    // opcodes 10..13 select the four little-endian result byte lanes.
    assign result_address = address[5:0];
    always @(posedge clk) begin
        if (reset) begin
            m <= 0;
            n <= 0;
            k <= 0;
            bad_dimension <= 0;
        end else begin
            if (start_request)
                bad_dimension <= !valid_dimensions;
            if (write_register) begin
                case (address)
                    8'h01: m <= (write_data <= 8) ? write_data[3:0] : 4'd0;
                    8'h02: n <= (write_data <= 8) ? write_data[3:0] : 4'd0;
                    8'h03: k <= (write_data <= 8) ? write_data[3:0] : 4'd0;
                    default: begin end
                endcase
            end
        end
    end

    always @* begin
        read_data = 0;
        if (opcode == 8'h01) begin
            case (address)
                8'h00: read_data = {5'b0, bad_dimension, done, busy};
                8'h01: read_data = {4'b0, m};
                8'h02: read_data = {4'b0, n};
                8'h03: read_data = {4'b0, k};
                8'h04: read_data = 8'ha5;
                default: begin end
            endcase
        end else if (address[7:6] == 2'b11 && done && !busy && !bad_dimension) begin
            case (opcode)
                8'h10: read_data = result[7:0];
                8'h11: read_data = result[15:8];
                8'h12: read_data = result[23:16];
                8'h13: read_data = result[31:24];
                default: begin end
            endcase
        end
    end
endmodule
