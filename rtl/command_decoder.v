module command_decoder (
    input wire clk, reset, frame_valid,
    input wire [7:0] opcode, address, write_data,
    input wire busy, done,
    input wire [31:0] result,
    output reg [7:0] read_data,
    output reg [3:0] m, n, k,
    output wire start, write_a, write_b,
    output wire [5:0] result_address,
    input wire [7:0] read_index,
    input wire [31:0] cycles,
    input wire [7:0] quantized,
    output reg [3:0] shift,
    output reg relu,
    output wire copy,
    output reg [15:0] count,
    output reg [3:0] last_a,last_b,
    output reg preserve,pool
);
    reg bad_dimension;
    wire write_register = frame_valid && opcode == 8'h00 && !busy;
    wire valid_dimensions = m >= 1 && m <= 8 && n >= 1 && n <= 8 && k >= 1 && k <= 8;
    wire start_request = write_register && address == 8'h00 && write_data[0];
    // 01 single, 03 feedback, 05 batch. Full tiles for feedback/pooling.
    wire full_tile = m==8 && n==8 && k==8;
    // A batch must contain an integer number of complete reduction groups.
    function complete;
        input [3:0] a,b;
        reg [15:0] mask;
        begin
            case(b)
                4'd0: mask=16'hffff;
                4'd1: mask=16'haaaa;
                4'd2: mask=16'h4924;
                4'd3: mask=16'h8888;
                4'd4: mask=16'h4210;
                4'd5: mask=16'h0820;
                4'd6: mask=16'h2040;
                4'd7: mask=16'h8080;
                4'd8: mask=16'h0100;
                4'd9: mask=16'h0200;
                4'd10: mask=16'h0400;
                4'd11: mask=16'h0800;
                4'd12: mask=16'h1000;
                4'd13: mask=16'h2000;
                4'd14: mask=16'h4000;
                4'd15: mask=16'h8000;
            endcase
            complete=mask[a];
        end
    endfunction
    wire legal = valid_dimensions && (write_data==1 ||
        (write_data==3 && full_tile && !preserve && count!=0) ||
        (write_data==5 && n==8 && k==8 && (!pool || m==8) &&
         complete(last_a,last_b)));
    assign start = start_request && legal;
    assign write_a = write_register && address[7:6] == 2'b01;
    assign write_b = write_register && address[7:6] == 2'b10;

    // Result addresses C0..FF select one cell. Opcode 01 reads registers;
    // opcodes 10..13 select the four little-endian result byte lanes.
    assign result_address = opcode==8'h22 ? read_index[7:2] :
                            opcode==8'h24 ? {read_index[3],2'b11,read_index[2:0]} :
                            opcode==8'h23 ? read_index[5:0] : address[5:0];
    assign copy = write_register && address==6 && write_data[0] && done && !bad_dimension;
    always @(posedge clk) begin
        if (reset) begin
            preserve<=0; pool<=0; count<=1; last_a<=0; last_b<=0; shift <= 0; relu <= 0; m <= 0;
            n <= 0;
            k <= 0;
            bad_dimension <= 0;
        end else begin
            if (start_request)
                bad_dimension <= !legal;
            if (write_register) begin
                case (address)
                    8'h0c: preserve<=write_data[0];
                    8'h0d: count[7:0]<=write_data;
                    8'h0e: count[15:8]<=write_data;
                    8'h0f: last_a<=write_data[3:0];
                    8'h10: last_b<=write_data[3:0];
                    8'h11: pool<=write_data[0];
                    8'h05: begin shift <= write_data[3:0]; relu <= write_data[4]; end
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
                8'h00: read_data = {5'b0, bad_dimension, done && !bad_dimension, busy};
                8'h01: read_data = {4'b0, m};
                8'h02: read_data = {4'b0, n};
                8'h03: read_data = {4'b0, k};
                8'h07: read_data = 8'h04;
                8'h12: read_data = 8;
                8'h08: read_data = cycles[7:0];
                8'h09: read_data = cycles[15:8];
                8'h0a: read_data = cycles[23:16];
                8'h0b: read_data = cycles[31:24];
                8'h04: read_data = 8'ha5;
                default: begin end
            endcase
        end else if (done && !busy && !bad_dimension && opcode==8'h22)
            read_data = result[read_index[1:0]*8 +: 8];
        else if (done && !busy && !bad_dimension && (opcode==8'h23 || opcode==8'h24))
            read_data = quantized;
        else if (address[7:6] == 2'b11 && done && !busy && !bad_dimension) begin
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
