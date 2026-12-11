module controller_fsm (
    input wire clk, reset, start, last_term, last_cell,
    output wire busy, clear, accumulate, store,
    output reg done
);
    localparam IDLE = 3'd0, CLEAR = 3'd1, FETCH = 3'd2,
               MULTIPLY = 3'd3, STORE = 3'd4;
    reg [2:0] state;
    assign busy = state != IDLE;
    assign clear = state == CLEAR;
    assign accumulate = state == MULTIPLY;
    assign store = state == STORE;

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            done <= 0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    state <= CLEAR;
                    done <= 0;
                end
                CLEAR: state <= FETCH;
                FETCH: state <= MULTIPLY;
                MULTIPLY: state <= last_term ? STORE : FETCH;
                STORE: begin
                    if (last_cell) begin
                        state <= IDLE;
                        done <= 1;
                    end else begin
                        state <= CLEAR;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
