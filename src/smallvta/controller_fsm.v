// Shares the row and term schedule across all eight output lanes.
module controller_fsm (
    input wire clk, reset, start, copy,
    input wire [3:0] m, k,
    input wire feedback, batch,
    input wire [15:0] count,
    input wire [3:0] last_a, last_b,
    output wire busy, priming, running, storing, copying,
    output reg done,
    output reg [31:0] cycles,
    output reg [2:0] row, term,
    output reg [3:0] a_slot, b_slot, c_slot,
    output reg [6:0] copy_position,
    output reg batching
);
    localparam IDLE = 0, PRIME = 1, RUN = 2, STORE = 3, COPY = 4;

    reg [2:0] state;
    reg [15:0] remaining;
    reg repeat_after_copy;

    assign busy = state != IDLE;
    assign priming = state == PRIME;
    assign running = state == RUN;
    assign storing = state == STORE;
    assign copying = state == COPY;

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            done <= 0;
            cycles <= 0;
            row <= 0;
            term <= 0;
            a_slot <= 0;
            b_slot <= 0;
            c_slot <= 0;
            remaining <= 0;
            batching <= 0;
            repeat_after_copy <= 0;
            copy_position <= 0;
        end else begin
            if (busy)
                cycles <= cycles + 1;
            case (state)
                IDLE: if (start || copy) begin
                    state <= copy ? COPY : PRIME;
                    row <= 0;
                    term <= 0;
                    a_slot <= 0;
                    b_slot <= 0;
                    c_slot <= 0;
                    remaining <= feedback ? count : 1;
                    batching <= batch;
                    repeat_after_copy <= 0;
                    copy_position <= 0;
                    done <= 0;
                    cycles <= 0;
                end
                PRIME: state <= RUN;
                RUN: if (term == k - 1) begin
                    state <= STORE;
                    term <= 0;
                end else begin
                    term <= term + 1;
                end
                STORE: begin
                    row <= row + 1;
                    state <= PRIME;
                    if (row == m - 1) begin
                        row <= 0;
                        if (batching && a_slot != last_a) begin
                            a_slot <= a_slot + 1;
                            if (b_slot == last_b) begin
                                b_slot <= 0;
                                c_slot <= c_slot + 1;
                            end else begin
                                b_slot <= b_slot + 1;
                            end
                        end else if (remaining > 1) begin
                            copy_position <= 0;
                            state <= COPY;
                            repeat_after_copy <= 1;
                            remaining <= remaining - 1;
                        end else begin
                            state <= IDLE;
                            done <= 1;
                        end
                    end
                end
                // Two read pipeline stages, then 64 quantized writes.
                COPY: begin
                    copy_position <= copy_position + 1;
                    if (copy_position == 65) begin
                        state <= repeat_after_copy ? PRIME : IDLE;
                        done <= !repeat_after_copy;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
