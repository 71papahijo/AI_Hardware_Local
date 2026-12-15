// SPI mode 0, MSB first. Three header bytes, then one or more data bytes.
module spi_slave (
    input wire clk, reset, spi_sck, spi_cs_n, spi_mosi,
    output wire spi_miso,
    output reg [7:0] opcode, address, write_data,
    output reg frame_valid,
    input wire [7:0] read_data,
    output reg [9:0] write_index,
    output reg [9:0] read_index
);
    reg [1:0] sck_sync, cs_sync, mosi_sync;
    reg sck_previous;
    reg [13:0] bit_count;
    reg [7:0] rx_shift, tx_shift;
    reg miso_bit;
    wire [7:0] rx_byte = {rx_shift[6:0], mosi_sync[1]};
    assign spi_miso = spi_cs_n ? 1'bz : miso_bit;

    always @(posedge clk) begin
        if (reset) begin
            sck_sync <= 0;
            cs_sync <= 2'b11;
            mosi_sync <= 0;
            sck_previous <= 0;
            bit_count <= 0; read_index <= 0; write_index <= 0;
            rx_shift <= 0;
            tx_shift <= 0;
            miso_bit <= 0;
            opcode <= 0;
            address <= 0;
            write_data <= 0;
            frame_valid <= 0;
        end else begin
            sck_sync <= {sck_sync[0], spi_sck};
            cs_sync <= {cs_sync[0], spi_cs_n};
            mosi_sync <= {mosi_sync[0], spi_mosi};
            sck_previous <= sck_sync[1];
            frame_valid <= 0;

            if (cs_sync[1]) begin
                bit_count <= 0; read_index <= 0; write_index <= 0;
                miso_bit <= 0;
            end else if (sck_sync[1] && !sck_previous && bit_count < 8216) begin
                rx_shift <= rx_byte;
                bit_count <= bit_count + 1'b1;
                case (bit_count)
                    7: opcode <= rx_byte;
                    15: address <= rx_byte;
                    23: write_data <= rx_byte;
                    31: frame_valid <= 1;
                    default: begin end
                endcase
                // Advance after the first bit, leaving seven bits to prefetch.
                if (bit_count >= 24 && bit_count[2:0] == 0)
                    read_index <= read_index + 1'b1;
                if ((opcode==8'h20 || opcode==8'h21 || opcode==8'h25) && bit_count>=31 &&
                    bit_count[2:0]==7) begin
                    write_index <= bit_count[12:3] - 10'd3;
                    write_data <= rx_byte;
                    frame_valid <= 1;
                end
            end else if (!sck_sync[1] && sck_previous) begin
                if (bit_count >= 24 && bit_count[2:0]==0 && opcode != 8'h00) begin
                    miso_bit <= read_data[7];
                    tx_shift <= {read_data[6:0], 1'b0};
                end else if (bit_count > 24) begin
                    miso_bit <= tx_shift[7];
                    tx_shift <= {tx_shift[6:0], 1'b0};
                end else begin
                    miso_bit <= 0;
                end
            end
        end
    end
endmodule
