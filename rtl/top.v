module top (
    input wire clk_100mhz, spi_sck, spi_cs_n, spi_mosi,
    output wire spi_miso
);
    reg [1:0] clock_divider = 0;
    always @(posedge clk_100mhz)
        clock_divider <= clock_divider + 1'b1;

    wire clk = clock_divider[1];
    reg [3:0] startup_reset = 4'hf;
    always @(posedge clk)
        startup_reset <= {startup_reset[2:0], 1'b0};

    wire reset = startup_reset[3];
    wire [7:0] op,addr,din,dout;
    wire [9:0] wi,ri;
    wire [5:0] ra;
    wire valid,busy,done,start,wa,wb,copy,relu;
    wire [3:0] m,n,k,shift;
    wire [31:0] result,cycles;
    wire signed [31:0] scaled = $signed(result) >>> shift;
    wire [7:0] q = (relu && scaled<0) ? 0 : scaled>127 ? 127 :
                   scaled < -128 ? 8'h80 : scaled[7:0];
    wire [15:0] count;
    wire [3:0] last_a,last_b;
    wire preserve,pool;
    spi_slave spi(clk,reset,spi_sck,spi_cs_n,spi_mosi,spi_miso,
                  op,addr,din,valid,dout,wi,ri);
    command_decoder decode(clk,reset,valid,op,addr,din,busy,done,result,
        dout,m,n,k,start,wa,wb,ra,ri[7:0],cycles,q,shift,relu,copy,
        count,last_a,last_b,preserve,pool);
    wire burst = valid && !busy;
    // Full slots stream in row-major order. Opcode 25 packs only row 0
    // from each slot to cut down the fully connected input transfer.
    wire [9:0] offset = op==8'h25 ? {wi[6:3],3'b0,wi[2:0]} : wi;
    wire [9:0] load = op==0 ? {4'd0,addr[5:0]} : {addr[3:0]+offset[9:6],offset[5:0]};
    wire [3:0] slot = op==8'h22 ? addr[3:0] :
                      op==8'h23 ? addr[3:0]+ri[9:6] :
                      op==8'h24 ? addr[3:0]+ri[7:4] : 4'b0;
    gemm_engine engine(clk,reset,start,copy,m,n,k,
        wa || (burst && (op==8'h20 || (op==8'h25 && wi<128))),wb || (burst && op==8'h21),
        load,{slot,ra},din,q,result,busy,done,cycles,preserve,
        din[1],din[2],count,last_a,last_b,pool);
endmodule
