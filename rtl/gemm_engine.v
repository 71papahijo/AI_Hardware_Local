// SmallVTA v4. Eight columns in parallel, 16 slots of 8x8 per memory.
// Synchronous RAM prefetch follows the eight-lane v2 schedule.
module gemm_engine(input clk,reset,start,copy,input [3:0] m,n,k,
 input write_a,write_b,input [9:0] load_address,result_address,
 input [7:0] load_data,quantized,output reg [31:0] result,
 output wire busy,output reg done,output reg [31:0] cycles,
 input preserve,feedback,batch,input [15:0] count,
 input [3:0] last_a,last_b,input pool);
 localparam IDLE=0, PRIME=1, RUN=2, STORE=3, COPY=4;
 reg [2:0] state,row,term,col;
 reg [3:0] ai,bi,ci;
 reg [15:0] remaining;
 reg batching,again;
 reg [6:0] pos;
 wire [6:0] dest=pos-2;
 wire [2:0] fetch=state==RUN ? term+3'd1 : 0;
 wire [9:0] rd=state==COPY ? {4'd0,pos[5:0]} : result_address;
 wire [6:0] cr=state==PRIME ? {ci,row} : rd[9:3];
 wire accumulate=preserve || bi!=0;
 wire pooling=batching && pool && bi==last_b;
 assign busy=state!=IDLE;
 reg [7:0] inputs_ram[0:1023];
 reg signed [7:0] a;
 wire [31:0] outputs[0:7];
 wire copying=state==COPY && pos>=2;
 wire [9:0] wr=copying ? {4'd0,dest[5:0]} : load_address;
 always @(posedge clk) begin
    if(write_a || copying) inputs_ram[wr]<=copying ? quantized : load_data;
    a<=inputs_ram[{ai,row,fetch}];
    col<=rd[2:0];
    result<=outputs[col];
    if(reset) begin
        state<=IDLE; done<=0; cycles<=0; row<=0; term<=0;
        ai<=0; bi<=0; ci<=0; remaining<=0; batching<=0; again<=0; pos<=0;
    end else begin
        if(busy) cycles<=cycles+1;
        case(state)
        IDLE: if(start || copy) begin
            state<=copy ? COPY : PRIME;
            row<=0; term<=0; ai<=0; bi<=0; ci<=0;
            remaining<=feedback ? count : 1;
            batching<=batch; again<=0; pos<=0; done<=0; cycles<=0;
        end
        PRIME: state<=RUN;
        RUN: if(term==k-1) begin state<=STORE; term<=0; end
             else term<=term+1;
        STORE: begin
            row<=row+1; state<=PRIME;
            if(row==m-1) begin
                row<=0;
                if(batching && ai!=last_a) begin
                    ai<=ai+1;
                    if(bi==last_b) begin bi<=0; ci<=ci+1; end
                    else bi<=bi+1;
                end else if(remaining>1) begin
                    pos<=0; state<=COPY; again<=1; remaining<=remaining-1;
                end else begin state<=IDLE; done<=1; end
            end
        end
        // Two pipeline stages: RAM read, then output-column selection.
        COPY: begin
            pos<=pos+1;
            if(pos==65) begin
                state<=again ? PRIME : IDLE; done<=!again;
            end
        end
        default: state<=IDLE;
        endcase
    end
 end
 genvar j;
 generate for(j=0;j<8;j=j+1) begin: lane
    reg [7:0] weights[0:127];
    reg [31:0] sums[0:127];
    reg signed [7:0] b;
    reg signed [31:0] acc,previous,maximum;
    wire signed [15:0] product=a*b;
    wire signed [31:0] base=term!=0 ? acc : accumulate ? previous : 32'sd0;
    // Four consecutive rows encode one 2x2 spatial window per channel.
    wire signed [31:0] peak=(row[1:0]==0 || acc>maximum) ? acc : maximum;
    always @(posedge clk) begin
        if(write_b && load_address[2:0]==j) weights[load_address[9:3]]<=load_data;
        b<=weights[{bi,fetch}];
        previous<=sums[cr];
        if(state==RUN) acc<=base+product;
        if(state==STORE && j<n) begin
            maximum<=peak;
            sums[{ci,row}]<=pooling ? peak : acc;
        end
    end
    assign outputs[j]=previous;
 end endgenerate
endmodule
