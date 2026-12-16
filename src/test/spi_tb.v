`timescale 1ns/1ps
module spi_tb;
 reg clk=0,sck=0,cs=1,mosi=0;
 wire miso;
 top dut(clk,sck,cs,mosi,miso);
 always #5 clk=~clk;
 integer count,i,j,half,rc;
 reg [7:0] data,rx;
 initial begin
    #1000;
    forever begin
        rc=$fscanf(32'h80000000,"%d %d",count,half);
        if(rc!=2 || count==0) $finish;
        if(count<0) repeat(-count) @(posedge dut.clk);
        else begin
            cs=0; #240;
            for(i=0;i<count;i=i+1) begin
                rc=$fscanf(32'h80000000,"%h",data);
                if(rc!=1) $fatal(1,"bad input");
                for(j=7;j>=0;j=j-1) begin
                    mosi=data[j]; #(half); sck=1; rx[j]=miso;
                    #(half); sck=0;
                end
                if(i<3) $write("00");
                else $write("%02x",rx);
            end
            #240; cs=1; #280;
        end
        $display(""); $fflush();
    end
 end
endmodule
