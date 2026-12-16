# SmallVTA V4 expanded RTL

Hello Chat! I don't know if the TAs are going to read this but I hope so. I highly recommend not to try and compile this, sicne it took me like 4 hours to do it myself. Upload the .bin file, it's easier!

| File | Responsibility |
| --- | --- |
| top.v | Clock division, reset, fixed-point quantization, and module connections |
| spi_slave.v | SPI mode 0 framing and burst transfer |
| command_decoder.v | Register map, command validation, and result-byte selection |
| gemm_engine.v | Datapath wiring and eight output-column lanes |
| controller_fsm.v | Row, term, tile, and repeat sequencing and cycle counting |
| input_buffer.v | Registered reads and writes for sixteen input tiles |
| weight_buffer.v | One column's weight bank across sixteen tiles, instantiated once per lane |
| output_buffer.v | One column's INT32 result bank across sixteen tiles, instantiated once per lane |
| mac.v | Signed INT8 product and INT32 accumulation, instantiated once per lane |

 
