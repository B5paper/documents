`timescale 1ns/1ps

module tb_led_blink;

    localparam integer CLK_FREQ   = 1_000;   // 仿真用 1 kHz
    localparam integer BLINK_FREQ = 10;      // 10 Hz 闪烁

    reg  clk   = 0;
    reg  rst_n = 0;
    wire led;

    // 生成 1 kHz 时钟 -> 周期 1 ms
    always #500_000 clk = ~clk;   // 500us 半周期

    led_blink #(
        .CLK_FREQ  (CLK_FREQ),
        .BLINK_FREQ(BLINK_FREQ)
    ) dut (
        .clk  (clk),
        .rst_n(rst_n),
        .led  (led)
    );

    initial begin
        rst_n = 0;
        #2_000_000;        // 复位保持 2ms
        rst_n = 1;
        #200_000_000;      // 跑 200ms，应看到 2 个完整闪烁周期
        $stop;
    end

endmodule
