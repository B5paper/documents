module led_blink #(
    parameter integer CLK_FREQ   = 50_000_000,  // 系统时钟频率 (Hz)
    parameter integer BLINK_FREQ = 2            // LED 完整闪烁周期频率 (Hz)
)(
    input  wire clk,      // 系统时钟
    input  wire rst_n,    // 异步复位，低有效
    output reg  led       // LED 输出
);

    // 翻转一次就是半个周期
    localparam integer HALF_PERIOD = CLK_FREQ / (2 * BLINK_FREQ);
    localparam integer CNT_WIDTH   = $clog2(HALF_PERIOD);

    reg [CNT_WIDTH-1:0] cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cnt <= {CNT_WIDTH{1'b0}};
            led <= 1'b0;
        end else if (cnt == HALF_PERIOD - 1) begin
            cnt <= {CNT_WIDTH{1'b0}};
            led <= ~led;                 // 半周期到，翻转 LED
        end else begin
            cnt <= cnt + 1'b1;
        end
    end

endmodule
