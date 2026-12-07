# led blink example readme

Verilog LED 闪烁示例

这个 example 给出一个参数化的实现：通过 CLK_FREQ 和 BLINK_FREQ 两个参数自动算出分频计数，带异步低有效复位。换平台只需要改参数，不用手算计数。


**要点说明**

| 点 | 说明 |
|---|---|
| `HALF_PERIOD` | 计到这个值就翻转一次，因此 LED 完整周期 = `1/BLINK_FREQ` 秒 |
| `$clog2` | 自动算计数器位宽（Verilog-2001/2005 之后综合工具都支持） |
| 复位 | 异步低有效，符合大部分 FPGA 开发板按键/管脚约定；如需高有效改成 `posedge rst` 即可 |
| 误差 | 若 `CLK_FREQ` 不能被 `2*BLINK_FREQ` 整除，会有很小频率误差（ppm 级），肉眼不可见 |


testbench 仿真时把 `CLK_FREQ` 改小，是为了**别让仿真跑几秒钟真时间**。上板时再用真实频率（比如 50MHz）实例化即可。

**上板实例化示例**

```verilog
led_blink #(
    .CLK_FREQ  (50_000_000),   // 50 MHz 板载晶振
    .BLINK_FREQ(2)             // 每秒闪 2 次
) u_led (
    .clk  (sys_clk),
    .rst_n(sys_rst_n),
    .led  (led_pin)
);
```

**可选扩展**

- **同步复位**版本：把敏感列表改成 `always @(posedge clk)`，复位判断写成 `if (!rst_n)`，综合结果更省资源、时序更干净，但复位释放要满足建立时间。
- **呼吸灯**：把 `led <= ~led` 换成 PWM 占空比随时间线性变化即可。
- **多颗 LED 不同频率**：把 `HALF_PERIOD` 和计数器拆成多个实例，每个实例传不同 `BLINK_FREQ`。

需要我给出**呼吸灯**或**同步复位 + 多 LED 输出**的版本吗？


tb_led.cpp 是 verilator C++ testbench 代码。

编译命令：

```bash
verilator --cc --exe --build -Wall \
    -GCLK_FREQ=1000 -GBLINK_FREQ=10 \
    led_blink.v tb_led.cpp \
    --top-module led_blink \
    -Mdir obj_dir
```

* -G 参数: 覆盖模块参数（把时钟频率设小）, 为了在仿真中快速看到结果

* -GCLK_FREQ=1000：将 CLK_FREQ 覆盖为 1000，这样分频计数器很小，仿真跑得快。

* --build：告诉 Verilator 直接调用 make 编译生成可执行文件。

补充：如果你的 testbench 逻辑很简单（只是产生时钟和复位），其实也可以直接用 SystemVerilog 写 testbench（即你上一轮那种 tb_led_blink.sv），然后让 Verilator 的 --binary 模式自动处理 main 函数。但如果你需要在 testbench 里做文件读写、复杂算法比对，用上面这种 C++ 方式会更灵活。

