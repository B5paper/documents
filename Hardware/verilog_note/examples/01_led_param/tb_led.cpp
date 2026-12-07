#include <verilated.h>
#include "Vled_blink.h" // 对应你的模块名 led_blink
#include <iostream>

// 仿真时间单位（这里假设为 1ns，与 Verilator 默认一致）
vluint64_t main_time = 0;

double sc_time_stamp() {
    return main_time;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    // 1. 实例化 DUT（Device Under Test）
    // 注意：因为你的模块是参数化的，这里需要传递与 RTL 默认值不同的参数
    // 为了仿真快速，把 CLK_FREQ 改小，比如 1000 Hz，BLINK_FREQ 改 10 Hz
    Vled_blink* dut = new Vled_blink;
    
    // 如果你需要在 C++ 中覆盖参数，可以使用 Verilated 模型构造函数（取决于生成方式）
    // 但更简单的方法是在编译 Verilator 时用 -G 参数覆盖，或者在 RTL 中直接改小参数值进行仿真。
    // 这里假设我们已经在 RTL 或编译选项中把频率改小了。

    // 2. 初始化信号
    dut->clk = 0;
    dut->rst_n = 0; // 复位有效（低电平）
    
    // 保持复位一段时间
    for (int i = 0; i < 10; i++) {
        dut->clk = !dut->clk;
        dut->eval();
        main_time += 5; // 假设半周期 5 个时间单位
    }
    
    dut->rst_n = 1; // 释放复位
    
    bool last_led = 0;
    int toggle_count = 0;

    // 3. 主仿真循环
    // 仿真运行一段时间，比如 2000 个时钟周期
    for (int cycle = 0; cycle < 2000; cycle++) {
        // 产生时钟上升沿
        dut->clk = 1;
        dut->eval(); // 计算组合逻辑和时序逻辑
        main_time += 5;
        
        // 检查 LED 是否翻转（在时钟上升沿后检查）
        if (dut->led != last_led) {
            toggle_count++;
            std::cout << "Time " << main_time 
                      << ": LED toggled to " << (int)dut->led 
                      << " (Toggle #" << toggle_count << ")" << std::endl;
            last_led = dut->led;
        }
        
        // 产生时钟下降沿
        dut->clk = 0;
        dut->eval();
        main_time += 5;
    }

    // 4. 清理
    dut->final();
    delete dut;

    std::cout << "Simulation finished. Total toggles: " << toggle_count << std::endl;
    return 0;
}
