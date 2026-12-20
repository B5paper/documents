# simpy note

## cache

* 使用 simpy 化简逻辑表达式的一个 example

    这是一个 2 位的全加器

    ```py
    from sympy import symbols
    from sympy.logic import simplify_logic
    # from sympy.abc import x, y, z

    a0, a1, b0, b1, cin, s0, s1, c1, cout = symbols('a0 a1 b0 b1 cin s0 s1 c1 cout')

    s0 = a0 ^ b0 ^ cin
    s1 = a1 ^ b1 ^ c1
    c1 = a0 & b0 | a0 & cin | b0 & cin
    cout = a1 & b1 | a1 & c1 | b1 & c1

    simplify_logic(s0)
    simplify_logic(s1)
    simplify_logic(cout)
    ```

    经过 verilog 代码和 testbench 验证，这些化简结果都是对的。

## topics

