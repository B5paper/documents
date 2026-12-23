# awk note

## cache

* 详细讲讲 awk 中 function 的用法

    # awk 中 function 的用法详解

    awk 的 `function` 用于定义自定义函数，是 awk 编程中实现代码复用和模块化的核心机制。下面从语法、参数、返回值、作用域、递归到实战技巧全面讲解。

    ---

    ## 一、基本语法

    ```awk
    function 函数名(参数1, 参数2, ...) {
        函数体
        return 表达式
    }
    ```

    - 关键字 `function` 也可以简写为 `func`（gawk 支持，POSIX 推荐用 `function`）。
    - 函数定义可以放在 `BEGIN`、`main`、`END` 规则之前或之后，awk 会先解析所有函数定义。
    - 函数名与变量名共享命名空间，不能与内置函数（如 `length`、`substr`）重名。
    - 参数列表可以为空：`function foo() { ... }`。

    示例：

    ```awk
    function max(a, b) {
        return a > b ? a : b
    }

    BEGIN {
        print max(3, 7)   # 输出 7
    }
    ```

    ---

    ## 二、参数传递机制（重点）

    awk 的参数传递是 **按值传递**，但有一个特殊点：**数组参数按引用传递**。

    ### 1. 标量参数：按值传递

    ```awk
    function modify(x) {
        x = 100
        print "函数内:", x
    }

    BEGIN {
        a = 1
        modify(a)
        print "函数外:", a   # 仍然是 1
    }
    ```

    函数内修改标量参数不会影响调用方的变量。

    ### 2. 数组参数：按引用传递

    ```awk
    function fill(arr) {
        arr["key"] = "value"
    }

    BEGIN {
        myarr["x"] = 1
        fill(myarr)
        print myarr["key"]   # 输出 value
    }
    ```

    数组传入函数后，函数内对数组元素的增删改都会反映到调用方。

    ### 3. 未传参数当作局部变量（重要技巧）

    awk 没有显式的 `local` 关键字。**函数参数列表中，调用时未传入的额外参数会自动成为局部变量**，这是 awk 实现局部变量的惯用法：

    ```awk
    function process(str,    tmp, i, n) {   # tmp, i, n 是局部变量
        n = length(str)
        for (i = 1; i <= n; i++) {
            tmp = substr(str, i, 1)
            print tmp
        }
    }
    ```

    约定：**局部变量写在参数列表末尾，用多个空格与正式参数分隔**（空格只是书写习惯，awk 并不区分，但能提高可读性）。调用时只传 `process("abc")`，`tmp/i/n` 就是局部变量。

    ---

    ## 三、返回值

    - `return expr` 返回一个值；函数体执行到末尾没有 `return` 时，返回空值（在数值上下文为 0，字符串上下文为 `""`）。
    - 可以返回标量，也可以返回数组吗？**awk 函数不能直接返回数组**（POSIX awk 不允许）。要"返回"数组，可以把数组作为参数传入，在函数内填充（利用数组引用传递）。

    ```awk
    function splitToArray(s, arr,    n, i, parts) {
        n = split(s, parts, ",")
        for (i = 1; i <= n; i++)
            arr[i] = parts[i]
        return n
    }

    BEGIN {
        cnt = splitToArray("a,b,c", result)
        for (i = 1; i <= cnt; i++) print result[i]
    }
    ```

    ---

    ## 四、作用域规则

    - **全局变量**：在函数外定义的变量默认全局；函数内直接使用的变量（未在参数列表中）也是全局变量。
    - **局部变量**：只能通过在参数列表末尾声明"多余参数"来实现。
    - 函数内如果给一个全局变量赋值，会修改全局变量——这是常见 bug 来源，所以**函数内用到的临时变量都应放进参数列表**。

    ```awk
    function bad() {
        x = 10          # 修改了全局变量 x
    }
    function good(    x) {
        x = 10          # 局部变量 x，不影响外面
    }
    ```

    ---

    ## 五、递归

    awk 支持递归，因为每次调用有独立的局部变量空间：

    ```awk
    function fact(n) {
        if (n <= 1) return 1
        return n * fact(n - 1)
    }

    BEGIN { print fact(5) }   # 120
    ```

    递归时注意：局部变量要用参数列表声明，否则递归间会互相覆盖。

    ---

    ## 六、函数与内置函数的交互、常见细节

    1. **不能重定义内置函数名**，如 `length`、`index`、`split`。
    2. **参数个数可以少于定义个数**（未传的成为局部变量），也可以多于定义个数（多余实参被忽略）。
    3. **调用时不要写 `function` 关键字**：`max(3,7)`，不是 `function max(3,7)`。
    4. **函数定义中参数间用逗号**；调用时也用逗号。
    5. **`return` 不带表达式**等价于返回空。
    6. **函数不能嵌套定义**（不能在函数体内再写 `function`）。
    7. **数组作为参数时，函数内不能把该参数重新赋值为标量**（会报错），因为参数身份是数组。

    ---

    ## 七、实战示例

    ### 示例 1：字符串反转

    ```awk
    function reverse(s,    i, r) {
        r = ""
        for (i = length(s); i >= 1; i--)
            r = r substr(s, i, 1)
        return r
    }

    BEGIN { print reverse("hello") }   # olleh
    ```

    ### 示例 2：判断是否为素数

    ```awk
    function isPrime(n,    i) {
        if (n < 2) return 0
        for (i = 2; i * i <= n; i++)
            if (n % i == 0) return 0
        return 1
    }

    BEGIN {
        for (i = 1; i <= 20; i++)
            if (isPrime(i)) printf "%d ", i
        print ""
    }
    ```

    ### 示例 3：CSV 字段去空格并统计

    ```awk
    function trim(s) {
        gsub(/^[ \t]+|[ \t]+$/, "", s)
        return s
    }

    BEGIN { FS = "," }
    {
        for (i = 1; i <= NF; i++)
            $i = trim($i)
        print $0
    }
    ```

    ### 示例 4：数组排序辅助函数（利用 gawk 的 asort，或手写冒泡）

    ```awk
    function bubbleSort(arr,    n, i, j, t) {
        n = length(arr)
        for (i = 1; i < n; i++)
            for (j = 1; j <= n - i; j++)
                if (arr[j] > arr[j+1]) {
                    t = arr[j]; arr[j] = arr[j+1]; arr[j+1] = t
                }
    }

    BEGIN {
        a[1]=5; a[2]=2; a[3]=8; a[4]=1
        bubbleSort(a)
        for (i = 1; i <= 4; i++) print a[i]
    }
    ```

    ---

    ## 八、易错点小结

    | 易错点 | 说明 |
    |--------|------|
    | 忘记声明局部变量 | 函数内的临时变量不写进参数列表，会污染全局变量 |
    | 以为标量按引用传递 | 标量是按值传递，修改不影响调用方 |
    | 试图返回数组 | POSIX awk 不支持，需通过参数回填 |
    | 函数嵌套定义 | 语法不允许 |
    | 参数列表里用分号或关键字 `local` | awk 没有 `local`，靠"多余参数"实现 |
    | 递归时局部变量未声明 | 递归各层会共享全局变量导致错误 |

    ---

    ## 九、gawk 扩展（可选）

    - gawk 支持 `@` 间接函数调用：`@funcname(args)`（用字符串变量指定函数名）。
    - gawk 支持 `func` 简写。
    - 某些实现允许 `return` 数组，但**不可移植**，POSIX 脚本应避免。

    掌握以上内容，就能在 awk 中熟练使用自定义函数组织复杂的数据处理逻辑。核心口诀：**标量传值、数组传引用、局部变量靠多余参数声明**。

* 详细讲讲 awk 的用法

    **awk 详解**

    awk 是 Linux/Unix 下强大的文本处理工具，适合按行、按列处理结构化文本。下面从基础到进阶系统讲解。

    **一、基本工作模式**

    awk 逐行读取输入，对每一行执行 `pattern { action }` 规则：

    ```bash
    awk 'pattern { action }' file
    ```

    - **pattern**：匹配条件（可省略，表示每行都执行）

    - **action**：要执行的操作（可省略，默认打印整行）

    ```bash
    awk '{ print }' file.txt          # 打印每行（类似 cat）
    awk '/error/ { print }' file.txt  # 打印含 error 的行
    awk '/error/' file.txt            # pattern 省略 action，默认打印
    ```

    **二、字段与内置变量**

    awk 按**分隔符**把每行拆成字段，用 `$1, $2, ...` 引用：

    | 变量 | 含义 |
    |------|------|
    | `$0` | 整行内容 |
    | `$1, $2...` | 第 1、2... 个字段 |
    | `$NF` | 最后一个字段 |
    | `NF` | 当前行的字段数 |
    | `NR` | 当前处理的行号（跨文件累计） |
    | `FNR` | 当前文件内的行号 |
    | `FS` | 输入字段分隔符（默认空格/Tab） |
    | `OFS` | 输出字段分隔符（默认空格） |
    | `RS` | 输入记录分隔符（默认换行） |
    | `ORS` | 输出记录分隔符（默认换行） |
    | `FILENAME` | 当前文件名 |

    ```bash
    awk '{ print $1, $3 }' file.txt        # 打印第1、3列
    awk '{ print $NF }' file.txt           # 打印最后一列
    awk '{ print NF }' file.txt            # 打印每行字段数
    awk '{ print NR": "$0 }' file.txt      # 带行号打印
    ```

    **三、分隔符设置**

    ```bash
    # -F 指定分隔符
    awk -F: '{ print $1 }' /etc/passwd
    awk -F'\t' '{ print $2 }' file.tsv
    awk -F'[,;]' '{ print $1 }' file.txt   # 支持正则作为分隔符

    # 用 FS 变量
    awk 'BEGIN{FS=":"} { print $1 }' /etc/passwd

    # 输出分隔符 OFS
    awk 'BEGIN{FS=":";OFS="-"}{ print $1,$3 }' /etc/passwd
    ```

    **四、BEGIN / END 块**

    ```bash
    awk 'BEGIN{ print "开始" } { print $1 } END{ print "结束" }' file.txt
    ```

    - `BEGIN`：处理输入前执行一次（常用于初始化、打印表头）

    - `END`：处理完所有输入后执行一次（常用于汇总统计）

    ```bash
    # 统计行数
    awk 'END{ print NR }' file.txt

    # 求和
    awk '{ sum += $1 } END{ print sum }' nums.txt

    # 求平均
    awk '{ sum += $1 } END{ print sum/NR }' nums.txt
    ```

    **五、条件与模式**

    ```bash
    # 数值比较
    awk '$3 > 100 { print $1, $3 }' file.txt

    # 字符串匹配
    awk '$1 == "root" { print }' /etc/passwd
    awk '$1 ~ /^ro/ { print }' /etc/passwd      # 正则匹配
    awk '$1 !~ /^ro/ { print }' /etc/passwd     # 不匹配

    # 逻辑运算
    awk '$3 > 50 && $3 < 100 { print }' file.txt
    awk '$1 == "a" || $1 == "b" { print }' file.txt

    # 范围模式
    awk '/START/,/END/ { print }' file.txt      # 打印两个标记之间的行

    # 行号条件
    awk 'NR==1 { print }' file.txt              # 第一行
    awk 'NR>1 { print }' file.txt               # 除第一行外
    ```

    注：

    1. `NR == 1`等号左右可以有空格，也可以没有。

    2. 范围模式，更像是选中多个匹配模式，不像是范围。没看明白这个。

    **六、变量与运算**

    awk 变量无需声明，默认为 0 或空字符串：

    ```bash
    awk '{ count++ } END{ print count }' file.txt
    awk '{ sum += $2 } END{ print sum }' file.txt
    awk '{ max = ($1 > max) ? $1 : max } END{ print max }' nums.txt
    ```

    支持算术 `+ - * / %`、比较、逻辑、三目运算符。

    **七、流程控制**

    ```bash
    # if-else
    awk '{ if ($1 > 60) print "及格"; else print "不及格" }' scores.txt

    # for 循环
    awk '{ for (i=1; i<=NF; i++) print $i }' file.txt

    # while
    awk '{ i=1; while (i<=NF) { print $i; i++ } }' file.txt

    # 数组遍历
    awk '{ count[$1]++ } END{ for (k in count) print k, count[k] }' file.txt

    # break / continue / next / exit
    awk '{ if ($1 == "skip") next; print }' file.txt   # next 跳过本行
    awk 'NR==5 { exit } { print }' file.txt            # exit 提前结束
    ```

    **八、数组**

    awk 的数组是关联数组（哈希表），是统计的利器：

    ```bash
    # 统计每个单词出现次数
    awk '{ for (i=1; i<=NF; i++) count[$i]++ } END{ for (w in count) print w, count[w] }' file.txt

    # 判断键是否存在
    awk '{ if ($1 in seen) print "重复:", $1; seen[$1]=1 }' file.txt

    # 删除数组元素
    awk '{ delete arr[$1] }' file.txt

    # 多维数组（用 SUBSEP 连接）
    awk '{ a[$1,$2]++ } END{ for (k in a) print k, a[k] }' file.txt
    ```

    **九、常用内置函数**

    **字符串函数：**

    | 函数 | 说明 |
    |------|------|
    | `length(s)` | 字符串长度 |
    | `substr(s,m,n)` | 从 m 取 n 个字符 |
    | `index(s,t)` | t 在 s 中的位置 |
    | `split(s,a,fs)` | 按 fs 分割 s 到数组 a |
    | `sub(r,t,s)` | 替换第一个匹配 |
    | `gsub(r,t,s)` | 替换所有匹配 |
    | `match(s,r)` | 返回匹配位置 |
    | `tolower(s)` / `toupper(s)` | 大小写转换 |
    | `sprintf(fmt,...)` | 格式化字符串 |

    ```bash
    awk '{ print length($0) }' file.txt
    awk '{ print substr($1,1,3) }' file.txt
    awk '{ gsub(/foo/,"bar"); print }' file.txt
    awk '{ n=split($0,arr,","); print n, arr[1] }' file.txt
    ```

    **数学函数：**

    `int()`, `sqrt()`, `exp()`, `log()`, `sin()`, `cos()`, `rand()`, `srand()`

    ```bash
    awk '{ print int($1) }' nums.txt
    awk 'BEGIN{ srand(); print rand() }'
    ```

    **格式化输出 printf：**

    ```bash
    awk '{ printf "%-10s %5d\n", $1, $2 }' file.txt
    awk '{ printf "%.2f\n", $1 }' nums.txt
    ```

    格式符：`%s` 字符串、`%d` 整数、`%f` 浮点、`%x` 十六进制、`%c` 字符。

    **十、实战示例**

    ```bash
    # 1. 统计文件行数、字数、字符数
    awk '{ chars+=length($0)+1; words+=NF } END{ print NR, words, chars }' file.txt

    # 2. 打印 /etc/passwd 的用户名和 shell
    awk -F: '{ print $1, $7 }' /etc/passwd

    # 3. 求某列总和与平均
    awk '{ s+=$3 } END{ printf "sum=%d avg=%.2f\n", s, s/NR }' data.txt

    # 4. 按第一列分组求和
    awk '{ sum[$1]+=$2 } END{ for (k in sum) print k, sum[k] }' data.txt

    # 5. 找出重复行
    awk 'seen[$0]++' file.txt

    # 6. 去重（保留首次出现）
    awk '!seen[$0]++' file.txt

    # 7. 打印第 10-20 行
    awk 'NR>=10 && NR<=20' file.txt

    # 8. 交换前两列
    awk '{ t=$1; $1=$2; $2=t; print }' file.txt

    # 9. 统计日志中各 IP 的访问次数并排序
    awk '{ ip[$1]++ } END{ for (i in ip) print ip[i], i }' access.log | sort -rn

    # 10. 处理 CSV 某列求和
    awk -F, 'NR>1 { sum+=$3 } END{ print sum }' data.csv
    ```

    **十一、进阶技巧**

    **多个规则组合：**

    ```bash
    awk 'NR==1 { print "表头:", $0 } $3>100 { print "大值:", $1 }' file.txt
    ```

    **变量传递：**

    ```bash
    awk -v threshold=100 '$3 > threshold { print }' file.txt
    ```

    如果要传多个变量，可以用多个`-v`

    **多文件处理：**

    ```bash
    awk '{ print FILENAME, FNR, $0 }' a.txt b.txt
    ```

    **使用外部脚本文件：**

    ```bash
    # script.awk
    BEGIN { FS=":" }
    $3 > 100 { print $1 }
    END { print "done" }

    awk -f script.awk /etc/passwd
    ```

    **gawk 扩展（GNU awk 特有）：**

    ```bash
    awk 'BEGIN{ PROCINFO["sorted_in"]="@ind_str_asc"; } ...'  # 数组排序遍历
    awk '{ a[NR]=$0 } END{ ... }'                              # 排序文本
    ```

    **十二、awk vs 其他工具**

    | 场景 | 推荐 |
    |------|------|
    | 按列提取/简单过滤 | awk |
    | 复杂正则替换 | sed |
    | 结构化统计/汇总 | awk |
    | JSON 处理 | jq |

    **核心记忆点：**

    1. `pattern { action }` 是基本结构
    2. `$0` 整行，`$1..$NF` 字段，`NR/NF/FS/OFS` 常用变量
    3. `BEGIN/END` 做初始化和汇总
    4. 关联数组是统计核心
    5. 条件、循环、函数齐备，几乎是一门小语言

    掌握以上内容，日常文本处理基本够用。需要某个方向（如日志分析、性能优化）深入可以再展开。

* 一种提取路径`/path/to/target`路径中`target`的方法

    `awk -F'/' '{print $NF}' <<< "/tmp/dir/target"`

* 简述 awk 的用法

	`awk` 是一种强大的文本处理工具，适用于对结构化文本数据（如列式数据）进行提取、转换和统计操作。以下是其核心用法简述：

	1. 基本结构

    	```bash
    	awk '模式 {动作}' 文件名
    	```

    	- **模式**：可选，用于筛选行（如 `/正则/`、`条件表达式`）。
    	- **动作**：对匹配的行执行的操作（如 `print`、计算）。

	2. 常用内置变量

    	- `$0`：整行内容。
    	- `$1, $2...`：第1、2...列字段。
    	- `NF`：当前行的字段数。
    	- `NR`：当前行号。
    	- `FS`：输入字段分隔符（默认为空格/制表符）。
    	- `OFS`：输出字段分隔符（默认为空格）。

	3. 常见用法示例

    	1. 打印指定列

            ```bash
            awk '{print $1, $3}' file.txt      # 打印第1列和第3列
            ```

            注：

            1. 如果文件最后有一行空行，那么空行也会被输出

            2. 逗号不会被输出，只在 $1 和 $3 之间输出空格

    	2. 条件过滤

            ```bash
            awk '$2 > 100 {print $0}' data.txt  # 打印第 2 列大于 100 的行
            awk '/error/ {print NR, $0}' log.txt  # 打印包含 "error" 的行及其行号
            ```

	4. 高级功能

    	- **数组操作**：支持关联数组，用于计数、去重等。

            ```bash
            awk '{count[$1]++} END {for (k in count) print k, count[k]}' log.txt
            ```

    	- **字符串函数**：`length()`、`substr()`、`gsub()` 等。
    	- **自定义变量**：直接在动作中定义变量（如 `awk '{total=$2+$3; print total}'`）。

	5. 组合其他命令

    	```bash
    	ps aux | awk '$3 > 1.0 {print $2, $3}'   # 找出CPU使用率>1%的进程
    	```

	总结

	`awk` 的核心是通过**模式匹配**和**字段处理**高效操作文本，适用于日志分析、数据提取、报表生成等场景。结合正则表达式、变量和逻辑控制，可以解决复杂的文本处理需求。

* 'awk '$2 > 100 {print $0}' data.txt'
    如果文本中第二行有非数字的，awk会如何处理？

	当`awk '$2 > 100 {print $0}' data.txt`遇到第二列包含非数字内容时，**awk会将非数字字符串当作 0 来处理**。

	* 具体行为示例

        假设`data.txt`内容为：

        ```
        abc 150
        def twohundred
        ghi 50
        jkl 200
        mno "123"
        ```

        **执行结果：**
        ```
        abc 150
        jkl 200
        ```

	* 处理逻辑

        1. **`def twohundred`**：`$2 = "twohundred"` → 转换为数字 `0` → `0 > 100` 为假 → 不打印
        2. **`ghi 50`**：`$2 = "50"` → 转换为数字 `50` → `50 > 100` 为假 → 不打印  
        3. **`mno "123"`**：`$2 = "\"123\""` → 转换为数字 `0`（因为有引号）→ `0 > 100` 为假 → 不打印

    * 验证测试

        ```bash
        # 测试awk对非数字的转换
        echo "abc twohundred" | awk '{print $2, ($2+0)}'
        # 输出：twohundred 0

        echo "abc 123abc" | awk '{print $2, ($2+0)}'  
        # 输出：123abc 123  (部分转换)
        ```

	* 解决方案

        如果需要更严格的数值检查，可以：

        1. 明确检查是否为数字

            ```bash
            awk '$2+0 == $2 && $2 > 100 {print $0}' data.txt
            ```

        2. 使用正则表达式验证

            ```bash
            awk '$2 ~ /^[0-9]+$/ && $2 > 100 {print $0}' data.txt
            ```

        3. 处理非数字时给出警告

            ```bash
            awk '{
                if ($2+0 != $2) 
                    print "警告: 第" NR "行第2列不是纯数字: " $2 > "/dev/stderr"
                else if ($2 > 100) 
                    print $0
            }' data.txt
            ```

	* 总结

        - **非数字字符串在数值比较时会被当作0**
        - **混合字符串**（如"123abc"）会**部分转换**（提取开头的数字部分）
        - 在需要精确处理的场景中，建议**先验证字段是否为纯数字**

* awk 命令基本结构：
    
    `awk '模式 {动作}' 文件名`

    * 模式：可选，用于筛选行（如 `/正则/`、`条件表达式`）。

    * 动作：对匹配的行执行的操作（如 `print`、计算）。

* 常用内置变量:

    * `$0`：整行内容。

    * `$1, $2...`：第1、2...列字段。

    * `NF`：当前行的字段数。

    * `NR`：当前行号。

    * `FS`：输入字段分隔符（默认为空格/制表符）。

    * `OFS`：输出字段分隔符（默认为空格）。

## topics

### 常见用法

* 打印指定列

    `msg.txt`:

    ```
    hello world nihao zaijian
    haha hehe haihai huaihuai
    1 2 3 4
    ```

    ```bash
    awk '{print $1, $3}' msg.txt      # 打印第1列和第3列
    ```

    output:

    ```
    hello nihao
    haha haihai
    1 3
    ```

* 条件过滤

    `data.txt`:

    ```
    1 2 3
    4 5 6
    7 8 9
    10 11hehe 12
    ```

    ```bash
    awk '$2 >= 5 {print $0}' data.txt # 打印第 2 列大于等于 5 的行
    ```

    output:

    ```
    4 5 6
    7 8 9
    ```

    如果在比较时，发现有非数字项，那么会被当作`0`处理。所以`11hehe`没有被输出。数据中的小数也可以被正确处理。

    如果需要做“等于”比较，那么可以使用两个等号`==`。

    ```bash
    awk '/error/ {print NR, $0}' log.txt # 打印包含"error"的行及其行号
    ```

* 设置分隔符

    ```bash
    awk -F',' '{print $2}' file.csv    # 输入分隔符为逗号
    awk -F: '{print $1, $3}' /etc/passwd # 以冒号分隔，打印用户名和UID
    ```

    注：

    1. `-F,`也是可以的，逗号不需要加引号

* 数值统计

    ```bash
    awk '{sum += $1} END {print sum}' data.txt  # 对第1列求和
    awk '{if ($1 > max) max=$1} END {print max}' data.txt  # 求最大值
    ```

* 使用 BEGIN/END

    ```bash
    awk 'BEGIN {FS=":"; OFS="|"} {print $1, $3} END {print "处理完成"}' file.txt
    ```

    - `BEGIN`：在处理前执行（如初始化变量）。
    - `END`：在处理后执行（如输出结果）。

    注：

    1. 必须是大写的 END。awk 对大小写敏感
