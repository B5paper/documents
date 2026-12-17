# screen note

## cache

* **日志记录**：使用 `screen -L` 启动会话，可以将所有输出自动保存到日志文件中。

* 详细讲讲 screen 中 -X 的用法

    在 GNU Screen 中，`-X` 参数的核心作用是：**向一个正在运行的 screen 会话发送内部命令**。它让你可以在不进入该会话、也不手动按 `Ctrl+A` 快捷键的情况下，从外部脚本或另一个终端里控制它。

    ### 基本语法与定位

    它的标准格式是：
    ```bash
    screen -X [选项] <screen内部命令> [参数]
    ```

    要准确找到目标会话，通常需要配合 `-S`（指定会话名）或 `-p`（指定窗口号）等选项。例如，向名为 `work` 的会话发送一个 `detach`（分离）命令：
    ```bash
    screen -S work -X detach
    ```
    执行后，`work` 会话就会在后台分离，就像你在里面按了 `Ctrl+A d` 一样。

    ### 常见用法示例

    `-X` 后面可以跟绝大多数 Screen 的内部命令。由于你之前关心过环境变量和 Byobu，这里结合场景说明：

    **1. 窗口管理**
    假设你在一个名为 `dev` 的会话里，想从外部新建一个窗口并直接运行命令：
    ```bash
    screen -S dev -X screen -t logs tail -f /var/log/syslog
    ```
    这里 `-X` 之后的 `screen` 是 Screen 的内部命令，用于创建新窗口；`-t` 用来给窗口命名。这让你无需 attach 进去就能在后台启动任务。

    **2. 结合环境变量问题**
    这正是你之前用 `screen-sendenv` 解决的场景。`screen-sendenv` 脚本内部，本质上就是在调用 `screen -X setenv <变量名> <值>` 来更新 Screen 服务器自身维护的环境变量表。你当然也可以手动执行：
    ```bash
    screen -S work -X setenv DISPLAY :2
    ```
    这会把 `work` 会话的环境变量 `DISPLAY` 设为 `:2`，之后在该会话里新开的窗口就会继承这个新值。

    **3. 向会话内输入内容**
    如果想把一段文本发送到指定窗口（比如在窗口 1 里运行的 `vim` 或 `irssi` 中输入文字），可以组合 `-p` 和 `stuff` 命令：
    ```bash
    screen -S work -p 1 -X stuff "ls -l\n"
    ```
    注意末尾的 `\n` 代表回车键，是命令执行所必需的。

    ### 关键提醒

    `-X` 命令是“异步”的，它成功发出后就会立刻返回，不会等待目标窗口里的程序处理完。同时，由于它绕过了终端界面直接操作会话内部，**务必确保命令和参数准确**，否则可能产生意料之外的效果（比如向错误的窗口发送了不该发送的按键）。

    如果你需要了解某个特定 Screen 内部命令（如 `at`、`register`、`paste`）配合 `-X` 的详细用法，可以告诉我。

* 详细讲讲 screen 中 Byobu 的用法

    你之前了解的 `screen-sendenv` 是直接操作底层 `screen` 的辅助脚本。而 **Byobu** 是一个更上层的封装，它为 `screen`（或更现代的 `tmux`）提供了更友好的界面、更直观的快捷键和系统状态栏，可以理解为 `screen` 的“增强配置套装”。

    ### 📦 安装与启动

    在主流 Linux 发行版（如 Ubuntu/Debian）上，安装非常简单：
    ```bash
    sudo apt install byobu
    ```
    安装后，直接在终端输入 `byobu` 即可启动。

    ### ⚙️ 核心概念与配置

    Byobu 默认可能使用 `tmux` 作为后端，但你完全可以切换回你熟悉的 `screen`。

    **切换后端**：运行 `byobu-select-backend`，在交互界面中选择 `screen` 即可。之后每次启动 `byobu` 都会默认使用 `screen` 内核。你也可以随时用 `byobu-screen` 命令强制以 `screen` 模式启动一个会话。

    **解决 Ctrl+A 冲突**：在原生 `screen` 中，`Ctrl+A` 是命令前缀，但在 Shell 里它是“跳到行首”的常用键。Byobu 提供了 `byobu-ctrl-a` 命令让你选择：是保持 `Ctrl+A` 作为 Byobu 前缀（Screen 模式），还是将其归还给 Shell，改用 `F12` 作为 Byobu 的前缀（Emacs 模式）。

    ### ⌨️ 核心快捷键（F 键系列）

    Byobu 最大的便利在于将常用操作映射到了 F 键上，无需记忆复杂的组合键。

    **窗口与面板操作**
    *   **新建窗口**：`F2`
    *   **切换窗口**：`F3` (上一个) / `F4` (下一个)
    *   **垂直分屏**：`Ctrl+F2`
    *   **水平分屏**：`Shift+F2`
    *   **在分屏间切换**：`Shift+F3` / `Shift+F4` (部分终端下可能是 `Shift+方向键`)
    *   **关闭当前分屏**：`Ctrl+F6`

    **会话与系统操作**
    *   **暂时离开 (Detach)**：`F6`。这是关键操作，它会让你退出 Byobu 界面但让里面的任务继续在后台跑，之后可以用 `byobu` 命令重新连回来。
    *   **配置菜单**：`F9`。打开一个文本图形界面，可以开关状态栏插件、修改快捷键等。
    *   **重命名窗口**：`F8`。
    *   **锁屏**：`F12`。

    ### 📜 滚动与复制模式

    当你想翻看之前的输出时：
    1.  按 `Alt+PageUp` 或 `Alt+PageDown` 进入滚动/复制模式。
    2.  用方向键或翻页键移动，按 **空格** 开始选择文本。
    3.  选好后按 **回车** 复制。
    4.  按 `Alt+Insert`（或在 Tmux 模式下）粘贴。注意，这个复制是到 Byobu 自己的缓冲区，不一定能直接粘贴到系统剪贴板。

    ### 💡 与之前问题的关联

    你之前关心的 `screen-sendenv` 是为了解决环境变量更新问题。在 Byobu 环境下，你依然可以沿用之前的思路：在**外部的新终端**里，使用 `screen-sendenv.py -t screen <变量名>` 将新变量推送到 Byobu 底层的 screen 服务器；或者在 Byobu 内新开一个窗口（`F2`），新窗口会自动继承更新后的环境。

    ### ⚠️ 注意事项

    *   **Fn 键**：在一些笔记本或紧凑键盘上，F1-F12 可能被媒体功能占用，需要配合 `Fn` 键（如 `Fn+F2`）才能触发 Byobu 的功能。
    *   **PuTTY 用户**：如果你通过 PuTTY 连接，F2-F4 可能会失效。需要在 PuTTY 设置中，将 `Terminal -> Keyboard -> Function keys` 改为 `Xterm R6`。

* screen 打开新窗口时，如何自动 cd 到和当前窗口一样的目录下？

    在 GNU Screen 中，默认情况下新窗口会继承 `screen` 启动时的目录，而不是你当前窗口的实时目录。要让新窗口自动 `cd` 到当前目录，主要有两种思路：**修改 `.screenrc` 绑定键**或**在 Shell 层面同步目录**。

    ### 方案一：修改 .screenrc 绑定键（最简单）

    如果你通常是在 Shell 提示符下按 `Ctrl-a c` 新建窗口，可以修改 `~/.screenrc`，让 Screen 模拟输入 `screen` 命令来创建新窗口。因为你在当前 Shell 里输入 `screen` 时，新窗口会继承当前的 PWD。

    在 `~/.screenrc` 中加入：

    ```screenrc
    bind c stuff "screen^M"
    ```
    这样按 `Ctrl-a c` 就会在当前目录打开新窗口 。

    **关键注意点**：

    - **不要在 `.screenrc` 里设置登录 Shell**。如果你的配置里有 `shell -$SHELL`，请改为 `shell $SHELL`。登录 Shell 会重置目录，导致上述方法失效 。
    - **局限性**：这种方法本质是向当前窗口“发送”命令。如果你当前正在运行 `vim`、`top` 等全屏程序或耗时很长的编译任务，Shell 无法接收命令，该快捷键就会失效 。

    ### 方案二：Shell 函数同步（适用于全屏程序运行时）

    如果你需要在运行 `vim` 或 `top` 时也能保持目录同步，需要让 Screen 跟踪你的目录变化。可以在 `~/.bashrc` 中定义一个函数，覆盖 `cd` 命令，让每次切换目录时顺便通知 Screen 更新它的“默认目录”。

    在 `~/.bashrc` 中添加：

    ```bash
    scr_cd()
    {
        cd "$1"
        screen -X chdir "$PWD"
    }
    if [ "$TERM" == "screen" ]; then
        alias cd=scr_cd
    fi
    ```

    这样，你每次 `cd` 后，Screen 内部的 `chdir` 设置都会更新。此后无论你当前在运行什么程序，通过 Screen 创建的新窗口都会以该目录为起点 。

    ### 补充：为什么不直接用 `screen -X chdir $PWD`？

    你可能会搜到直接在命令行运行 `screen -X eval "chdir $PWD"` 的方案 。这确实能即时生效，但它**只对这一次操作有效**，且需要你手动在 Shell 里执行。如果你希望把“新建窗口 + 自动切目录”合并成一个快捷键，上述两种方案更合适。

* screen -dmS my_session ./main
    讲讲这行命令的作用

    # `screen -dmS my_session ./main` 命令详解

    这行命令的作用是:**在后台创建一个名为 `my_session` 的 screen 会话,并在其中运行 `./main` 程序**,而不会占用当前终端。

    ## 参数逐个拆解

    | 参数 | 含义 |
    |------|------|
    | `screen` | GNU Screen 终端复用器,允许在一个终端里管理多个会话 |
    | `-d` | **detach**(分离):如果已有同名会话,先将其分离;配合 `-m` 使用时表示"以分离模式启动" |
    | `-m` | **强制创建新会话**,即使当前已在 screen 会话中也新建一个独立的会话 |
    | `-S my_session` | **给会话命名**,名字叫 `my_session`,方便后续用名字找到它 |
    | `./main` | 在会话里要执行的命令(这里是当前目录下的 `main` 可执行文件) |

    > 注意:`-dmS` 是 `-d -m -S` 的组合写法,`-d -m` 一起用的效果就是**创建会话后立即 detach(分离),让它在后台运行**。

    ## 执行后会发生什么

    1. 系统创建一个名为 `my_session` 的 screen 会话
    2. 该会话立刻与当前终端**分离(detach)**,当前终端马上回到 shell 提示符
    3. 在后台会话内部,`./main` 开始运行,不依赖当前终端窗口
    4. 即使你关闭 SSH 连接或终端,`./main` 也会继续运行(除非程序本身因 SIGHUP 等原因退出)

    ## 典型使用场景

    - **远程跑长时间任务**:通过 SSH 登录服务器后启动 `./main`,断开 SSH 后程序继续运行
    - **后台服务/脚本**:让程序脱离终端独立跑,避免关终端就被杀掉
    - 对比 `nohup ./main &`,`screen` 的好处是**可以随时重新连接回去查看输出和交互**

    ## 小提示

    - 若 `./main` 需要从标准输入读取数据或依赖 TTY,在 detach 状态下可能行为异常,需注意

    - 现代替代方案:`tmux new -d -s my_session './main'`,功能类似且更活跃维护

* screen 或 bash 如何查看其他 session 的  history ?

    `screen` 本身不保存你输入的命令历史，它依赖 shell（如 Bash）来管理。因此，没有能直接“查看其他 session 的 history”的内置命令。不过，可以通过一些 shell 配置和使用技巧来访问或共享不同 session 的历史记录。

    这里有两种主要的思路，你可以根据需求选择。

    ### 思路一：主动让当前会话的历史“被看见”

    默认情况下，Bash 的历史记录 (`history`) 是保存在内存中的，只有在退出 shell 时才会写入 `~/.bash_history` 文件。要让其他终端或 screen 窗口能立刻看到当前会话的命令，你需要主动将历史写入文件。

    #### 方法1：手动同步（简单直接）
    在你想“分享”历史的那个 session 里，执行以下命令：
    *   `history -a`: 将当前会话的历史**追加**到历史文件中。
    *   `history -r`: 在另一个 session 中执行，从历史文件中**读取**最新的记录。

    这样，另一个 session 就可以通过按上方向键或 `history` 命令看到新同步的命令了。

    #### 方法2：配置自动同步（实时共享）
    如果希望所有打开的 shell 都能共享一份实时的历史，可以在 `~/.bashrc` 中添加如下配置。这会让你在任何窗口中执行的命令都立即对其他人可见。

    ```bash
    # 让历史文件追加而非覆盖
    shopt -s histappend
    # 在每次执行命令后，立即追加并重新加载历史
    export PROMPT_COMMAND="history -a; history -c; history -r; $PROMPT_COMMAND"
    ```

    **需要注意**：这种方式虽然方便，但在多个窗口频繁操作时，按上方向键调出的历史可能会显得比较“混乱”，因为所有窗口的命令都混在一起了。

    ### 思路二：让每个会话拥有独立的历史文件

    如果你不想共享，而是想查看每个会话自己的历史记录，可以采用为每个 session 或窗口设置独立历史文件的方法。

    #### 方法1：为不同 screen 窗口分配独立的历史文件
    你可以在 `~/.screenrc` 文件中进行配置，让每个 screen 窗口（Window）使用属于自己的历史文件。`${WINDOW}` 是 screen 的内置变量，代表当前窗口号。

    ```bash
    # ~/.screenrc
    screen -t "window 0" 0 bash -ic 'HISTFILE=~/.bash_history.${WINDOW} bash'
    screen -t "window 1" 1 bash -ic 'HISTFILE=~/.bash_history.${WINDOW} bash'

    # 让新窗口（Ctrl+a c）也遵循此规则
    bind c screen bash -ic 'HISTFILE=~/.bash_history.${WINDOW} bash'
    ```
    配置后，不同 screen 窗口的历史将分别保存在 `~/.bash_history.0`, `~/.bash_history.1` 等文件中。你可以直接使用 `cat` 或 `less` 查看这些文件的内容。

    #### 方法2：为特定 screen 会话设置独立历史
    当你启动一个 screen 会话时，可以这样指定一个不同的历史文件：
    ```bash
    screen -S my_session bash -c 'HISTFILE=~/my_session_history bash'
    ```
    这样，这个会话中的所有命令都会记录到 `~/my_session_history` 这个独立文件中。

    ### 💡 额外提示：screen 的滚动回滚

    注意不要和 `screen` 本身的滚动回滚功能混淆。`screen` 可以记住当前窗口显示过的内容（通过 `Ctrl+a [` 进入复制模式查看），但这与命令历史（`history`）是两个完全不同的概念。`screen` 的回滚在会话结束后通常不会保留。

    ### 总结

    | 目标 | 推荐做法 | 关键词 |
    | :--- | :--- | :--- |
    | 立即查看**其他会话**刚执行的命令 | 执行 `history -a`，然后在当前会话执行 `history -r` | 手动同步 |
    | 所有会话**实时共享**命令历史 | 在 `~/.bashrc` 中配置 `PROMPT_COMMAND` | 自动实时共享 |
    | 为不同窗口**保存独立**的历史文件 | 修改 `~/.screenrc`，设定不同的 `HISTFILE` 文件 | 独立历史文件 |

    如果想更深入地管理历史，还可以考虑使用专门的命令行历史工具，如 `Atuin` 或 `Bashhub`，它们能提供更强大的搜索和云同步功能。

* screen 中，vim 无法正常自动 reload 文件

    **问题根源**

    在 **screen** 或 **tmux** 这样的终端复用器中，Vim 无法正确接收到“焦点事件”（Focus Events）。具体来说：

    - 当你在 screen 会话中切换窗口时，screen 会拦截这些终端事件

    - Vim 的 `autoread` 依赖焦点事件来触发文件检查

    - 导致 Vim 无法自动检测文件变更，也就不会弹出 "Load file" 的提示

    **解决方案**

    **方案一：手动触发检查（最简单）**

    在 Vim 中执行：

    ```vim
    :checktime
    ```

    或简写：

    ```vim
    :che
    ```

    这会强制 Vim 检查所有缓冲区是否被外部修改，如果文件有变化，就会弹出提示让你按 `l` 重新加载。

    **方案二：设置自动检查（推荐）**

    在 `~/.vimrc` 中添加：

    ```vim
    " 定时检查文件是否被外部修改
    set autoread
    au CursorHold,CursorHoldI * checktime
    ```

    `CursorHold` 会在你停止操作几秒后触发，这样即使在 screen 中没有焦点事件，Vim 也会定期检查文件变化。

    **方案三：映射快捷键手动检查**

    ```vim
    " 映射 F5 为检查所有文件
    nnoremap <F5> :checktime<CR>
    ```

    然后每次从 VSCode 切回来后，按 `F5` 就能触发检查。

    **方案四：退出 screen 时的处理**

    如果经常需要切换，可以考虑在执行外部操作前先保存：

    ```vim
    :wa  " 保存所有文件
    ```

    ### screen 特定配置

    如果想彻底解决，可以在 `~/.screenrc` 中添加：

    ```screen
    altscreen on
    termcapinfo xterm* ti@:te@
    ```

    这有助于改善 screen 对终端转义序列的处理，但可能对焦点事件的改善有限，主要还是依赖上述 Vim 层面的解决方案。

    ---

    所以，你现在可以用 `:checktime` 手动触发检查，或者配置 `CursorHold` 让它自动检测。screen 确实是这类问题的常见“元凶”！

* screen 重绘窗口：ctrl + A, ctrl + L

* 我如何判断一个 terminal 窗口是否开了 screen ?

    有几种方法可以判断当前终端是否运行在 `screen` 会话中：

    1. 检查环境变量（最常用）

        ```bash
        echo $STY
        ```

        - **有输出**（如 `1234.tty1`）：在 screen 中
        - **空输出**：不在 screen 中

        `STY` 是 screen 会话特有的环境变量，记录当前会话名称。

        ```bash
        # 一行判断并输出结果
        [ -n "$STY" ] && echo "在 screen 中" || echo "不在 screen 中"
        ```

    2. 检查 TERM 变量

        ```bash
        echo $TERM
        ```

        - **screen 中**：通常显示 `screen` 或 `screen-256color`
        - **普通终端**：显示 `xterm`、`xterm-256color`、`linux` 等

        但这个方法**不够准确**，因为可以手动修改 TERM 变量。

    3. 查看父进程

        ```bash
        ps -p $PPID -o comm=
        ```

        - 输出 `screen`：在 screen 中

        - 输出其他（如 `bash`、`zsh`、`sshd`）：不在 screen 中

        更详细的父进程信息：

        ```bash
        ps -f -p $PPID
        ```

    4. 检查进程树

        ```bash
        pstree -p $$ | grep screen
        ```

        或

        ```bash
        ps -ef | grep -v grep | grep "screen"
        ```

    5. 检查终端内的按键行为

        在 screen 中，默认的转义键是 `Ctrl+A`：

        - 按 `Ctrl+A` 后按 `?`：会显示 screen 帮助（如果在 screen 中）
        - 按 `Ctrl+A` 后按 `d`：会脱离（detach）screen 会话

        **注意**：这个方法最直观，但会触发 screen 命令，可能产生副作用。

    **推荐判断方法**

    **最可靠**的方法是结合环境变量和父进程：

    ```bash
    if [ -n "$STY" ]; then
        echo "在 screen 会话中: $STY"
    elif ps -p $PPID -o comm= | grep -q screen; then
        echo "父进程是 screen"
    else
        echo "不在 screen 中"
    fi
    ```

    或者创建一个别名方便使用：

    ```bash
    alias isscreen='[ -n "$STY" ] && echo "In screen: $STY" || echo "Not in screen"'
    ```

    **类似工具的环境变量**

    其他终端复用工具也有类似的环境变量：

    - **tmux**：`echo $TMUX`（有值表示在 tmux 中）
    - **screen**：`echo $STY`（有值表示在 screen 中）

## topics

### screen 介绍与 tmux 对比

* screen 简介

    `screen` 是一个 **终端复用器**。它最核心的价值在于：即使你断开了 SSH 连接，原本在服务器上运行的任务也不会中断，你可以随时“重连”回去查看进度。

    安装：`sudo apt install screen`

    常见场景示例

    如果你要运行一个耗时 10 小时的脚本：

    1. 输入 `screen -S train_model`。

    2. 在新窗口里执行 `./script.sh`。

    3. 按 `Ctrl + a`, `d` 潇洒下班，关掉笔记本。

    4. 第二天回公司，输入 `screen -r train_model` 查看结果。

* tmux 相比 screen，优势在哪里

    `tmux` 和 `screen` 都是终端复用器（terminal multiplexer），都能实现会话保持、窗口管理、断线重连等功能。

    不过，现在绝大多数 Linux 用户都会推荐 **tmux**，因为它在架构、功能和可扩展性方面都比 `screen` 更现代。

    下面从几个方面比较。

    | 功能       | tmux       | screen  |
    | -------- | ---------- | ------- |
    | 开发活跃度    | ⭐⭐⭐⭐⭐ 持续维护 | ⭐⭐ 更新较少 |
    | 配置能力     | 很强（类似 vim） | 一般      |
    | 窗口布局     | 非常灵活       | 比较有限    |
    | Pane（分屏） | 原生支持       | 支持较弱    |
    | 脚本控制     | 很强         | 一般      |
    | 鼠标支持     | 完整         | 较弱      |
    | 状态栏      | 可高度自定义     | 简单      |
    | 插件生态     | 丰富         | 基本没有    |

    1. Pane（分屏）能力更强

        这是 tmux 最大的优势之一。

        例如：

        ```
        +-----------------------+
        |           |           |
        |  vim      |  htop     |
        |           |           |
        +-----------+-----------+
        |      shell            |
        +-----------------------+
        ```

        tmux 可以方便地：

        ```
        Ctrl+b %
        ```

        左右分屏

        ```
        Ctrl+b "
        ```

        上下分屏

        而 screen 虽然也支持 split，但：

        * 操作复杂
        * 切换不方便
        * 功能没有 tmux 丰富

    2. Layout 自动调整

        tmux 可以自动重新排列 Pane。

        例如：

        ```
        Ctrl+b Space
        ```

        循环不同布局：

        ```
        even-horizontal

        even-vertical

        main-horizontal

        main-vertical

        tiled
        ```

        screen 基本没有这些能力。

    3. 配置更现代

        tmux：

        ```
        ~/.tmux.conf
        ```

        例如：

        ```bash
        set -g mouse on

        setw -g mode-keys vi

        bind r source-file ~/.tmux.conf
        ```

        修改后：

        ```
        Ctrl+b r
        ```

        立即重新加载。

        screen：

        ```
        ~/.screenrc
        ```

        功能相对少很多。

    4. 鼠标支持

        tmux：

        ```
        set -g mouse on
        ```

        以后可以：

        * 点击 Pane
        * 拖动滚动
        * Resize Pane
        * 复制

        screen 对鼠标支持一直不好。

    5. Copy Mode 更舒服

        tmux 可以使用 vi 风格：

        ```bash
        setw -g mode-keys vi
        ```

        之后：

        ```
        Ctrl+b [

        ```

        进入复制模式。

        操作和 vim 一样：

        ```
        hjkl
        w
        b
        gg
        G
        /
        ?
        ```

        复制：

        ```
        Space
        Enter
        ```

        screen 默认按 Emacs 风格，更不符合很多开发者习惯。

    6. Session 管理更方便

        例如：

        ```
        tmux ls
        ```

        ```
        work
        test
        gpu
        debug
        ```

        进入：

        ```
        tmux attach -t gpu
        ```

        新建：

        ```
        tmux new -s gpu
        ```

        重命名：

        ```
        Ctrl+b $
        ```

        删除：

        ```
        tmux kill-session -t gpu
        ```

        整体体验比 screen 更自然。

    7. 命令接口更强

        tmux 几乎所有操作都有命令。

        例如：

        创建窗口：

        ```bash
        tmux new-window
        ```

        发送命令：

        ```bash
        tmux send-keys \
            -t work:0 \
            "python train.py" C-m
        ```

        切 Pane：

        ```bash
        tmux select-pane -L
        ```

        Resize：

        ```bash
        tmux resize-pane -L 10
        ```

        所以很多自动化工具都会控制 tmux。

        screen 虽然也支持 `screen -X`，但命令远没有 tmux 丰富。

    8. 更好的脚本能力

        例如：

        ```bash
        tmux new-session -d -s train

        tmux split-window -h

        tmux send-keys "python train.py" C-m

        tmux send-keys -t 1 "watch nvidia-smi" C-m
        ```

        一条脚本直接生成：

        ```
        +--------------------+
        | python train.py    |
        |                    |
        +---------+----------+
        |watch    | shell    |
        +----------+---------+
        ```

        很多 CI、远程开发、机器学习训练都会这么做。

    9. 插件生态

        tmux 有成熟的插件管理器：

        **Tmux Plugin Manager（TPM）**

        常见插件：

        * tmux-resurrect（保存/恢复 Session）
        * tmux-continuum（自动恢复）
        * tmux-yank（复制到系统剪贴板）
        * tmux-prefix-highlight
        * catppuccin 主题

        screen 几乎没有成熟插件生态。

    10. 状态栏高度可定制

        tmux 可以显示：

        ```
        CPU
        MEM
        GPU
        Git Branch
        Battery
        Network
        Load
        Time
        Hostname
        ```

        例如：

        ```
        [GPU 73%][RAM 12G][CPU 35%][12:35]
        ```

        screen 的状态栏功能比较基础。

    11. 性能

        两者都很轻量。

        一般来说：

        * 内存占用都只有几 MB。
        * CPU 占用都很低。

        对于 SSH、日志查看、开发、训练等场景，性能差异通常可以忽略。

    **什么时候还会用 screen？**

    虽然 `screen` 已经不是多数人的首选，但仍有一些场景适合：

    * 老旧 Linux 系统： 很多企业发行版默认安装 `screen`，而没有 `tmux`。

    * 极简需求： 如果只需要启动一个长期运行的程序、断线后重新连接，`screen` 已经足够。

    * 兼容历史脚本： 一些老环境和运维脚本仍然依赖 `screen`。

    **总结**

    如果今天开始学习终端复用器，我建议直接学习 **tmux**。它相较于 `screen` 的主要优势是：

    * 更强大的分屏（Pane）和布局管理。
    * 更现代、可读性更好的配置文件。
    * 更完善的鼠标支持和 `vi` 风格复制模式。
    * 丰富的命令接口，便于自动化脚本控制。
    * 活跃的插件生态和高度可定制的状态栏。
    * 社区活跃，文档和教程更加丰富。

    对于软件开发、远程服务器管理、机器学习训练、多任务调试等日常工作，`tmux` 通常是更高效、更值得投入学习成本的选择。
    
### 一些技巧（组合操作）

* 手动交换两个窗口的编号

    如果 screen 版本不支持自动互换，可以手动用一个“临时编号”中转：

    * 将窗口 A 改为 99 号：`:number 99`
    * 将窗口 B 改为 窗口 A 的原编号：`:number <A的原编号>`
    * 将窗口 A 改为 窗口 B 的原编号：`:number <B的原编号>`

* 终止所有后台 session

    ```bash
    screen -ls | grep Detached | cut -d. -f1 | awk '{print $1}' | xargs kill
    ```

    这条命令的作用是：**批量杀掉所有处于 Detached（分离）状态的 screen 会话**。

    1. `screen -ls`

        列出当前用户所有的 screen 会话，输出大概长这样：

        ```
        There are screens on:
            12345.pts-0.hostname    (Detached)
            67890.session1          (Attached)
            24680.work              (Detached)
        3 Sockets in /run/screen/S-user.
        ```

        每行格式为 `PID.会话名    (状态)`。

    2. `| grep Detached`

        过滤出包含 `Detached` 字样的行，只保留**分离状态**的会话：

        ```
            12345.pts-0.hostname    (Detached)
            24680.work              (Detached)
        ```

        > 注意：`Attached`（已连接）和 `Dead`（已死）状态的会话会被排除。

    3. `| cut -d. -f1`

        `cut` 按分隔符切分字段：

        - `-d.`：以**点号 `.`** 作为分隔符
        - `-f1`：取**第 1 个字段**

        由于每行形如 `    12345.pts-0.hostname    (Detached)`，以 `.` 切开后：

        | 字段 | 内容 |
        |------|------|
        | f1 | `    12345` |
        | f2 | `pts-0` |
        | f3 | `hostname    (Detached)` |

        所以 `-f1` 取到的是**会话的 PID**（前面带空格）：

        ```
            12345
            24680
        ```

        > ⚠️ 这里有个潜在问题：如果屏幕名（`-S` 指定的名字）里本身含点号，切分结果仍然取第一个字段，即 PID，问题不大；但如果行首缩进不同也不影响，因为取的是 PID 部分。

    4. `| awk '{print $1}'`

        `awk` 默认以**空白字符**（空格、Tab）为分隔符，`$1` 表示第一个字段。这一步把上一步残留的**前导空格去掉**，得到纯净的 PID：

        ```
        12345
        24680
        ```

    5. `| xargs kill`

        `xargs` 把标准输入中的每一行作为参数拼接，最终执行：

        ```bash
        kill 12345 24680
        ```

        向这些 PID 发送 `SIGTERM`（默认信号 15），**终止这些 screen 会话**。

    **注意事项 / 潜在坑**

    1. **只杀 Detached，不杀 Attached**：正在前台使用的会话不会受影响。如果要全部杀掉，把 `grep Detached` 去掉即可（但 `screen -ls` 的头部/尾部提示行也要处理掉，否则会传给 kill 报错）。

    2. **`kill` 是发送 SIGTERM**：screen 主进程收到后一般会正常退出，但**会话里运行的程序可能被一起终止**。如果想更优雅地关闭 screen 会话，可以用 `screen -S <会话名> -X quit`，或先 `screen -r` 进去正常退出程序。

    3. **`screen -ls` 的提示行**：例如 `There are screens on:` 和 `3 Sockets in ...` 不含 `Detached`，已被 `grep` 过滤掉，所以安全。但如果某个会话名本身含 "Detached" 字样，会被误杀，属于边界情况。

    4. **PID 复用风险**：在极端情况下（命令执行瞬间会话刚好退出、PID 被系统复用给别的进程），理论上存在误杀其他进程的可能。生产中更稳妥的做法是用 `screen -S <name> -X quit` 按名字关闭。

    5. **建议加 `-r` 或先确认**：执行前可以先跑一遍 `screen -ls | grep Detached` 看看会杀哪些会话，确认无误后再接后面的管道。

    ---

    **更安全的等价写法**

    ```bash
    # 按名字逐个优雅关闭（推荐）
    screen -ls | grep Detached | awk '{print $1}' | while read sid; do
        screen -S "$sid" -X quit
    done
    ```

    或者先预览：

    ```bash
    screen -ls | grep Detached | awk '{print $1}'
    ```

### 配置与环境变量

* screen 如何将默认 shell 设置成 bash?

    在 `screen` 中，它默认通常会调用你的系统默认 Shell（可以通过 `echo $SHELL` 查看）。如果你想强制让 `screen` 启动时使用 **bash**，可以通过以下两种方式实现：

    **方法一：修改配置文件（永久生效，推荐）**

    这是最标准的方法。通过修改当前用户的 `~/.screenrc` 文件，指定 `shell` 参数。

    1.  打开（或创建）配置文件：

        ```bash
        vim ~/.screenrc
        ```

    2.  在文件中添加以下一行：

        ```text
        shell /bin/bash
        ```

        如果你希望启动的是 **Login Shell**（这样会加载 `~/.bash_profile` 等配置），可以写成：

        ```text
        shell -/bin/bash
        ```

        注意前面的横杠 `-`

    **方法二：启动时临时指定**

    如果你不想修改配置文件，只是偶尔想在 `screen` 里用 bash，可以在启动命令后直接加参数：

    ```bash
    screen /bin/bash
    ```

    **方法三：修改系统的默认 Shell（全局影响）**

    如果你希望无论是在 SSH 登录还是在 `screen` 里都默认使用 bash，可以直接修改账户的默认设置：

    ```bash
    chsh -s /bin/bash
    ```
    > **注意**：执行此命令后通常需要重新登录终端才能生效。

    **验证是否生效**

    进入 `screen` 后，你可以运行以下命令来确认当前的 Shell：

    ```bash
    echo $0
    ```
    如果输出是 `-bash` 或 `/bin/bash`，说明设置成功了。

    **小贴士：**

    如果你发现进入 `screen` 后 bash 的**颜色消失了**或者 **alias 失效了**，通常是因为 `screen` 默认启动的是非登录 Shell（Non-login shell）。此时建议使用方法一中的 `shell -/bin/bash`（带横杠的形式），这样它就会像你刚登录系统时一样，完整加载所有的环境变量。

    你是遇到了进入 `screen` 后环境变量没加载的问题，还是单纯想把默认的 `sh` 或 `zsh` 换掉？

* 讲讲 screen 中 defflow off 的作用

	`defflow off` 命令用于**关闭 GNU Screen 对`XON`/`XOFF`（即 `Ctrl-S` 和 `Ctrl-Q`）流量控制信号的拦截和处理**。简而言之，它告诉 Screen 不要"吃掉"这两个按键，而是将它们直接传递给在窗口中运行的程序。

	这个设置主要带来两方面的影响：

	**核心作用：解决 `Ctrl-S` 的"假死"问题**

	默认情况下，Screen 的流量控制是开启的（`defflow on` 或 `auto`）。当你在终端里按下 `Ctrl-S` 时，Screen 会拦截它，并立刻暂停（阻塞）当前窗口的所有输出，直到你按下 `Ctrl-Q` 来恢复。

	* 这个功能来自硬件终端时代，但现代环境下，`Ctrl-S` 常被误触，导致终端莫名其妙"卡住"（输出暂停）。

	* 设置 `defflow off` 后，Screen 不再处理这两个字符，`Ctrl-S` 按键会直接发送给当前程序，从而避免了这个烦人的问题。

	**潜在代价：`Ctrl-S` 与文本编辑器的兼容**

	关闭流量控制的代价是，你失去了一种快速暂停屏幕输出的方法。但对大多数用户来说，这不成问题。

	* 对于一些常用的文本编辑器（特别是 Emacs），`Ctrl-S` 是一个非常重要的快捷键（用于搜索）。

	* 如果在 Screen 中开启了流量控制，你在 Emacs 里按 `Ctrl-S`，Screen 会拦截它，导致搜索功能无法使用。设置 `defflow off` 可以让 `Ctrl-S` 正确传递给 Emacs。

	**其他补充说明**

	* 设置方法： 将 `defflow off` 这一行添加到你的 `~/.screenrc` 配置文件中。

	* 作用范围： `defflow` 设置的是**新创建窗口**的默认流量控制状态，对已存在的窗口没有影响。

	* 其他方案： 如果你依然希望保留流量控制功能，同时又想使用 `Ctrl-S`，可以修改 Screen 的默认转义键（例如改为 `Ctrl-J`），但这比直接关闭流量控制要复杂一些。

* 讲讲 screen 中 flow off 的作用

    在 GNU Screen 中，**`flow off`**（注意没有 `def` 前缀）与上一条回答中的 **`defflow off`** 有着本质区别。它们的作用对象和作用时机完全不同。

    简单来说：

    **`defflow off`** 是**全局默认设置**（影响未来新建的窗口）。
    **`flow off`** 是**即时操作命令**（影响当前正在使用的这个窗口）。

    5. 如何查看当前窗口的状态

        如果你想确认当前窗口的流量控制是开还是关，可以在 Screen 命令行中输入：

        ```bash
        Ctrl-A : flow
        ```

    （不加 `on` 或 `off` 参数），Screen 会返回类似 `Flow is on` 或 `Flow is off` 的提示信息。

* 讲讲 screen 中 termcapinfo xterm* ti=\E[?1049h:te=\E[?1049l 的作用

    这是一个非常经典的 `termcapinfo` 配置，通常出现在 `screen` 或 `tmux` 的配置文件（如 `.screenrc`）中。

    它的核心作用是**修复终端（特别是 xterm 系列）在退出全屏程序（如 Vim、Less、Top）后，屏幕残留内容或滚动混乱的问题**。

    为了让你彻底理解，我们分三部分拆解：

    1. 基本语法结构

        `termcapinfo xterm* ti=... : te=...`

        - **`termcapinfo`**：告诉终端模拟器（这里是 screen/tmux）如何将内部的转义序列转换为外部真实终端的转义序列。
        - **`xterm*`**：通配符，匹配所有以 `xterm` 开头的终端类型（如 `xterm-256color`、`xterm-kitty` 等）。
        - **`ti=...`**：定义进入“全屏应用程序”模式时发送的指令（`ti` 即 `terminal initialize` 或 `smcup`）。
        - **`te=...`**：定义退出“全屏应用程序”模式时发送的指令（`te` 即 `terminal end` 或 `rmcup`）。

    2. 转义序列的具体含义

        - **`\E[?1049h`**：
          - `\E` 代表 ESC 键（ASCII 27），即转义字符。
          - `[?1049h` 是 DEC 私有模式（Private Mode）的开启指令。
          - **作用**：**保存当前屏幕内容**（存入备用缓冲区）并**切换到备用屏幕**（Alternate Screen）。全屏程序（如 Vim）会在这个干净的备用缓冲区里绘制界面。

        - **`\E[?1049l`**：
          - `l` 代表关闭该模式（low）。
          - **作用**：**切回主屏幕**（Normal Screen）并**恢复之前保存的屏幕内容**。这样当你退出 Vim 时，你会看到打开 Vim 之前的 `bash` 提示符和输出，而不是 Vim 残留的代码界面。

    3. 为什么要显式写这个配置？（解决历史遗留问题）

        在早期的 Xterm 实现中，`smcup`（进入全屏）和 `rmcup`（退出全屏）默认使用的是 **`\E[?47h` 和 `\E[?47l`**（老式备用屏幕）。

        **`1049` 是 `47` 的增强版**。区别在于：

        - **`47`**：只切换屏幕，**不保存**光标位置和属性。
        - **`1049`**：切换屏幕的同时，**保存并恢复**光标位置、字符集和视频属性。

        **为什么需要强制覆盖？**

        有些系统的 terminfo 数据库（`xterm` 条目）可能因为年代久远或自定义，仍然默认使用 `47` 而不是 `1049`。

        **加上这行配置后，强制效果如下：**

        - 当你进入 Vim 时：屏幕完全清空并保存当前 Bash 界面。
        - 当你退出 Vim 时：Bash 界面**原封不动**地恢复，且光标回到你敲 `vim` 命令之前的那一行，终端滚动历史（Scrollback）也不会被 Vim 的内容污染。

    4. 补充场景（如果你不用 Screen/Tmux）

        - **如果你在原生终端（不带 screen）下**：这行配置无效，因为 `termcapinfo` 是 screen 特有的指令。原生终端直接读取系统的 `terminfo` 数据库，通常现代终端（GNOME Terminal, iTerm2, Windows Terminal）默认已经支持 `1049`，不需要配置。

        - **如果你在 Tmux 下**：Tmux 的等效配置通常是 `set -g terminal-overrides "xterm*:smcup@:rmcup@"`（强制禁用备用屏幕），因为 Tmux 自己管理滚动缓冲区，不希望内部程序切换屏幕导致混乱。

    **总结一句话**

    **这行配置强制让 Screen 告诉 Xterm：进出全屏程序时，必须使用“保存/恢复主屏幕内容”的现代标准（1049），以防止退出 Vim 后屏幕残留垃圾或丢失之前的命令行历史。**

* 详细讲讲 screen 中 altscreen on 的作用

    `altscreen on` 这个设置，是用来解决一个在 `screen` 中很常见但又有点恼人的小问题：当你退出 `vim`、`less` 或 `top` 这类全屏程序后，它们的界面内容仍然会“粘”在终端上，挡住了你之前看到的内容。

    **问题的根源：备用屏幕 (Alternate Screen)**

    要理解这个设置，首先要了解终端的“备用屏幕”机制。

    *   **是什么**：终端（如 Terminal.app, iTerm2, PuTTY）通常维护着两个独立的显示缓冲区：**主屏幕 (Main Screen)** 和**备用屏幕 (Alternate Screen)**。

    *   **怎么用**：像 `vim`、`less`、`htop` 这样的全屏交互式程序，在启动时会切换到备用屏幕，在这个全新的“画布”上绘制界面。程序退出时，会切换回主屏幕，让一切恢复原样，仿佛程序从未运行过。这样你就能看到启动程序前执行的命令和输出，体验非常流畅。

    **`screen` 的默认行为：为什么界面会“残留”**

    问题就出在 GNU Screen 本身也是一个终端模拟器。在默认情况下（`altscreen off`），Screen 会告诉其中的程序：“我不支持备用屏幕功能”。

    因此，当 `vim` 等程序试图切换屏幕时，这个请求实际上被忽略了。程序只是在当前屏幕（Screen 提供的主视图）上直接绘制和擦除内容。如果程序退出时没有完美地清理自己画的“画布”，它的界面就会残留下来，覆盖了你之前看到的 shell 内容。

    **`altscreen on`：解决之道**

    `altscreen on` 这个指令，就是明确地告诉 Screen：“请启用备用屏幕支持”。

    这样一来，当你在 Screen 中运行 `vim` 时，行为就和你直接在终端里运行一样了：

    1.  `vim` 启动，Screen 为其切换到内部的备用屏幕。
    2.  你编辑文件，`vim` 占满整个窗口。
    3.  你退出 `vim`，Screen 自动切回主屏幕。
    4.  **结果**：`vim` 的界面消失了，你启动 `vim` 之前的 shell 内容完好无损地回来了。

    **如何启用**

    要让这个设置永久生效，只需将下面这行配置添加到你的 `~/.screenrc` 文件中即可：

    ```text
    altscreen on
    ```

    如果你只想在当前会话中临时测试一下，可以在 Screen 会话中按下 `Ctrl-a`，然后输入 `:altscreen on` 并回车。

* nonblock on 那这介呢

    `nonblock on` 这个命令的作用是**防止 `screen` 因为输出目标（比如你的 SSH 客户端）突然变慢或失去响应，而导致 `screen` 里运行的程序被卡死**。

    **为什么需要这个命令？**

    `screen` 内部运行的程序产生输出时，需要将内容发送到你的终端显示。默认情况下（`nonblock off`），如果 `screen` 发现终端暂时无法接收数据，它会**一直等待**直到终端恢复，这个过程中，整个 `screen` 窗口和其中运行的程序都会被阻塞。

    这种情况通常发生在：

    *   你按下了 `Ctrl+S` 锁住了终端。
    *   网络连接突然变慢或中断，但 SSH 会话还没完全断开。
    *   你的 SSH 客户端（如 PuTTY）暂时失去响应。

    **`nonblock on` 做了什么？**

    开启 `nonblock on` 后，`screen` 的行为会改变：
    1.  **设定超时**：当 `screen` 发现终端无法接收数据时，它不会无限期等待。`on` 等同于设置了一个 **1秒** 的超时时间。
    2.  **超时后放弃**：如果 1 秒后终端依然无法接收数据，`screen` 会将这个终端标记为“阻塞”状态，并**停止向它发送输出数据**。
    3.  **程序继续运行**：最关键的是，`screen` 内部运行的程序**不会被阻塞**，可以继续在后台运行。
    4.  **恢复与刷新**：一旦终端恢复接收数据，`screen` 会解除阻塞状态，并自动刷新显示最新的窗口内容，让你看到之前的输出。

    ### 典型使用场景

    这个设置对于需要持续运行、不能因网络波动而中断的程序特别重要，例如：

    *   **IRC 客户端 (如 irssi)**：如果 `screen` 因为网络问题被阻塞，irssi 就无法及时响应服务器的 Ping 请求，导致被服务器断开连接。开启 `nonblock on` 可以避免这种情况。
    *   **远程下载或长时间任务**：确保在 SSH 连接不稳定时，`screen` 中的下载或计算任务不会因为输出阻塞而挂起。

    **如何设置？**

    你可以在 `screen` 会话中临时启用（对当前窗口生效）：

    ```text
    Ctrl-a :nonblock on
    ```

    也可以将其写入 `~/.screenrc` 配置文件，让所有新窗口都默认启用：

    ```text
    nonblock on
    ```

    > **注意**：`nonblock on` 与 `defnonblock on` 功能相同，`defnonblock` 主要用于配置文件中，作为新窗口的默认设置。另外，这个功能也有一个权衡：当终端恢复时，可能会丢失少量无法被缓存的内容，但对于大多数追求程序稳定性的场景，这个代价是值得的。

* 讲讲 infocmp screen.xterm-256color > screen.terminfo 的作用

	这个命令 `infocmp screen.xterm-256color > screen.terminfo` 的作用是**查询名为 "screen.xterm-256color" 的终端类型描述，并将其以人类可读的文本格式重定向并保存到 `screen.terminfo` 文件中**。

	这个命令通常是 **`tic` 命令的“前置准备步骤”**，目的是为了导出一个终端描述文件进行修改或备份。让我们也像拆解上个命令一样，把它剖析开来看：

	** 命令拆解**

	* `infocmp`： 这是 **terminfo 信息比较/查询工具**（terminfo comparison tool）的命令。它的核心作用是从系统的 terminfo 数据库中读取已编译好的终端描述（二进制格式），并将其以人类可读的源格式（Source Format）输出到终端上。它还能用来比较两个终端类型之间的差异。

	* `screen.xterm-256color`： 这是要查询的**终端类型名称**。这是一个非常常见的复合终端类型，它通常表示一个运行在支持 256 色（xterm-256color）的 xterm 终端模拟器内部的 GNU Screen 会话。它结合了 `screen` 的基础能力和 `xterm-256color` 的颜色特性。`infocmp` 会在 terminfo 数据库的众多条目中精确定位这个名称。

	* `>`： 这是 Shell 的**输出重定向符**。它将 `infocmp` 原本要打印到屏幕（标准输出）的内容，完整地写入到 `screen.terminfo` 这个文件中。如果文件已存在，它会被覆盖。

	* `screen.terminfo`： 这是**输出文件的名称**。这是一个约定俗成的文件名，表示这是一个关于 "screen" 的 terminfo 源文件。你可以把它理解为 **`tic` 命令的“原材料”**。

	**命令的实际效果**

	当你执行这个命令时，会发生以下两件事：

	1. **提取数据**：`infocmp` 会在系统的 terminfo 数据库中（通常是 `/etc/terminfo` 或 `/usr/share/terminfo`）找到名为 `screen.xterm-256color` 的条目。

	2. **格式转换与保存**：它将该条目的二进制描述转换回文本格式（即 `tic` 命令能读懂的那类源文件），并通过重定向将所有文本内容保存到当前目录下一个叫做 `screen.terminfo` 的文件里。

	**它和 `tic` 命令的关系**

	如果你把上次讲的 `tic -x /usr/share/terminfo/s/screen` 和这个命令连起来看，就能明白一个完整的操作流程：

	1.  **导出**：先用 `infocmp screen.xterm-256color > screen.terminfo` 将系统中已有的终端描述**导出**为文本文件。

	2.  **修改**：你可以用文本编辑器（如 `vim`）打开这个 `screen.terminfo` 文件，根据需求添加、删除或修改其中的能力（比如调整功能键映射、更改颜色支持等）。

	3.  **编译安装**：再用 `tic -x screen.terminfo` 将修改后的文本文件**编译**并安装回 terminfo 数据库，从而覆盖或创建新的终端类型描述。

	**常见使用场景**

	* 终端定制： 许多用户会用这个方法导出一个终端描述，然后修改其中的转义序列，让功能键（如 F1-F12）或小键盘在 `screen` 下表现得更符合预期。

	* 诊断与检查： 直接查看 `screen.xterm-256color` 具体支持哪些能力（比如 `colors` 字段是否为 256），省得去翻阅晦涩的 terminfo 手册。

	* 备份： 在对系统终端数据库进行修改前，先导出一份原始描述的备份。

	**需要注意**

	* 文件内容： 生成的 `screen.terminfo` 文件通常以 `screen.xterm-256color|...` 开头，其中 `|` 后面的部分是它的别名（alias）。编辑时要注意语法的正确性。

	* 备用名称： 如果你的系统没有 `screen.xterm-256color` 这个条目，`infocmp` 会报错。此时你可以尝试查询更基础的名称，比如 `screen` 或 `screen-256color`。

* 讲讲 tic -x screen.terminfo 这个命令的作用

	这个命令 tic -x screen.terminfo 的作用是将当前目录下名为 screen.terminfo 的终端描述源文件编译成二进制格式，并安装到系统的 terminfo 数据库中，同时允许识别非标准的自定义能力。

	建议：

	备份原始描述：在覆盖系统数据库之前，先用 infocmp screen.xterm-256color > backup.terminfo 做备份。

* 讲讲 tic -x /usr/share/terminfo/s/screen 的作用

	这个命令 `tic -x /usr/share/terminfo/s/screen` 的作用是**编译一个名为 "screen" 的终端描述文件，并将其安装到系统的 terminfo 数据库中，同时允许识别非标准的自定义能力。**

	为了理解整个过程，我们可以把这个命令拆解成几个部分来看：

	**命令拆解**

	* `tic`： 这是 **terminfo 编译器**（terminfo compiler）的命令。它的核心作用是把人类可读的终端描述文本（Source Format）编译成程序能高效读取的二进制格式（Compiled Format），并安装到 terminfo 数据库中。像 `vim`、`screen`、`tmux` 这类依赖 `ncurses` 库的程序，正是通过这个数据库来了解特定终端类型支持哪些能力（如移动光标、改变颜色等）。

	* `-x`： 这是一个关键选项，意思是 **"允许非标准能力"**（Treat unknown capabilities as user-defined）。`tic` 通常只识别标准 terminfo 定义的能力。如果加上 `-x`，当它遇到不认识的扩展能力时，不会报错，而是会将其作为用户自定义能力处理并纳入编译。这能确保一些增强型终端描述或特殊配置不会因为包含非标准字段而编译失败。

	* `/usr/share/terminfo/s/screen`： 这是要编译的**源文件路径**。它通常是一个文本文件，其中包含了 "screen" 这个终端类型的所有能力描述。在 terminfo 数据库的目录树结构中，文件一般按终端名称的首字母存放在子目录下，所以 "screen" 的描述文件就在 `s/` 子目录中。

	**命令的实际效果**

	当你执行这个命令时，`tic` 程序会：

	1.  读取 `/usr/share/terminfo/s/screen` 这个源文件。
	2.  根据 `-x` 选项，宽容地处理其中的所有能力定义，包括非标准的。
	3.  将处理后的描述编译成二进制格式。
	4.  默认情况下，将编译好的文件安装到系统的 terminfo 数据库中（通常是 `/etc/terminfo` 或 `/usr/share/terminfo` 等位置，具体取决于系统配置和权限）。

	这个操作的一个常见场景是，当系统自带的 "screen" 终端描述缺失、不完整或者需要更新时，通过手动编译来确保它可用。

	** 需要注意**

	* 权限： 写入系统级别的 terminfo 数据库（如 `/usr/share/terminfo`）通常需要 root 权限。如果权限不足，`tic` 可能会尝试将文件写入用户目录下的 `$HOME/.terminfo`。

	* 验证： 如果你想先检查文件是否有语法错误，而不实际安装，可以使用 `-c` 选项（例如 `tic -c -x /usr/share/terminfo/s/screen`）。

* screen 是否有记录它接收到的重绘指令序列的 log？

	GNU Screen 确实提供了一个非常强大的底层调试功能，能够把所有接收到的数据和控制指令序列（包括 Vim 发送给它的所有重绘、移动光标等转义序列）全部记录到日志文件中。

	这个功能叫做 **输入/输出日志（Input/Output Logging）**，在 Screen 中被称为 `log` 和 `log_raw`。

	如果你想揪出 Vim 到底给 Screen 发了什么，以及 Screen 为什么没反应，可以用以下方法抓取 Log：

	1. 如何开启重绘指令日志

        因为我们要抓取的是**未经过滤的原生控制序列（Raw Control Sequences）**，所以必须同时开启标准日志和 Raw 模式：

        1. 正常打开 `screen`。

        2. 按快捷键 **`Ctrl + A`**，然后输入 **`:`**（冒号），进入 Screen 的命令行模式。

        3. 输入以下命令并回车，开启 Raw 模式（记录原始转义字符）：

            ```text
            log_raw on
            ```

        4. 再次按 **`Ctrl + A`**，然后按下 **`H`**（大写的 H，即 `Shift + H`）。

            * 此时屏幕底部会提示：`Creating logfile "screenlog.0"`。

        现在，Screen 已经开始把你终端上发生的所有一举一动（包括不可见的重绘控制符）记录到当前目录下的 `screenlog.0` 文件中了。

	2. 复现并抓取错误

        1. 在当前 Screen 窗口中打开 `vim`。
        2. 疯狂做一些会导致页面混乱的操作（比如滚屏、快速切换模式）。
        3. 当屏幕**刚一变混乱**的时候，立刻按下 **`Ctrl + A`**，然后按 **`H`** 关闭日志录制（保护现场，防止后面的重绘日志把错误的日志冲掉）。

	3. 如何分析 `screenlog.0`

        由于控制序列包含大量的不可见字符（如 `ESC` 键 `\033` 或 `^[`），直接用 `cat` 或普通的文本编辑器是看不出端倪的。你需要使用 `od`、`hexdump` 或者 `less` 来查看。

        **使用 `less` 查看（推荐）：**

        ```bash
        less -r screenlog.0
        ```

        在日志中，你会看到大量类似这样的底层指令：

        * `^[[H` （将光标移动到左上角）
        * `^[[2J` （清空整个屏幕）
        * `^[[m` （重置颜色）

	** 核心排查方向：**

	你可以重点搜索 Vim 发送的清屏重绘序列。如果页面混乱时，日志里**只有**文字内容，**完全没有**出现 `^[[2J` 或 `^[[H` 这样的清屏/移动光标序列，那就坐实了：**Vim 压根就没有向 Screen 发出重绘指令**（说明是 Vim 内部的 `term` 驱动判断失误）。

	相反，如果日志里**有**这些清屏指令，但外层的 Cygwin 却没有清屏，那就说明：**Screen 接收到了，但在转发给 Cygwin 时把这个信号弄丢了**（Screen 的 termcap 问题）。

* 设置好 bash 的环境变量后，打开 screen，此时 screen 会继承 bash 中所有的环境变量。

* screen 在恢复会话时，并没有成熟的机制自动更新环境变量，比如 DISPLAY

* 更新 env

    * 使用`screen-sendenv`

        repo: <https://github.com/DarwinAwardWinner/screen-sendenv>

        1. 在当前终端（拥有新环境变量）中运行脚本，将变量推送到目标 screen/tmux 会话中，使得该会话中之后新开的窗口能继承新变量

            ```bash
            screen-sendenv.py [选项] [变量名或变量=值 ...]
            ```

            * example 1:

                ```bash
                screen-sendenv.py -t screen DISPLAY
                ```

                把当前 shell 里新的 DISPLAY 值推送到名为 screen 的会话中

            * example 2:

                ```bash
                screen-sendenv.py -t screen DISPLAY=":2"
                ```

                推送指定的环境变量值

            * example 3

                ```bash
                ./screen-sendenv.py DISPLAY
                ```

                这个是发送至所有会话中吗？

        2. 在 screen 中新开一个会话，即可继承更新的 env 值

    * 使用 screen 的命令`setenv`

        先按`Ctrl + A`，再按`:`，进入 screen 的命令模式。

        执行`setenv DISPLAY :0`即可更新 DISPLAY 变量值。

        再打开新的 screen 窗口，即可生效。对当前已经存在的窗口无效。

    * 手动 export 变量，或者使用 screen -X 模拟键盘输入，对所有窗口进行广播

        example:

        ```bash
        screen -S mysession -X stuff "export DISPLAY=$(echo $DISPLAY)\n"
        ```

        向 mysession 会话模拟键盘输入`export DISPLAY=xxx`

    * tmpfile + screen-sendenv + temp file 更新环境变量

        ```bash
        # 定义需要同步的变量列表
        VARS_TO_UPDATE="DISPLAY DBUS_SESSION_BUS_ADDRESS SESSION_MANAGER GPG_AGENT_INFO"

        # 推送到 screen 的函数
        screen_pushenv () {
            screen-sendenv.py -t screen $VARS_TO_UPDATE
        }

        # 从 screen 拉取（更新当前 shell）的函数
        screen_pullenv () {
            tempfile=$(mktemp -q) && {
                for var in $VARS_TO_UPDATE; do
                    # 让 screen 会话里的 shell 执行 echo 导出命令并写入临时文件
                    screen sh -c "echo export $var=\$$var >> \"$tempfile\""
                done
                # 在当前 shell 中执行这些导出命令
                . "$tempfile"
                rm -f "$tempfile"
            }
        }
        ```

        使用流程：

        1. 在新登录的终端里，运行 screen_pushenv。这会把新的环境变量值注入到后台运行的 screen 会话中。

        2. 运行 screen -r 重新连接到你的 screen 会话。

        3. 在 screen 会话的现有窗口里，运行 screen_pullenv。这会让当前 shell 立即读取并应用新的变量值。之后新开的窗口也会自动继承。

### 会话 (session) 常用操作

* 新建会话

    `screen -S <名字>`

    创建并进入一个自定义命名的会话

* 查看所有会话列表

    `screen -ls`

* 重新连接到会话 (resume)

    `screen -r my_session`

* 将会话切换到后台, 脱离 (detach) 当前会话

    在会话内按 Ctrl + A, 然后按 d

* 从外部关闭会话

    screen -S my_session -X quit

    这里的`-S`后面也可以跟 session 的编号。

* 清查后台有问题 (dead) 的会话

    ```bash
    screen -wipe
    ```

    `screen -wipe` 的作用是**清理 `screen` 会话的“残留记录”**。当 `screen` 会话因异常（如系统崩溃、进程被强制杀死、网络完全中断）而非正常退出时，它在 socket 目录中留下的会话文件可能不会被自动删除。`screen -wipe` 会扫描这些目录，检查哪些记录对应的 `screen` 进程已经不存在，并把这些无效记录删掉。

    ### 为什么需要它

    正常情况下，当你用 `exit` 退出最后一个 `screen` 窗口，或者用 `C-a \` 彻底退出时，`screen` 会自行清理。但如果会话是非正常终止的，系统中就会残留一个“死”会话条目。

    这时，如果你尝试用 `screen -r` 恢复，`screen` 可能会提示类似“There is no screen to be resumed”或“No screen session found”，或者虽然列出了会话但根本无法连接。`screen -wipe` 就是用来修正这种不一致状态的。

    ### 典型使用场景

    你运行 `screen -ls` 时，看到某个会话被标记为 **`(Dead ???)`** 或类似状态，尝试 `screen -r` 又失败。此时执行：

    ```bash
    screen -wipe
    ```

    它会输出被清理掉的无效会话信息，之后 `screen -ls` 的列表就干净了。如果只想清理特定会话，也可以带上会话标识，但通常直接运行无参数的 `screen -wipe` 即可。

    ### 一个需要注意的点

    `screen -wipe` **不会**杀掉任何还在运行的进程。它只清理那些已经确定失效的“残留记录”。如果你的会话其实还活着，只是暂时处于 detached 状态，`-wipe` 不会动它。

* 强制 attach 到一个正在被使用的会话

    ```bash
    screen -x <会话名或ID>
    ```

    强制接入一个已经被其他终端**Attached（连接中）** 的会话，让多个终端同时连接到一个会话，实现多屏协作。

* 强制"抢夺"会话（独占模式）

    ```bash
    screen -d -r <会话名或ID>
    ```

    独占这个会话，把别人"踢"下线

    `-d` 选项会先从远程终端强制分离（Detach）该会话，`-r` 选项则会将其恢复（Resume）到当前终端。这条命令的最终效果就是把你指定的会话"抢"过来。

* 强制分离并接管会话

    ```bash
    screen -D -RR <会话名或ID>
    ```

    这个命令会强制分离所有其他连接，并接管会话，如果会话不存在，甚至会尝试创建一个新的。

### 窗口 (window) 创建，查看，切换，删除

* 给窗口重命名

    1. 按下 **`Ctrl + a`** 然后按 **`A`** (大写 A，即 `Shift + a`)。

    2. 删掉旧名字，输入新名字（如 `Database` 或 `Log-Monitor`）并回车。

    3. 之后再用 `Ctrl + a` + `"` 查看时，就能一眼认出哪个窗口是做什么的了。

* 查看当前窗口的详细状态

    `Ctrl + a`, 然后按 `i` (info)

    这会在屏幕底部显示当前窗口的详细参数，包括：

    * 窗口的分辨率（宽x高）。

    * 当前使用的字符编码（如 `UTF-8`）。

    * 窗口编号和名称。

* 快速查看当前窗口的状态

    `Ctrl + a`, 然后按`w`

    屏幕的左下角（或状态栏）会弹出一行临时文字，显示类似 `0* bash  1- bash  2 bash` 的信息：

    * **数字**：窗口编号。

    * **星号 `***`：代表你当前所在的窗口。

    * **减号 `-**`：代表上一个窗口。

    * **名称**：默认通常是你的 Shell 名称（如 `bash` 或 `zsh`）。

* 在当前会话中创建一个新的子窗口

    `Ctrl + a`, 然后按 `c`

* 从内部关闭窗口

    * 正常关闭

        Ctrl + d

        使用 exit 退出 shell 也可以关闭当前会话。

    * 强行关闭

        Ctrl + A, 然后按 K

        然后按 `y` 确认，即可杀掉当前窗口。

* 在 GNU `screen` 中，默认情况下它会按照你创建窗口的顺序自动分配编号（0, 1, 2...）

* 修改 (或交换) 当前窗口的编号

    1. 切换到你想修改编号的窗口。

    2. 按下`Ctrl + A`，然后输入冒号 `:` 进入命令模式。

    3. 输入 `number <新编号>` 并回车。

        example: `:number 1`

    注意： 如果新编号已经被其他窗口占用了，`screen` 会提示失败。你需要先把占用该编号的窗口改到别的数字上。

    对于较新版本的 screen, 如果该编号已被占用，会自动交换两个窗口的编号.

* 查看所有窗口列表

    1. 按下 `Ctrl + A` 然后按 `"`（双引号）。

    2. 屏幕上会弹出一个当前所有窗口的列表。

        **标识**：列表里带有 `*` 的是当前正在查看的窗口，带有 `-` 的是上一个切换过的窗口。

    3. 使用 **方向键** 或 **j/k** 键上下移动光标，按 **回车键 (Enter)** 即可直接切换到该窗口。

* 切换窗口

    * 按编号切换窗：

        `Ctrl + a` 然后按 **数字键 (0-9)**：直接跳到对应的窗口。

    * 切换到相邻窗口

        * `Ctrl + A` 然后按 `n` (Next)：切换到**下一个**编号的窗口。

        * `Ctrl + A` 然后按 `p` (Previous)：切换到**上一个**编号的窗口。

    * 回看切换

        `Ctrl + a` 然后按 `Ctrl + a`：在当前和上一次查看的两个窗口之间快速来回切换。

### 分栏

* 详细讲讲 screen 中分栏的用法

    在 GNU Screen 中，分栏（官方称为 Regions，即区域）的核心用法是：先用 `C-a S`（水平分割）或 `C-a |`（垂直分割）切出区域，再用 `C-a Tab` 切换焦点，最后在不同区域里分别显示不同的窗口。需要留意的是，普通的分割在 detach 后不会保留，如果希望分栏布局能持久保存，需要配合 Layout 功能使用。

    ### 基础操作：分割、切换与关闭

    Screen 的所有命令默认以 `Ctrl+a` 作为前缀键，下文用 `C-a` 表示。

    **分割区域**
    - **水平分割**：`C-a S`（大写 S）。这会把当前区域上下切成两个，新出现的区域默认显示一个空白窗口。
    - **垂直分割**：`C-a |`（竖线）。这会把当前区域左右切成两个。
    - **性能提醒**：官方文档特别指出，在当前实现下，垂直分割区域中的滚动数据（如 `cat` 或 `tail -f` 的输出）显示速度会明显慢于非垂直分割区域，使用时需要留意。

    **切换焦点**
    - 使用 `C-a Tab` 可以在各个区域之间循环切换输入焦点。焦点所在的区域会接收你的键盘输入。

    **关闭区域**
    - **关闭当前区域**：`C-a X`。这会杀掉当前焦点所在的区域（如果只剩一个区域则无效）。
    - **只保留当前区域**：`C-a Q`。这会关闭除当前焦点区域外的所有其他区域。

    ### 在区域中显示窗口

    分割出来的新区域默认是空白的。你需要把已有的 Screen 窗口（window）指派到该区域，或者新建一个窗口。

    常见的做法是：先用 `C-a Tab` 把焦点移到目标区域，然后用 `C-a c` 新建一个 shell 窗口，或者用 `C-a 数字` / `C-a "` 切换到一个已存在的窗口，这个窗口就会显示在你当前聚焦的区域里。

    ### 进阶：用 Layout 持久保存分栏布局

    基础的 `C-a S` 或 `C-a |` 分割出来的布局，在你 detach（分离）再 reattach（重新连接）之后就会丢失，回到单一全屏状态。如果你希望每次连回来都能看到固定的分栏布局，就需要使用 **Layout** 功能。

    **常用 Layout 命令**（在 `C-a :` 进入的命令模式下输入）：

    - `layout new [标题]`：创建一个新的布局。创建后，Screen 会回到单一全屏状态，让你从这个干净状态开始重新分割区域、指派窗口。你可以给布局起个名字方便识别。
    - `layout save [标题]`：手动保存当前布局的区域排列方式。默认情况下 `layout autosave` 是开启的，所以 detach 时会自动记住当前排列；如果你想恢复到某个特定的手动保存状态，可以用这个命令。
    - `layout next` / `layout prev`：在已保存的多个布局之间切换。
    - `layout show`：列出所有布局的编号和标题，当前布局会被标记出来。

    **使用建议**：如果你需要一套固定的工作环境（比如上方跑日志，下方跑命令），可以先 `C-a :layout new work` 创建一个新布局，然后分割区域并分别放好窗口，之后 detach 再 attach，Screen 会自动恢复你离开时的排列。如果需要更保险，可以再执行一次 `layout save` 手动存一下。

* screen 分栏显示（类似 Vim 的 Split）

    `screen` 确实支持分栏，但逻辑和 Vim 略有不同：它先切分“区域（Region）”，然后你需要把“窗口（Window）”填进去。

    分栏操作：

    * 水平分栏：`Ctrl + a` 然后按 `S` (大写 S)。

    * 垂直分栏：`Ctrl + a` 然后按 `|` (竖线键，通常是 `Shift + \`)。

    分栏后的导航：

    * 移动光标：
    
        `Ctrl + a` 然后按 `Tab`。光标会在不同的分栏区域间跳动。

    * 填入内容：

        刚分好的栏是**空白**的。你需要跳到那个空白区域，然后：

        * 按 `Ctrl + a` 然后按 `c`：在那里创建一个新窗口。

        * 或者按 `Ctrl + a` 然后按数字（如 `0`）：把已有的窗口调到这个区域显示。

    关闭分栏：

    * **关闭当前栏**：`Ctrl + a` 然后按 `X` (大写 X)。

    * **只留当前栏（关闭其他所有）**：`Ctrl + a` 然后按 `Q` (大写 Q)。

    **Screen vs Tmux：一个真诚的建议**

    虽然你在问 `screen`，但不得不提的是，如果你对**分栏**、**鼠标拖拽**、**持久化布局**有较高要求，**Tmux** 是目前更现代、更强大的选择。

    | 特性 | Screen | Tmux |
    | --- | --- | --- |
    | **垂直分栏** | 部分老版本不支持 | 原生完美支持 |
    | **分栏持久化** | 重连后布局常消失 | 配合插件可完美恢复布局 |
    | **状态栏** | 需复杂配置 | 默认自带，信息丰富 |
    | **学习曲线** | 略低 | 略高（但回报大） |

### 快捷键与映射

* 映射 alt 开头的快捷键

    * 映射 alt + 方向键, 功能为切换窗口

        ```screen
        bindkey "[1;3A" prev
        bindkey "[1;3B" next
        ```

        这里的双引号中的内容，需要在 vim 中使用 ctrl + v，然后按 alt + up / down 箭头来输入。

        如果是切换“分屏区域（region）”，那么可能得这样写：

        ```screen
        # bindkey "[1;3B" focus down
        ```

    * 映射 alt + 字母，ai 回答（未验证）

        GNU Screen 的 `escape` 命令本身**不直接支持 `Alt` 修饰键的简写语法**，但可以通过两种方式实现：利用 `bindkey` 配合寄存器做中转，或直接写入 Alt 键对应的八进制转义码。

        ### 方法一：用 `bindkey` + 寄存器模拟（推荐，可移植性较好）

        原理是让 Screen 保持默认的 `Ctrl-a` 作为前缀，但把 `Alt+某键` 映射成“先发送 `Ctrl-a`，再触发命令”。这样 `Alt+键` 就等效于原来的 `Ctrl-a 键`。

        在 `~/.screenrc` 中加入：

        ```screen
        # 保持默认前缀 Ctrl-a
        escape ^Aa

        # 定义一个辅助寄存器，内容为 Ctrl-a
        register S ^A

        # 把 Alt+x 映射为：先输出寄存器 S（即 Ctrl-a），从而进入 Screen 命令模式
        bindkey "^[x" process S
        ```

        说明：`^[` 是 ESC 的表示法，终端里 `Alt+x` 通常发送 `ESC` 后跟 `x`，所以 `"^[x"` 就是 Alt+x 的字符序列。执行后，按 `Alt+x` 再按其他键，效果等同于 `Ctrl-a` 加那个键。如果你想让 `Alt+空格` 也充当前缀，可以取消注释 `bindkey "^[ " process S`。

        ### 方法二：直接用八进制码设置 `escape`

        `escape` 命令接受反斜杠加八进制数来指定字符。Alt 键在某些终端/编码下会发送特定的高位 ASCII 码。

        例如，有用户报告在某些 Linux 环境下 `Alt+x` 的编码是八进制 `370`，于是：

        ```screen
        escape \370x
        ```

        这会把命令前缀设为 `Alt+x`（同时 `x` 作为字面量发送键）。

        **注意**：这个八进制码高度依赖终端类型、语言环境和键盘编码，不一定通用。你可以用 `Ctrl-v` 然后按 `Alt+x` 来查看实际发送的字符，或参考 `od`/`hexdump` 的输出确定具体值。

        ### 关键限制与注意事项

        - **Screen 原生不支持 `Alt` 简写**：`man screen` 中 `escape` 的参数只接受单字符、`^x` 形式、八进制码或反斜杠转义，没有 `M-x` 或 `Alt-x` 的语法。
        - **终端兼容性**：`Alt` 键在不同终端（xterm、gnome-terminal、PuTTY、macOS Terminal）下发送的序列可能不同。macOS 默认 Option 键不发送 Meta，需要在终端设置里启用“Use Option as Meta key”。
        - **`bindkey` 方案更稳妥**：因为它不依赖 Alt 键的具体编码，只要终端把 `Alt+x` 识别为 `ESC x`（绝大多数终端默认如此），就能工作。

    Screen 的 bind 命令只接受单个字符或两个字符的序列（如 ^x）。而方向键（无论是否带 Alt）发送的都是多个字符的转义序列（例如 ESC [ B）。因此 bind 无法直接捕获箭头键。不能用 bind，必须用 bindkey，并且需要先获取终端实际发送的转义序列。

    bindkey 用于管理输入翻译表，可以绑定任意长度的字符串序列。

    bindkey -k 依赖 termcap 名称（如 kd），它只能绑定不带修饰键的原始方向键，无法区分 Alt 组合。

* 如果在 screen 里启动了一个 qemu，导致 qemu 的 ctrl + A 和 screen 的 ctrl + A 冲突了，怎么办，怎么才能把 ctrl + A 传递到 qemu 里

    在 `screen` 里运行 `qemu` 时，解决 `Ctrl + A` 冲突主要有下面两种办法。如果想用临时方法，可以参考方法一；如果需要长期使用，建议配置方法二。

    * 方法一：临时传递快捷键（最简单）

        在不改动任何配置的情况下，可以直接通过`screen`的转义功能将 `Ctrl + A` 传递给 QEMU。

        **操作方法**：按 **`Ctrl + A`**，然后再按一次 **`A`** 。

        这个操作的原理是，先使用 `Ctrl + A` 告诉 `screen`“我要输入一个命令”，紧接着再按一次 `A`，`screen` 就会理解你想要把 `Ctrl + A` 这个按键组合直接发送给当前窗口里的程序（也就是 QEMU），而不是作为 `screen` 自己的快捷键 。

        注：

        1. 经验证，这个方法可行，qemu 可以正常进入后台模式s

    * 方法二：修改 `screen` 的快捷键（一劳永逸）

        如果你需要频繁向 QEMU 发送 `Ctrl + A`，每次都按两下会比较麻烦。更彻底的办法是修改 `screen` 的默认命令前缀键。

        **操作方法**：编辑 `~/.screenrc` 文件，添加一行配置，把 `screen` 的命令前缀从 `Ctrl + A` 换成其他组合键。例如，改为 `Ctrl + B`：

        ```conf
        escape ^Bb
        ```

        保存文件后，新开的 `screen` 会话就会生效。之后，所有 `screen` 的命令（如新建窗口、分屏等）都要用 `Ctrl + B` 来触发，而 `Ctrl + A` 就可以完全交给 QEMU 来使用了。

    **补充说明**

    1. 确认你的 QEMU 启动参数
    
        上述的 `Ctrl + A` 快捷键生效的前提是，你在启动 QEMU 时使用了 `-nographic` 或 `-curses` 参数，这会启用 QEMU 的字符后端多路复用器（multiplexer）。

    2. 切换 QEMU 控制台
    
        在 QEMU 的 `-nographic` 模式下，如果你需要切换到 QEMU 的 Monitor 控制台，可以使用 `Ctrl + A`，然后按 `C` 。

    3. 高级技巧：修改 QEMU 快捷键
    
        如果你不想修改 `screen`，也可以考虑在启动 QEMU 时添加 `-echr 十六进制键码` 参数，将 QEMU 自己的 escape 键改成其他按键。不过这种方法不如修改 `screen` 那么直接和常用 。

* 详细讲讲 screen 中如何设置自定义的快捷键

    在 Screen 中设置自定义快捷键，核心是使用 `bind` 命令。你需要把命令写进 `~/.screenrc` 配置文件里，这样每次启动 Screen 都会生效。所有自定义快捷键都建立在默认的命令前缀键 `Ctrl+a`（下文用 `C-a` 表示）之后触发。

    ### 核心命令：`bind` 的语法

    `bind` 命令的基本格式是 `bind [key] [command]`。

    - **`key` 参数**：指定你要绑定的按键。它可以是单个字符（如 `k`）、`^` 加字符表示的控制键（如 `^f` 代表 `Ctrl+f`），或者用反斜杠加八进制数表示的 ASCII 码。
    - **`command` 参数**：指定按下快捷键后要执行的 Screen 内部命令，比如 `screen`（新建窗口）、`select`（切换窗口）、`title`（重命名窗口）等。
    - **移除绑定**：如果只写 `bind` 和 `key` 而省略 `command`，就会移除该按键上原有的绑定。

    ### 实用配置示例

    下面这些例子可以直接复制到你的 `~/.screenrc` 文件里。

    **基础重映射与新建窗口**
    如果你觉得默认的 `C-a` 前缀键不顺手，或者想用空格键快速查看窗口列表，可以这样写：

    ```screenrc
    # 将 C-a 前缀键改为 C-b（如果你更喜欢 C-b）
    # 注意：这行要放在文件最前面，后续绑定都会基于新前缀
    # escape ^Bb

    # 把空格键绑定为“显示窗口列表”功能
    # 效果：按下 C-a 空格，等同于默认的 C-a C-w 或 C-a "
    bind ' ' windows

    # 绑定 C-f 为“新建一个标题为‘远程’的窗口并执行 ssh”
    # 效果：按下 C-a C-f，Screen 会新建一个窗口并运行指定命令
    bind ^f screen -t '远程' ssh user@example.com
    ```
    以上用法参考了 Screen 官方手册中的典型示例。

    **创建多级快捷键（Command Class）**
    如果你觉得 `C-a` 后面的可用按键太少，或者想避免冲突，可以用 `-c` 选项创建一个“命令类”，实现类似 `C-a` 之后再按一个键进入另一套按键映射的效果。

    ```screenrc
    # 绑定一个按键（比如 - 号）来激活名为 "nav" 的命令类
    bind - command -c nav

    # 在 "nav" 类下，定义数字键 1、2、3 分别跳转到窗口 1、2、3
    # 效果：按下 C-a - 1，会切换到窗口 1
    bind -c nav 1 select 1
    bind -c nav 2 select 2
    bind -c nav 3 select 3
    ```
    这样一来，你就获得了一组以 `C-a -` 为前缀的新快捷键，不会和主键位冲突。这个机制在手册中有明确说明。

    **绑定功能键（如 F1）**
    想用 F1 键直接切到第一个窗口，需要借助 `bindkey` 命令，通过 termcap 名称来指定功能键。

    ```screenrc
    # 将 F1 键（termcap 名称为 k1）绑定为“切换到窗口 1”
    bindkey -k k1 select 1
    ```
    `bindkey` 专门处理终端层面的按键序列，适合功能键和方向键这类特殊按键。

    ### 如何生效与查看

    - **生效方式**：把上述配置写入 `~/.screenrc` 后，新开的 Screen 会话会自动加载。如果想让修改在当前已连接的会话里立即生效，可以在 Screen 里按 `C-a :` 进入命令行模式，输入 `source ~/.screenrc` 并回车。
    - **查看现有绑定**：在 Screen 会话中按下 `C-a ?`，会显示帮助页面，其中列出了所有内部命令及其当前绑定的按键，也包括你自定义的那些。

### 历史输出与内容复制

* `Ctrl + a` + `[`：进入**复制模式**。你可以用方向键翻页查看历史滚屏记录，按 `Esc` 退出。

* screen 如何上下滚动查看 terminal 输出

    在 `screen` 中，你不能直接用鼠标滚轮或平常的 `Shift + PageUp/PageDown` 来滚动屏幕，因为 `screen` 接管了终端的显示缓存。

    要查看历史输出，你需要进入 `screen` 的 **“复制模式”（Copy Mode）**。

    1. 核心操作步骤

        1. **进入模式**：按下 **`Ctrl + a`**，然后按 **`[`** (左方括号)。

            * 此时你会发现光标变成了一个可以移动的方块，屏幕右上角可能会出现类似 `Copy mode` 的提示。

        2. **上下滚动**：

            * **方向键**：上/下/左/右 逐行移动。
            * **翻页键**：`PageUp` 和 `PageDown`。
            * **类 Vim 快捷键**（推荐）：

                * `k` / `j`：上 / 下移一行。
                * `u` / `d`：向上 / 向下翻半屏 (Up / Down)。
                * `b` / `f`：向上 / 向下翻全屏 (Back / Forward)。
                * `g`：跳到文件最开头；`G`：跳到文件最末尾。

        3. **退出模式**：按 **`Esc`** 键（连按两次更保险）或 `Enter`。

            * 退出后，光标会回到最底部，恢复正常的命令行输入状态。

    2. 为什么我滚不上去？（缓存设置）

        如果进入模式后发现只能向上翻几行就到头了，说明 `screen` 默认的**回滚缓冲区（Scrollback Buffer）**太小了。

        **临时解决方法**：

        启动 screen 时指定缓冲区行数（例如 10000 行）：

        ```bash
        screen -h 10000
        ```

        **永久解决方法**：

        修改你的 `~/.screenrc` 文件（如果没有就创建一个）：

        ```bash
        nano ~/.screenrc
        ```

        在文件中添加这一行：

        ```bash
        defscrollback 10000
        ```

        保存退出。以后新建的每一个 screen 窗口都会拥有 10000 行的历史记录。

    3. 进阶技巧：搜索关键词

        进入 `Copy mode` (`Ctrl + a` + `[`) 后，你可以像在 `less` 或 `vim` 中一样搜索内容：

        * 按 **`/`**：向下搜索字符串。
        * 按 **`?`**：向上搜索字符串。
        * 按 **`n`**：跳转到下一个匹配项。

    **提示**

    如果你使用的是 **Tmux**，操作逻辑非常相似：`Ctrl + b` + `[` 进入模式，然后可以用方向键或 Vim 键位滚动。

    **要不要顺便把 `defscrollback` 配置进你的 `.screenrc` 里？我可以给你一个更完整的“好用版” screen 配置文件内容。**

* 那么进入 copy 模式后，我该如何使得键盘像vim 那样复制内容？

    既然你已经进入了 **Copy Mode** (`Ctrl + a` + `[`），`screen` 本身的设计逻辑就非常接近经典的 `vi`。

    以下是在 `screen` 中像 Vim 一样“选取、复制、粘贴”的标准动作：

    1. 像 Vim 一样复制 (Copy)

        在 Copy Mode 状态下（光标可自由移动时）：

        1. **定位起始点**：使用 `h/j/k/l` 或方向键将光标移动到你想复制的文字开头。
        2. **标记开始 (Set Mark)**：按下 **`Space`** (空格键)。

            * 你会发现光标下的字符被反色显示，这表示选区开始了。


        3. **移动选区**：继续移动光标，你会看到被选中的部分变色。

        4. **完成复制 (Yank)**：再次按下 **`Space`** (空格键) 或 **`Enter`**。
            * 选中的内容现在已经存入 `screen` 的内部剪贴板（Exchange Buffer）中。

            * 此时会自动退出 Copy Mode，回到正常终端状态。

    2. 像 Vim 一样粘贴 (Paste)

        要把刚才复制的内容贴出来：

        * 按下快捷键：**`Ctrl + a`** 然后按 **`]`** (右方括号)。

            * 这就相当于 Vim 里的 `p`。

    3. 高级技巧：Vim 党必备

        如果你习惯了 Vim 的快捷键，在 Copy Mode 里这些也是通用的：

        * **`0` / `$**`：跳到行首 / 行尾。
        * **`w` / `b**`：按单词向后 / 向前跳。
        * **`g` / `G**`：跳到缓冲区最顶端 / 最底端。
        * **`/`**：向下搜索；**`?`**：向上搜索。

    ⚠️ 一个常见的“坑”：剪贴板隔离

    **请注意**：`screen` 的这个复制粘贴是**它内部的**。

    * 这意味着你用 `Space` 复制的内容，**无法直接**在你的 Windows 或 macOS 桌面通过 `Ctrl + V` 粘贴出来。

    * 它只能在同一个 `screen` 会话的其他窗口（Window）里通过 `Ctrl + a` + `]` 粘贴。

    > **如果你想把服务器上的内容复制到本地电脑：**

    > 建议按住键盘上的 **`Shift`** 键，然后直接用**鼠标拖拽选中**（这样会绕过 `screen` 的拦截，调用本地终端模拟器的复制功能），再在本地执行常规粘贴。

    **想让 `screen` 在复制时更顺手吗？我可以教你如何在 `.screenrc` 里把这些快捷键映射得更像现代编辑器。**

* 使用 screen 后，进入 ctrl + a, [ 的复制模式，然后使用两次空格复制完数据后，进入 vim 中，insert 模式，然后使用 ctrl + a, ] 粘贴。但是由于 vim 有 autoindent，此时会造成输出里有大量的自动缩进。如何解决这个问题？

    这是一个非常经典且让人头疼的“梯形缩进”问题。原因在于 Vim 的 `autoindent`（自动缩进）误把 `screen` 粘贴进来的文本当成了你正在**手动输入**的代码，结果每一行都在前一行的基础上叠加上一次缩进。

    解决这个问题的最佳方案是利用 Vim 的 **`paste` 模式**。在这个模式下，Vim 会暂时关闭所有的自动缩进和快捷键映射，完美还原复制的内容。

    以下是几种最实用的解决方法：

    **方法一：临时开启 paste 模式（最常用）**

    在准备粘贴之前，先在 Vim 中执行以下步骤：

    1. 按 `Esc` 退出当前的 Insert 模式，回到 Normal 模式。
    2. 输入 `:set paste` 并回车。
    3. 按 `i` 进入 Insert 模式（此时底部会显示 `-- INSERT (paste) --`）。
    4. 使用 `Ctrl + a, ]` 粘贴你的文本。
    5. 粘贴完成后，按 `Esc` 回到 Normal 模式，输入 `:set nopaste` 恢复普通的编辑模式。

    **方法二：绑定快捷键快速切换（一劳永逸）**

    频繁输入 `:set paste` 略显麻烦，你可以在你的 `~/.vimrc` 文件中加一行配置，绑定一个快捷键（比如 `F2`）来一键切换：

    ```vim
    set pastetoggle=<F2>
    ```

    **使用方法：**

    在 Vim 的 Insert 模式或 Normal 模式下，直接按下 `F2` 键，就能在“普通模式”和“粘贴模式”之间无缝切换，省去了手动敲命令的麻烦。

    screen 的复制缓冲区与文件的交互：

    * 方案一：让 screen 把复制内容自动写进文件，Vim 直接读取

        这是纯终端环境下的终极魔改。我们可以让 `screen` 在复制时，把内容同步写到一个临时文件里，然后让 Vim 去读这个文件。

        1. 在你的 `~/.screenrc` 中加入这行配置（允许写出缓冲区）：

            ```screen
            bufferfile /tmp/screen-exchange
            ```

        2. 在 `~/.vimrc` 中写一个快捷键（比如映射到 `F3`）：

            ```vim
            nnoremap <F3> :r /tmp/screen-exchange<CR>
            ```

        **使用流程：**

        * 在 `screen` 中用 `Ctrl + a, [` 选中并复制文本。
        * 复制完成后，按下 `Ctrl + a, >`（这会把刚刚复制的内容写入 `/tmp/screen-exchange` 文件）。
        * 打开 Vim，在 **Normal 模式**下直接按 `F3`。Vim 会直接把文件内容读进来，**完全不经过 Insert 模式，因此绝对不会触发任何自动缩进！**

    * 方案二：利用 `xclip` / `xsel` 连通系统剪贴板（需要 X11 支持）

        如果你的 `screen` 运行在本地 Linux，或者通过 `ssh -X` 连接到服务器，你可以让 `screen` 复制的内容直接进入系统的 `+` 寄存器。

        在 `~/.screenrc` 中加入：

        ```screen
        bindkey -m ' ' eval 'stuff \015' 'writebuf' 'exec sh -c "xclip -sel clip /tmp/screen-exchange"'
        ```

        *(注：这串命令的意思是，当你用空格结束 screen 复制时，它自动把内容扔给系统的剪贴板 `xclip`)*

        一旦配置成功，`screen` 复制的内容就真的进入系统剪贴板了。此时你在 Vim 中（需要 Vim 支持 `+clipboard`），直接在 Normal 模式下敲 **`"+p`** 就能秒贴，同样不需要进入 Insert 模式，完美避开缩进问题。

    **总结来说：** 如果不想折腾复杂的配置，遇到 `screen` 粘贴时，最省心的方式依然是前面提到的 **方法二（用 `F2` 切换 `pastetoggle`）**。

    * screen append

        默认情况下，如果你直接使用 `Ctrl + a, >`（执行的是 `writebuf` 命令），`screen` 会**直接覆盖**旧的 `screen-exchange` 文件，而不会追加。

        但是，`screen` 内部其实提供了一个**内置的追加机制**。它允许你在**复制文本的阶段**就把内容“追加”到 `screen` 的内部缓冲区里，然后再通过 `Ctrl + a, >` 一次性写出去。

        这里有两种实现追加的方法：

        方法一：利用 Screen 的内置“追加复制”模式（推荐，纯原生）

        当你进入 `screen` 的复制模式后，可以通过以下操作实现追加：

        1. 按 `Ctrl + a, [` 进入复制模式。
        2. 移动光标到你想复制的起点，按下**第一下空格**（设置起点）。
        3. 移动光标到终点。**注意：此时不要按空格，而是按下大写的 `A` 键。**
        4. 按下 `A` 后，当前选中的文本就会追加（Append）到你上一次复制的内容后面，并自动退出复制模式。
        5. 此时再按下 `Ctrl + a, >`，写入到 `screen-exchange` 文件里的就是多次累加后的完整内容了。

        方法二：在 Shell 层面通过重定向追加（适合需要多次独立写入）

        如果你希望每次按 `Ctrl + a, >` 时，它在文件末尾追加，而不是覆盖，原生 `writebuf` 命令没有直接提供 `append` 参数。但我们可以通过在 `~/.screenrc` 中自定义一个快捷键，利用 shell 的 `>>` 符号强行追加。

        在你的 `~/.screenrc` 中加入这样一行：

        ```screen
        # 将 Ctrl + a, M 绑定为：将缓冲区写到临时文件，然后利用 cat 追加到 screen-exchange
        bind M eval "writebuf /tmp/screen-tmp" "exec sh -c 'cat /tmp/screen-tmp >> /tmp/screen-exchange'"
        ```

        **使用流程：**

        1. 正常用 `Ctrl + a, [` 和双击空格复制第一段。

        2. 按下 `Ctrl + a, M`（大写 M），内容被追加到 `/tmp/screen-exchange`。

        3. 复制第二段，再次按下 `Ctrl + a, M`……

        4. 这样你就可以无限追加。最后在 Vim 中直接用 `:r /tmp/screen-exchange` 一把读入。

        注：用这个方法前，记得先去 `/tmp/screen-exchange` 把旧文件删掉或清空，以免混入以前的历史数据。



