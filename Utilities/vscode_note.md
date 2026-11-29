# VSCode Note

## cache

* vscode 中，如何重新选中刚粘贴的内容

    VS Code **原生不支持**在粘贴后自动重新选中刚粘贴的内容。不过，你可以通过以下几种方法实现类似效果。

    ### 方法一：使用扩展（最接近需求）

    安装名为 **Select By** 的扩展。它提供了一个命令 `Paste clipboard and select`，可以在粘贴后保持内容被选中状态。

    安装后，你可以为这个命令绑定一个顺手的快捷键（例如 `Ctrl+K Ctrl+V`），之后用这个快捷键粘贴，刚粘贴的内容就会处于选中状态。

    ### 方法二：手动重新选中（无需安装）

    如果不想安装扩展，可以在粘贴后立即使用 VS Code 自带的选择功能：

    *   **选中当前行**：`Ctrl+L` (Windows/Linux) 或 `Cmd+L` (Mac)。如果粘贴的是单行内容，这会直接选中该行。
    *   **从光标处向上选择**：按住 `Shift` 配合 `↑` 方向键，手动扩展选区。

    ### 为什么不建议等待原生功能

    VS Code 的 GitHub 仓库中确实有用户提出过增加 `editor.selectAfterPaste` 设置的请求，以便在粘贴后自动选中内容。但这目前只是一个功能建议，尚未被采纳或实现。因此，在官方支持之前，借助扩展或手动操作是唯一的办法。

* vscode 插件 Partial Diff

    作者：Ryuichi Inagaki

    使用方法：

    1. 先选择一段文本 A

    2. 然后按 ctrl + shift + p，打开命令面板, 选择 PartialDiff: select text for compare

    3. 再选择一段文件 B

    4. 按 ctrl + shirt + p, 选择 PartialDiff: compare text with previous selection

    另外一种使用方式：

    1. 使用 split 窗口，打开两个文件

    2. 打开命令面板，选择 PartialDif: compare text in visible editors 

* 是否有 vscode 快捷键，可以找到下一个以`##`或`###`开头的行？

    这个可能是在说是否有能识别 markdown 段落布局的 vscode 快捷键，可以快速在段落之间跳转。

    如果是个意思的话，vscode 没有现成的快捷键或功能。只有 ctrl + f 或 f3 的搜索功能。

* 详细讲讲 vscode 里的 Snippet

    VS Code 里的 Snippet（代码片段）本质上是**可复用的代码模板**。当你输入一个短前缀（比如 `for` 或 `log`）时，它能自动展开成一段完整的代码结构，并且通过**占位符**和**变量**让你在展开后快速填充或修改关键部分。

    它的核心价值在于把重复性的样板代码（如循环、组件结构、日志语句）变成几次按键就能完成的操作。

    ### 如何创建与使用

    **创建入口**：打开命令面板（`Ctrl+Shift+P`），输入 **“Configure User Snippets”**（配置用户代码片段），选择是为全局还是特定语言创建片段文件。

    **基本结构**：片段文件是 JSON 格式，每个片段包含三个核心字段：
    ```json
    "片段名称": {
        "prefix": "触发词",
        "body": ["代码第一行", "代码第二行"],
        "description": "在提示列表中显示的描述"
    }
    ```
    其中 `prefix` 是你输入的触发词，`body` 是展开后的代码内容，数组的每个元素代表一行。

    ### 核心语法机制

    这是 Snippet 真正好用的关键，让你在展开代码后能**继续高效编辑**。

    **1. 制表位（Tabstops）与占位符**
    用 `$1`、`$2` 标记光标停留位置。`$1` 是第一个停留点，按 `Tab` 跳到 `$2`，以此类推，`$0` 是最终位置。如果写成 `${1:默认值}`，那么该位置会预填一段文本并选中它，你可以直接改写或按 `Tab` 跳过。

    **关键特性**：同一个编号出现多次时，**编辑其中一处，其他相同编号的位置会同步更新**。这在重命名变量时特别实用。

    **2. 选择项（Choice）**
    如果某个位置只允许固定的几个值，可以用 `${1|选项A,选项B,选项C|}`。展开后 VS Code 会弹出一个下拉菜单让你选，避免手打出错。

    **3. 变量（Variables）**
    用 `$变量名` 自动插入环境信息。最常用的包括：
    *   `$TM_FILENAME`：当前文件名（含扩展名）
    *   `$TM_FILENAME_BASE`：当前文件名（不含扩展名）
    *   `$TM_DIRECTORY`：当前文件所在目录
    *   `$CURRENT_YEAR` / `$CURRENT_MONTH` / `$CURRENT_DATE`：当前日期
    *   `$CLIPBOARD`：剪贴板内容

    **4. 变量转换（Transformations）**
    这是进阶用法，可以對变量值做正则替换或大小写转换。格式为 `${变量名/正则/替换格式/选项}`。例如 `${TM_FILENAME_BASE/^(.*)$/${1:/upcase}/}` 会把文件名转为大写。常用的转换修饰符有 `/upcase`（大写）、`/downcase`（小写）、`/capitalize`（首字母大写）。

    ### 实用示例

    一个 JavaScript 的 `console.log` 片段：
    ```json
    "Console Log": {
        "prefix": "clog",
        "body": "console.log(${1:${TM_SELECTED_TEXT:variable}});$0",
        "description": "打印日志，默认使用选中的文本或 variable"
    }
    ```
    输入 `clog` 展开后，如果之前选中了某个变量名，它会自动填入括号内；如果没有选中，则显示 `variable` 并处于选中状态供你直接改写，按 `Tab` 或 `$0` 定位到行尾继续写代码。

    ### 一个小提醒

    如果你觉得片段提示和普通补全混在一起太乱，可以调整设置 `editor.snippetSuggestions`。设为 `"top"` 让片段排在最前，或设为 `"none"` 完全关闭片段建议。

* 详细讲讲 GitLens

    GitLens 是 Visual Studio Code（VS Code）中下载量最高的 Git 增强扩展，由 GitKraken 维护。它把 Git 的“时间机器”直接嵌入编辑器，让你无需离开代码界面，就能看清每一行代码的来历、浏览仓库历史、管理分支与拉取请求。

    ### 核心功能：代码溯源与历史洞察

    GitLens 最广为人知的能力，是解决“这行代码是谁、为什么、什么时候改的”。

    *   **行内 Blame 与悬停信息**：在代码行末或悬停时，直接显示该行的最后修改作者、提交时间及提交信息。点击这些信息还能进一步查看完整提交详情或打开相关 PR。
    *   **文件与行历史**：在侧边栏的 **File History** 或 **Line History** 视图中，可以追溯当前文件或选中代码行的完整变更记录。你可以切换是否跟随重命名、是否查看所有分支的提交。
    *   **Commit Graph（提交图）**：这是 GitLens 的核心工作台。它以高性能的可视化方式呈现分支、提交、工作区更改和上游状态。你可以搜索、跳转到任意提交，并在图中直接进行对比、变基或处理冲突。

    ### 进阶工作流：从审查到协作

    除了看历史，GitLens 还试图把日常开发协作拉回 IDE 内。

    *   **Launchpad（Pro）**：一个 PR 仪表盘，将需要你处理的拉取请求按状态分组（待审查、被阻塞、需要跟进等），无需频繁切换浏览器。
    *   **Worktrees**：允许你在同一仓库下同时检出多个分支到不同目录，适合一边修 Bug 一边开发新功能，免去频繁 stash 或切换分支的麻烦。
    *   **可视化操作**：提供交互式 Rebase 编辑器，用图形界面完成 squash、调整提交顺序等操作；分支对比功能则能直观看到当前分支与目标分支的差异。

    ### 版本差异：社区版与专业版

    GitLens 分为免费社区版和付费专业版，核心差异在于协作与高级操作能力。

    | 能力 | **GitLens Community（免费）** | **GitLens Pro（付费）** |
    | :--- | :--- | :--- |
    | **代码溯源** | 支持（Blame、悬停、历史导航） | 支持 |
    | **提交图** | 支持基础视图 | 支持高级操作（变基、合并、高级搜索） |
    | **PR 审查** | 不支持 | 支持 **Launchpad** 及多平台集成（GitHub/GitLab/Bitbucket） |
    | **适用人群** | 个人开发者、想了解代码历史的初学者 | 需要高效处理 PR、进行复杂 Git 操作的团队开发者 |

    **建议**：如果你主要用 Git 来溯源和查看历史，免费社区版已经足够强大。若你每天需要处理多个 PR 且希望减少在浏览器与 IDE 间的切换，专业版的 Launchpad 和 Worktrees 能明显提升效率。

    ### 上手建议

    安装后，最直观的用法是：打开任意受 Git 管理的文件，将鼠标悬停在代码行上查看 Blame 信息；或点击侧边栏的 GitLens 图标，从 **Commit Graph** 开始浏览仓库全貌。如果你觉得行末的 Blame 注释干扰阅读，可以在设置中搜索 `gitlens.currentLine.enabled` 将其关闭，仅保留悬停提示。

* 在 windows 中，使用 start menu 打开 vscode 后，并不能直接使用 cygwin 中配置好的 .ssh 相关的配置。后续再使用 cygwin 中`code`或`code .`打开的 vscode，也无法使用 cygwin 中 .ssh 以及 bash 相关的配置。

	必须把 vscode 窗口全部关闭后，再在 cygwin 中使用`code`或`code .`打开 vscode，此时 vscode 才会自动使用 cygwin 中的 .ssh 以及 bash 配置（比如 DISPLAY 环境变量）

* vscode 把标签页往左移：Windows / Linux：Ctrl + Shift + PageUp

    插件 "Move Tab" 或 "Editor Tabs"

* 介绍点常用的vscode 快捷键，比如跳转到下个单词的开头/结尾之类的

    好的！为您整理一份非常实用的 VS Code 快捷键清单，特别包含了您关心的单词导航和其他高效操作。这些快捷键主要在 **Windows/Linux** 下，macOS 用户通常将 `Ctrl` 替换为 `Cmd`，将 `Alt` 替换为 `Option` 即可。

    ---

    ### 🎯 一、光标移动（导航类） - 这是您重点关心的

    这是提高编辑效率的核心，让你摆脱鼠标和方向键。

    | 功能 | 快捷键 | 说明 |
    | :--- | :--- | :--- |
    | **移动到下一个词的开头** | `Ctrl + →` | **最常用** |
    | **移动到上一个词的开头** | `Ctrl + ←` | **最常用** |
    | **移动到行首** | `Home` | |
    | **移动到行尾** | `End` | |
    | **移动到文件开头** | `Ctrl + Home` | |
    | **移动到文件结尾** | `Ctrl + End` | |
    | **移动到匹配的括号** | `Ctrl + Shift + \` | 在 `()`, `{}`, `[]` 之间跳转 |
    | **滚动到下一屏/上一屏** | `Ctrl + PgDown / PgUp` | 浏览长文件神器 |
    | **跳转到某一行** | `Ctrl + G` | 输入行号快速定位 |

    **👉 高级技巧：** 默认没有“移动到词尾”的快捷键，但你可以自己设置：
    1.  按 `Ctrl+K Ctrl+S` 打开键盘快捷方式
    2.  搜索 `cursorWordEndRight`
    3.  给它分配一个快捷键，比如 `Ctrl + Alt + →` (如果系统没占用) 或 `Ctrl + ]`

    ---

    ### ✏️ 二、编辑操作类

    | 功能 | 快捷键 | 说明 |
    | :--- | :--- | :--- |
    | **删除前一个词** | `Ctrl + Backspace` | |
    | **删除后一个词** | `Ctrl + Delete` | |
    | **复制当前行/选中行** | `Alt + Shift + ↑/↓` | 不用先选中，直接操作 |
    | **移动当前行/选中行** | `Alt + ↑/↓` | |
    | **在光标下方插入新行** | `Ctrl + Enter` | 无论光标在行中何处 |
    | **在光标上方插入新行** | `Ctrl + Shift + Enter` | |
    | **代码格式化** | `Alt + Shift + F` | 保持代码整洁 |
    | **向上/向下多光标选择** | `Ctrl + Alt + ↑/↓` | 批量编辑的神器！ |
    | **撤销光标操作** | `Ctrl + U` | 撤销上一个光标移动 |

    ---

    ### 🔍 三、搜索与替换类

    | 功能 | 快捷键 | 说明 |
    | :--- | :--- | :--- |
    | **查找** | `Ctrl + F` | |
    | **替换** | `Ctrl + H` | |
    | **在文件中查找** | `Ctrl + Shift + F` | 全局搜索 |
    | **快速打开文件** | `Ctrl + P` | 输入文件名即可，**强烈推荐** |
    | **跳转到符号（函数/类）** | `Ctrl + Shift + O` | 快速在文件内跳转 |
    | **在整个项目中跳转到符号** | `Ctrl + T` | |

    ---

    ### 📁 四、窗口与管理类

    | 功能 | 快捷键 | 说明 |
    | :--- | :--- | :--- |
    | **新建终端** | `` Ctrl + ` `` | 反引号键 |
    | **切换侧边栏 visibility** | `Ctrl + B` | |
    | **拆分编辑器** | `Ctrl + \` | |
    | **在拆分编辑器间切换** | `Ctrl + 1/2/3` | |
    | **关闭当前编辑器标签** | `Ctrl + W` | |
    | **重新打开关闭的标签** | `Ctrl + Shift + T` | 手滑关错了也不怕 |

    ---

    ### 💡 五、终极神器：命令面板

    | 功能 | 快捷键 | 说明 |
    | :--- | :--- | :--- |
    | **打开命令面板** | `Ctrl + Shift + P` or `F1` | **VS Code 的终极核心** |

    通过命令面板，你可以执行所有操作，比如：
    *   更改主题 (`theme`)
    *   安装扩展 (`ext install`)
    *   重新加载窗口 (`reload`)
    *   切换所有快捷键的显示 (`toggle keyboard shortcuts`)

    ### 学习建议

    1.  **先掌握核心**：先从**导航类** (`Ctrl+←/→`) 和**编辑类** (`Alt+↑/↓`, `Ctrl+Shift+K`) 开始练习。
    2.  **善用命令面板** (`Ctrl+Shift+P`)：记不住快捷键时，来这里找。
    3.  **自定义**：打开键盘快捷方式 (`Ctrl+K Ctrl+S`)，根据你的习惯修改不顺手的地方。

    熟练掌握这些快捷键后，你的编码速度将会大幅提升！

* vscode 是否有快捷键移动到下一个/上一个词

    有的，VS Code 提供了非常完善的单词导航快捷键，而且根据操作系统的不同有所区别。

    ## 基本单词移动（最常用）

    | 操作 | Windows/Linux | macOS |
    | :--- | :--- | :--- |
    | **移动到下一个词的开头** | `Ctrl + →` | `Option + →` |
    | **移动到上一个词的开头** | `Ctrl + ←` | `Option + ←` |
    | **选择到下一个词的开头** | `Ctrl + Shift + →` | `Option + Shift + →` |
    | **选择到上一个词的开头** | `Ctrl + Shift + ←` | `Option + Shift + ←` |

    ## 更精细的单词移动

    | 操作 | Windows/Linux | macOS |
    | :--- | :--- | :--- |
    | **移动到下一个词的结尾** | `Ctrl + Alt + →` | `Option + Ctrl + →` |
    | **移动到上一个词的结尾** | `Ctrl + Alt + ←` | `Option + Ctrl + ←` |
    | **删除前一个词** | `Ctrl + Backspace` | `Option + Delete` |
    | **删除后一个词** | `Ctrl + Delete` | `Option + Fn + Delete` |

    ## 示例说明

    对于文本：`hello world example`

    - 光标在开头，按一次 **`Ctrl + →`** (Win) / **`Option + →`** (Mac)：光标会移动到 `hello` 后的位置
    - 再按一次：光标会移动到 `world` 后的位置  
    - 再按一次：光标会移动到 `example` 后的位置

    ## 自定义设置

    如果你不喜欢默认的行为，可以在 VS Code 设置中修改：

    1. 打开设置 (`Ctrl + ,` / `Cmd + ,`)
    2. 搜索 `editor.wordSeparators`
    3. 可以修改哪些字符被视为单词的分隔符

    ## 小技巧

    - 按住 `Ctrl` (Win/Linux) 或 `Option` (Mac) 的同时多次按方向键，可以快速在单词间跳跃
    - 结合 `Shift` 键可以快速选择文本
    - 这些快捷键在所有编辑区域都有效，包括代码文件、Markdown、纯文本等

    这些快捷键能显著提高你的代码编辑效率，建议多加练习使用！

* vscode 在输入路径字符串后，如何自动提示目录下的文件

    在 VS Code 中，当你在字符串中输入路径时，它会自动提示目录下的文件。如果这个功能没有正常工作，这里有几个解决方案：

    ## 1. 启用路径自动补全

    确保路径智能感知功能已开启：

    ```json
    // settings.json
    {
      "editor.quickSuggestions": {
        "other": true,
        "comments": false,
        "strings": true
      },
      "editor.suggest.snippetsPreventQuickSuggestions": false
    }
    ```

    ## 2. 检查文件类型关联

    某些文件类型可能需要明确设置：

    ```json
    // settings.json
    {
      "files.associations": {
        "*.js": "javascript",
        "*.jsx": "javascriptreact",
        "*.ts": "typescript",
        "*.tsx": "typescriptreact",
        "*.vue": "vue",
        "*.php": "php"
      }
    }
    ```

    ## 3. 安装相关扩展

    安装路径智能感知扩展来增强功能：

    - **Path Intellisense** - 最常用的路径补全扩展
    - **Auto Rename Tag** - 对于 HTML 文件中的路径也有帮助

    ## 4. 配置 Path Intellisense

    如果安装了 Path Intellisense，可以配置：

    ```json
    // settings.json
    {
      "path-intellisense.extensionOnImport": true,
      "path-intellisense.showHiddenFiles": true,
      "path-intellisense.autoSlashAfterDirectory": true
    }
    ```

    ## 5. 工作区设置

    确保你是在正确的工作区中工作：
    - 打开包含项目的文件夹（File > Open Folder）
    - 确保文件已保存（未保存的文件可能无法正确识别路径）

    ## 6. 触发建议的快捷键

    手动触发建议：
    - `Ctrl + Space` (Windows/Linux)
    - `Cmd + Space` (macOS)

    ## 7. 检查排除模式

    确保要访问的目录没有被排除：

    ```json
    // settings.json
    {
      "files.exclude": {
        "**/node_modules": false  // 设为 false 以包含 node_modules
      },
      "search.exclude": {
        "**/node_modules": false
      }
    }
    ```

    ## 常见问题排查

    1. **字符串类型检查**：确保路径在字符串中（单引号或双引号）
    2. **相对路径**：使用 `./` 或 `../` 开头的相对路径
    3. **文件存在性**：确保引用的文件或目录实际存在
    4. **重新加载窗口**：Ctrl+Shift+P → "Developer: Reload Window"

    这些设置应该能恢复 VS Code 的路径自动提示功能。

* vscode 里如何添加自定义 python module 的路径

    1. 使用 `.env` 文件

        ```conf
        PYTHONPATH=../
        ```

        注：

        1. `.env`文件中的`PYTHONPATH`会同时影响 vscode 的静态符号提示和 f5 代码调试

        1. vscode 会默认在当前工作目录里找`.env`文件。如果`.env`文件不在当前工作区目录，那么可以在`launch.json`里使用`"envFile"`指定`.env`文件的位置

        1. `.env`文件不会影响 vscode 的内置 bash。如果需要，必须手动 export `.env`文件中的各个环境变量。不能直接`source .env`。

            同样地，`.env`文件也不能使用 bash 的语法，比如`PYTHONPATH=new_path:${PYTHONPATH}`

    2. 使用 `launch.json` 配置`"env`变量

        ```json
        {
         "version": "0.2.0",
         "configurations": [
           {
             "name": "Python: Current File",
             "type": "python",
             "request": "launch",
             "program": "${file}",
             "console": "integratedTerminal",
             "env": {
               "PYTHONPATH": "${workspaceFolder}/../"
             }
           }
         ]
        }
        ```

    3. 使用 settings.json 配置

        1. 打开设置

            命令面板 → "Preferences: Open Settings (JSON)"
           
        2. 添加工作区设置

           ```json
           {
             "python.envFile": "${workspaceFolder}/.env",
             "python.terminal.executeInFileDir": true
           }
           ```
* vscode 可以使用`Ctrl + Shift + O`打开 Markdown 标题导航

* vscode 调试在 for 循环 / while 循环中的代码时，如何方便地跳出循环？

    似乎没有什么好办法。只能在循环外再设置一个断点。matlab 可以执行到指定行。
* vscode 中如何调试 mpi 启动的程序

    目前最主流且高效的方法是使用 **"Attach"（附加）** 模式，或者利用 VS Code 的 **Microsoft C++ 扩展** 配合特定的 `launch.json` 配置。

    * 方法一：使用 "Attach" 模式（最通用）

        这种方法的核心是：先让 MPI 程序运行起来，然后在 VS Code 中手动或自动地将调试器挂载到正在运行的进程上。

        1. 修改代码（可选但建议）：

            在程序开始处加入一段等待循环，确保你有足够的时间在进程结束前完成挂载。
            
            ```cpp
            int i = 0;
            while (i == 0) {
                sleep(1); // 记得包含 <unistd.h>
            }
            ```

            调试器挂载后，你可以通过调试控制台修改 `i = 1` 来跳出循环。

        2. 配置 `launch.json`：

            创建一个 "C++ (GDB/LLDB) Attach" 配置。

            ```json
            {
                "name": "(gdb) Attach",
                "type": "cppdbg",
                "request": "attach",
                "program": "${workspaceFolder}/your_executable",
                "processId": "${command:pickProcess}",
                "MIMode": "gdb",
                "setupCommands": [
                    {
                        "description": "Enable pretty-printing for gdb",
                        "text": "-enable-pretty-printing",
                        "ignoreFailures": true
                    }
                ]
            }
            ```

        3. **运行并挂载：**

            * 在终端运行：`mpirun -np 4 ./your_executable`
            * 在 VS Code 调试面板选择 "(gdb) Attach" 并点击运行。
            * 在弹出的进程列表中搜索你的程序名，选择对应的 PID 进行调试。

    * 方法二：使用 `tmpi` 或 辅助脚本（自动化方案）

        如果你觉得手动挂载太麻烦，可以使用脚本让每个 MPI 进程都弹出一个调试终端。

        1. 创建调试脚本 `debug_wrapper.sh`：

            ```bash
            #!/bin/bash
            # 使用 gdbserver 启动程序，并在特定端口监听
            # 或者简单地启动一个终端运行 gdb
            xterm -e gdb --args "$@"
            ```

        2. 启动 MPI：

            ```bash
            mpirun -np 4 ./debug_wrapper.sh ./your_executable
            ```

            这将弹出 4 个终端窗口，每个窗口对应一个进程的调试会话。

        注：

        1. 这种方式没试过

    * 方法三：使用 VS Code 的 Multi-target Debugging

        VS Code 支持同时运行多个调试会话。你可以配置一个 `compound`（复合）启动项。

        1. 在 `launch.json` 中定义多个 attach 配置。

        2. 使用 `compounds` 字段将它们组合在一起。

        ```json
        "compounds": [
            {
                "name": "Debug MPI Rank 0 & 1",
                "configurations": ["Attach Rank 0", "Attach Rank 1"]
            }
        ]
        ```

        注意：这仍然需要你手动对应 PID，适合节点数较少（2-4个）的情况。

    **避坑指南**

    * 权限问题: 在 Linux 上，如果无法 Attach，可能需要执行 `echo 0 | sudo tee /proc/sys/kernel/yama/ptrace_scope`。
* vscode 插件：CJK-Word-Break

    它强制将所有 CJK 字符边界识别为词语分隔符。
* vscode 中分组管理断点的插件

    有的，因为原生功能的缺失，社区确实开发了一些插件来专门解决“断点分组/多场景管理”的问题。

    最推荐的插件是 **Breakpoints Manager**，它可以完美实现你想要的“按组开启/禁用”效果。

    ---

    ### 推荐方案：Breakpoints Manager

    * **插件名**：Breakpoints Manager
    * **发布者**：Loukas Kotas
    * **核心功能**：它允许你将当前的断点保存为一个“Collection”（即断点组）。你可以随时在不同的 Collection 之间切换，或者一键加载/卸载某一组断点。

    #### 如何使用它实现分组管理？

    1. **安装插件**：在 VS Code 插件市场搜索 `Breakpoints Manager` 并安装。
    2. **打好断点**：先在代码中打好你属于“A组”的所有断点。
    3. **保存为组**：
    * 打开命令面板 (`Ctrl+Shift+P` / `Cmd+Shift+P`)。
    * 输入 `Breakpoints Manager: Save Current Breakpoints`。
    * 给这个组起个名字（例如 "Login Logic"）。


    4. **切换/恢复**：
    * 当你需要用这组断点时，运行命令 `Breakpoints Manager: Load Breakpoints`，选择 "Login Logic"。
    * 插件会自动帮你把之前保存的断点全部打上（同时可能会清除当前未保存的断点，视配置而定，建议先看下插件设置）。



    ---

    ### 备选方案：Breakpoint Bookmarks

    * **插件名**：Breakpoint Bookmarks
    * **发布者**：Omar Dulaimi
    * **特点**：这个插件更侧重于“书签”式的管理。它允许你为不同的调试任务（Task）创建断点清单。
    * **适用场景**：如果你不仅想分组，还想给每个断点加备注，或者在不同分支间同步断点，这个插件也很好用。

    ### 总结建议

    * 如果你想要**最纯粹的“分组开关”**（就像 Photoshop 的图层组一样），请使用 **Breakpoints Manager**。它的逻辑就是“保存当前所有断点为一个快照”，需要时一键恢复。
    * 原生 VS Code 目前依然依赖“文件”分组，如果不想装插件，只能通过文件名手动管理。

    **您可以先试一下 `Breakpoints Manager`，看看它的“保存/加载”模式是否符合您的操作习惯？**

* Breakpoints Manager 小 pannel 中的勾选框是干嘛用的？

    你说的 **Breakpoints Manager** 插件小面板中的勾选框（Checkbox）作用非常关键，它是实现“**按组启用/禁用**”的核心功能。

    ### 勾选框的作用：**激活 (Activate) 断点集合**

    这个勾选框（位于每个断点集合 Collection 名称的旁边）用于控制该组断点是否**被加载并激活**到 VS Code 的原生断点列表中。

    | 状态 | 含义 | 效果 |
    | --- | --- | --- |
    | **已勾选** | **激活 (Activated)** | 该 Collection 中保存的所有断点都会被 **加载** 到 VS Code 调试面板（`Ctrl+Shift+D`）并处于 **启用状态**（红色实心圆）。调试器运行时会暂停在这些断点上。 |
    | **未勾选** | **未激活 (Deactivated)** | 该 Collection 中的断点会从 VS Code 的调试面板中 **移除/卸载**。调试器运行时将忽略这些断点。 |

    ### 工作流程示例

    假设你有 A 组和 B 组断点：

    1. 你正在调试“登录”逻辑（**A 组**）。你**勾选 A 组**，**取消勾选 B 组**。
    * 效果：只有 A 组的断点在代码中生效，B 组的断点被隐藏/卸载。


    2. 现在你需要调试“支付”逻辑（**B 组**）。你**取消勾选 A 组**，然后**勾选 B 组**。
    * 效果：A 组的断点被卸载，B 组的断点被加载并生效。



    #### **关键点：**

    * **多选**：你可以同时勾选多个 Collection。如果多个 Collection 包含相同的断点（同一行代码），则该断点只会显示一次。
    * **非同步**：这个勾选框**不等于** VS Code 原生调试面板中的断点开关。它控制的是整个集合的**加载/卸载**。如果一个 Collection 已被激活（已勾选），你依然可以在原生调试面板中**手动禁用**其中的某个断点（变成空心圆）。

    简而言之，小面板的勾选框就是你管理不同**调试场景**的开关。

    **这个解释是否能帮您理解 Breakpoints Manager 的核心工作方式？**


* 但是我看到勾选似乎没有用，必须执行 set active breakpoints collection 才能激活断点组

    这是一个很好的问题，它涉及到 **Breakpoints Manager** 插件的**两种核心操作模式**，以及用户在设置中可能存在的默认配置差异。

    你的观察是正确的：**在默认情况下，仅仅勾选（Checkbox）可能不会立即激活断点组，你仍然需要执行命令来加载它。**

    ---

    ### 核心区别：勾选 vs. 加载命令

    * **勾选框 (Checkbox) 的作用**：
    * **语义**：标记这个 Collection 为 **“活动/目标”** 集合。
    * **实际操作**：它主要是为了**同步插件状态**，并为需要一个目标集合的命令（例如“将当前断点保存到活动集合”）提供目标。
    * **默认配置**：**默认情况下，它本身不触发断点加载。**


    * **`Set Active Breakpoints Collection` 命令的作用**：
    * **语义**：**执行**加载操作。
    * **实际操作**：强制插件读取该 Collection 中的所有断点数据，并**立即**将它们添加到 VS Code 的原生调试断点列表中。



    ### 如何让勾选框实现“即时加载”？ (通过设置修改)

    如果你希望实现更直观的交互：**点击勾选框就立即激活断点**，你可以修改插件的设置。

    1. 打开 VS Code 设置 (`Ctrl + ,` / `Cmd + ,`)。
    2. 搜索设置 `breakpoints manager`。
    3. 找到名为 **`Breakpoints Manager: Load On Check`** 或类似名称的设置项（该设置名称可能随插件版本略有不同）。
    4. 将该设置项**启用 (Enable)** 或 **勾选**。

    启用这个设置后，插件的行为就会变成你期望的模式：**当你勾选一个 Collection 时，它会立即执行加载操作，从而激活断点。**

    ### 总结两种操作模式

    | 模式 | 配置 | 激活方式 | 适用于场景 |
    | --- | --- | --- | --- |
    | **模式一 (默认)** | `Load On Check`: **关闭** | 1. 勾选 Collection (标记为目标)；2. 执行 `Set Active ...` 命令 (加载)。 | 适用于需要先标记目标，再统一执行操作的场景。 |
    | **模式二 (优化)** | `Load On Check`: **开启** | 1. **直接勾选 Collection**；2. 断点立即被加载。 | 适用于需要快速切换不同断点组的场景，更直观。 |

    **我建议您检查并启用 `Load On Check` 设置，这样可以获得更便捷的操作体验。**
* vscode 里的 jupyter 插件有哪些常用功能，如何使用？

    > **Jupyter Keymap** 和 **Jupyter Cell Tags**（辅助操作）

    > 打开命令面板 -> `Ctrl + Shift + X`

    **主要功能与使用方法**

    1. 在 `.ipynb` 文件中使用交互式 Notebook

        * 打开 / 创建 Notebook

            * 打开 `.ipynb` 文件会自动进入交互式界面

            * 或者命令面板创建一个新 Notebook：

              ```
              Jupyter: Create New Blank Notebook
              ```

        * 单元格操作

            * 每个代码块就是一个 **cell**。
            * `Shift + Enter`：运行当前 cell 并跳到下一个。
            * `Ctrl + Enter`：运行当前 cell。
            * `Alt + Enter`：运行当前 cell 并插入一个新的 cell。

        * 可视化输出

            * 支持 matplotlib / seaborn / plotly 等图表直接显示在 cell 输出下方。

            * 也支持 HTML、Markdown、图片、DataFrame 表格的可视化显示。

        * 修改内核 (Kernel)

            点击右上角**Select Kernel** -> 可选择当前 Python 解释器、conda 环境或远程 Jupyter 服务器。

    2. 在 `.py` 文件中使用 Jupyter 功能

        即使不是 Notebook 文件，也能用“cell”运行：

        * 定义 Cell 区域

            在 `.py` 文件中插入：

            ```python
            # %%
            print("Hello Jupyter in VS Code!")
            ```

            然后在代码左侧会出现一个「▶ Run Cell」按钮。
            点击即可像在 Notebook 中那样运行代码。

        * 快捷键

            * `Shift + Enter`：运行当前 cell。
            * `Ctrl + Alt + Enter`：运行整个文件。
            * `Ctrl + Shift + P` → “Run Current File in Interactive Window” 也可以。

        * 输出窗口

            输出会出现在右侧或下方的 “**Interactive Window**”，支持图形显示、变量查看等。

    3. 变量查看与数据探索

        点击右上角 “**Variables**” 图标，可以看到类似于 Spyder / JupyterLab 的变量浏览器：

        * 显示当前会话中的变量名称、类型、值、维度。
        * 双击 DataFrame 可以在「Data Viewer」中打开表格样式的交互式视图。
        * 支持过滤、排序、查看统计信息。

    4. 断点调试（高级功能）

        VS Code 的 Jupyter 支持 **Notebook 级别调试**：

        1. 点击左侧行号设置断点。
        2. 运行 Notebook 或 cell。
        3. 使用调试图标（🐞）或命令 “**Debug Cell**”。
        4. 支持：

           * 变量查看
           * 单步执行
           * 调用栈与控制流查看

        注意：某些版本中需要 Python ≥ 3.7，并启用 `ipykernel` ≥ 6 才能使用调试。

    5. 连接远程 Jupyter 服务器

        可直接连接远程 notebook 服务（如在服务器上跑的 Jupyter Lab）。

        操作方式：

        1. 打开命令面板：`Ctrl + Shift + P`

        2. 选择：

           ```
           Jupyter: Specify Jupyter Server for Connections
           ```

        3. 输入远程 URL，如：

           ```
           http://192.168.1.10:8888/?token=abcd...
           ```

        4. 连接成功后，VS Code 就能在本地执行远程服务器上的计算。

    6. 导出 Notebook

        在右上角菜单中：

        ```
        Export As → Python Script / HTML / PDF
        ```

        或者使用命令面板：

        ```
        Jupyter: Export Current Notebook As
        ```

    7. 交互式绘图与小部件支持

        支持 Jupyter Widgets（如 `ipywidgets`）：

        ```python
        from ipywidgets import interact

        @interact(x=(0, 10))
        def f(x):
            return x ** 2
        ```

        会在 VS Code 中显示滑块交互界面。

    三、常用快捷键汇总

    | 操作                  | 快捷键                                  |
    | ------------------- | ------------------------------------ |
    | 运行当前 cell           | `Shift + Enter`                      |
    | 运行当前 cell 并插入新 cell | `Alt + Enter`                        |
    | 运行全部 cell           | `Ctrl + Alt + Enter`                 |
    | 添加 cell（上/下）        | `A / B`（命令模式）                        |
    | 删除 cell             | `D, D`（连续两次）                         |
    | 选择内核                | `Ctrl + Shift + P` → “Select Kernel” |
    | 打开变量查看器             | “Variables” 面板                       |

    四、实用技巧

    * 在 `.py` 文件中使用 `# %%` 能保持版本控制友好性（比 `.ipynb` 更方便 diff）。
    * 可以配置 `"interactiveWindow.textEditor.executeSelection"` 快捷键来快速执行选中代码。
    * 运行大文件时可启用 `"Jupyter: Enable Scrolling for Cell Outputs"` 避免输出过长。

    ---

    是否希望我接着帮你写一份「**Jupyter 插件快速上手指南**」（带图示 + 示例代码 + 常用命令表）？
    那样可以直接保存成 Markdown 给你放在项目根目录里，方便随时查阅。

* vscode 中 debug 启动 python 后的环境变量的自动配置

    Ctrl + `,` 打开 setting，搜索 python，有下面几个配置：

    * `Python: Env File`
    
    * `Python › Terminal: Activate Environment`
    
    * `Python › Terminal: Activate Env In Current Terminal`

    可以看到`Activate Environment`前是打勾的，所以只要把`.env`配置好，按 F5 调试时就会自动加载。加载是临时的，退出 debug 模式后不会影响当前 bash 中的环境变量。

* Compare with Merge Base

    含义：对比共同祖先（最常用于 Pull Request 场景）。

    这相当于执行：

    `git diff $(git merge-base HEAD <target_commit>) HEAD`

    逻辑： 它会先找到当前分支和目标 Commit 在历史轴上最后一次“交汇”的那个点（即 Merge Base，共同祖先）。然后，它只显示从那个祖先点之后，你当前分支所做的修改。

    适用场景： 
    
    * 代码评审 (Code Review)：你想看看自己在当前特性分支上到底改了什么，而不希望看到目标分支（如 main）这段时间里别人提交的新代码。

        如果直接比对，你会看到别人在 main 上的修改；如果用 Merge Base，你只会看到你自己新增的改动。


* vscode 中的 python launch.json 如何像 c/c++ 那样设置 environment 环境变量

    在 VSCode 的 `launch.json` 中为 Python 设置环境变量有多种方式，类似于 C/C++ 的配置：

    **方法1：使用 `env` 属性（最常用）**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 当前文件",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "env": {
                    "DATABASE_URL": "postgresql://localhost/mydb",
                    "API_KEY": "your-api-key-here",
                    "DEBUG": "true",
                    "PYTHONPATH": "${workspaceFolder}:${env:PYTHONPATH}",
                    "MY_CUSTOM_VAR": "custom_value"
                }
            }
        ]
    }
    ```

    **方法2：使用 `envFile` 属性（从文件加载）**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 使用 .env 文件",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "envFile": "${workspaceFolder}/.env"
            }
        ]
    }
    ```

    **.env 文件内容：**

    ```bash
    # .env 文件
    DATABASE_URL=postgresql://localhost/mydb
    API_KEY=your-api-key-here
    DEBUG=true
    MY_CUSTOM_VAR=custom_value
    # 支持注释
    PORT=5000
    ```

    **方法3：组合使用 env 和 envFile**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 组合配置",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "envFile": "${workspaceFolder}/.env",
                "env": {
                    "DEBUG": "false",  // 会覆盖 .env 文件中的 DEBUG
                    "PORT": "8080",    // 会覆盖 .env 文件中的 PORT
                    "TEMP_VAR": "临时变量"  // 额外的变量
                }
            }
        ]
    }
    ```

    **方法4：不同环境的配置示例**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 开发环境",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "env": {
                    "ENVIRONMENT": "development",
                    "DEBUG": "true",
                    "DATABASE_URL": "sqlite:///dev.db",
                    "LOG_LEVEL": "DEBUG"
                }
            },
            {
                "name": "Python: 测试环境",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "env": {
                    "ENVIRONMENT": "testing",
                    "DEBUG": "false",
                    "DATABASE_URL": "postgresql://test:test@localhost/test_db",
                    "LOG_LEVEL": "INFO"
                }
            },
            {
                "name": "Python: 生产环境模拟",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "env": {
                    "ENVIRONMENT": "production",
                    "DEBUG": "false",
                    "DATABASE_URL": "postgresql://prod:prod@prod_db/prod_db",
                    "LOG_LEVEL": "WARNING",
                    "SECRET_KEY": "${env:SECRET_KEY}"  // 从系统环境变量读取
                }
            }
        ]
    }
    ```

    **方法5：使用系统环境变量**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 使用系统环境变量",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "env": {
                    "PATH": "${env:PATH}",  // 保留系统 PATH
                    "PYTHONPATH": "${workspaceFolder}:${env:PYTHONPATH}",
                    "HOME": "${env:HOME}",  // 保留系统 HOME
                    "USERNAME": "${env:USERNAME}",  // 保留系统用户名
                    "MY_APP_SECRET": "${env:SECRET_KEY}"  // 从系统环境变量读取
                }
            }
        ]
    }
    ```

    **方法6：使用 Python 脚本动态生成配置**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 动态环境变量",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "env": {
                    "CURRENT_TIME": "${command:python.createEnv}"  // 使用命令
                }
            }
        ]
    }
    ```

    **实用示例：Flask/Django 项目**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: Flask",
                "type": "python",
                "request": "launch",
                "module": "flask",
                "env": {
                    "FLASK_APP": "app.py",
                    "FLASK_ENV": "development",
                    "FLASK_DEBUG": "1",
                    "DATABASE_URL": "postgresql://localhost/flask_db",
                    "SECRET_KEY": "dev-secret-key-123",
                    "MAIL_SERVER": "localhost",
                    "MAIL_PORT": "1025"
                },
                "args": [
                    "run",
                    "--no-debugger",
                    "--no-reload"
                ],
                "jinja": true
            },
            {
                "name": "Python: Django",
                "type": "python",
                "request": "launch",
                "program": "${workspaceFolder}/manage.py",
                "args": [
                    "runserver"
                ],
                "env": {
                    "DJANGO_SETTINGS_MODULE": "myproject.settings.development",
                    "DATABASE_URL": "postgresql://localhost/django_db",
                    "DEBUG": "true",
                    "EMAIL_HOST": "localhost",
                    "EMAIL_PORT": "1025"
                }
            }
        ]
    }
    ```

    **方法7：使用不同的配置文件**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 本地开发",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "envFile": "${workspaceFolder}/.env.local"
            },
            {
                "name": "Python: Docker 开发",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "envFile": "${workspaceFolder}/.env.docker"
            },
            {
                "name": "Python: CI 测试",
                "type": "python",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "envFile": "${workspaceFolder}/.env.ci"
            }
        ]
    }
    ```

    **注意事项**

    1. **环境变量优先级**：`env` 中的设置会覆盖 `envFile` 中的同名变量
    2. **变量替换**：可以使用 `${workspaceFolder}`、`${env:VAR_NAME}` 等变量
    3. **敏感信息**：不要将密码等敏感信息直接写在 `launch.json` 中，建议使用 `.env` 文件并添加到 `.gitignore`
    4. **跨平台兼容**：环境变量名在 Windows 和 Linux/macOS 上可能略有不同

    **完整的 launch.json 示例**

    ```json
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python: 调试模式",
                "type": "python",
                "request": "launch",
                "program": "${workspaceFolder}/main.py",
                "console": "integratedTerminal",
                "justMyCode": true,
                "envFile": "${workspaceFolder}/.env",
                "env": {
                    "PYTHONPATH": "${workspaceFolder}:${env:PYTHONPATH}",
                    "PYTHONUNBUFFERED": "1",
                    "DEBUG_MODE": "true",
                    "LOG_FILE": "${workspaceFolder}/logs/debug.log"
                },
                "args": ["--port", "5000"],
                "cwd": "${workspaceFolder}"
            }
        ]
    }
    ```

    这样配置后，你就可以像在 C/C++ 中一样方便地管理和使用环境变量了。

* vscode 的 add folder to workspace 是怎么用的？

    好的，我们来详细讲解一下 VS Code 中 “Add Folder to Workspace” 的功能和用法。

    核心概念：文件夹 vs. 工作区

    首先要理解两个基本概念：

    * 文件夹：就是你电脑上的一个普通文件夹。在 VS Code 中，你可以直接打开一个文件夹，这时这个文件夹就是你的“工作上下文”。

    * 工作区：是一个虚拟的概念，它可以包含多个不相关的文件夹。你可以把它想象成一个“项目集合”或“工作空间”，让你能同时处理多个不同位置的文件夹。

    “Add Folder to Workspace” 的作用，正是将一个新的文件夹加入到你当前这个虚拟的“工作区”中。

    **如何使用 “Add Folder to Workplace”**

    有两种主要的方法，都非常简单。

    方法一：通过菜单栏

    这是最标准的方法。

    * 确保你已经打开了一个文件夹或工作区。如果还没打开，可以先随便打开一个文件夹。

    * 点击左上角的菜单栏：

        文件(File) -> 将文件夹添加到工作区...(Add Folder to Workspace...)

    * 此时会弹出一个文件浏览器窗口，让你选择想要添加的另一个文件夹。选中后点击 “添加”。

    方法二：通过命令面板

    * 使用快捷键 Ctrl+Shift+P (Windows/Linux) 或 Cmd+Shift+P (Mac) 打开命令面板。

    * 输入 add folder to workspace，然后从下拉列表中选择这个命令。

    * 接下来的步骤和方法一相同，选择你想要添加的文件夹即可。

    **使用场景和示例**

    这个功能在什么情况下特别有用呢？

    场景一：全栈开发

    你有一个前端项目在 D:\projects\my-app-frontend，后端项目在 D:\projects\my-app-backend。你可以：

    * 先打开 my-app-frontend 文件夹。

    * 然后使用 “Add Folder to Workspace”，把 my-app-backend 文件夹也加进来。

    * 现在，你可以在同一个 VS Code 窗口里，同时管理前端和后端的代码，方便地在两个项目间切换文件，并且可以使用一个统一的终端。

    场景二：多库开发

    你正在开发一个主项目，但它依赖了另一个你也在本地修改的库。你可以把主项目和这个库的文件夹都加到同一个工作区，方便联调测试。

    场景三：临时参考多个项目

    你需要同时参考 A、B、C 三个不相关的项目文档或代码，把它们加入同一个工作区，就不用开三个 VS Code 窗口了。

    **工作区的保存和管理**

    保存工作区

    当你添加了多个文件夹后，这个“工作区”的状态是临时的。关闭 VS Code 再打开，它可能就恢复成只打开一个文件夹了。为了永久保存这个多文件夹的布局，你需要将它保存为一个 .code-workspace 文件。

    * 点击 文件(File) -> 将工作区另存为...(Save Workspace As...)

    * 为你工作区文件起一个名字，例如 MyFullStackProject.code-workspace，并选择保存位置。

    以后，你只需要双击这个 .code-workspace 文件，或者通过 文件 -> 打开工作区 来打开它，就能一键恢复所有文件夹的布局和设置。

    管理工作区中的文件夹

    * 移除文件夹：在资源管理器侧边栏中，对想要移除的文件夹右键单击，选择 “从工作区中移除文件夹”。

    * 重排文件夹：直接在资源管理器中拖拽文件夹，可以改变它们的上下顺序。

    总结

    | 功能 | 作用 | 适用场景 |
    | - | - | - |
    | 打开文件夹 | 在 VS Code 中单独打开一个文件夹。 | 处理单个、独立的项目。 |
    | 添加文件夹到工作区 | 在当前窗口中，额外加入另一个文件夹，形成多根目录。 | 处理多个相关联或需要同时参考的项目，如全栈项目、主项目与依赖库等。 |
    | 保存工作区 | 将当前的多文件夹布局保存为一个 .code-workspace 文件。 | 希望下次能快速恢复当前的工作环境。 |

    简单来说，当你需要同时处理多个不同位置的文件夹时，“Add Folder to Workspace” 就是你需要的功能。

* vscode 中，debug console 似乎需要 -exec 才能执行 gdb 的命令，那么如果不输入 -exec，用户可以执行哪些命令？

    好的，这是一个非常好的问题，它触及了 VSCode 调试控制台的核心工作方式。

    简单来说，当你在 VSCode 的 Debug Console 中不使用 -exec 前缀时，你执行的是 VSCode 自己的调试器控制台命令，或者说是 “调试器适配器协议” 层面的命令。这些命令由 VSCode 的调试扩展（如 C/C++ 扩展）解析和执行，而不是直接传递给底层的 GDB。

    **可以直接执行的命令（无需 -exec）**

    这些命令通常用于控制调试流程、查看程序状态和管理变量。

    * 控制程序执行

        * continue / c

        * next / n

        * step / s

        * stepIn / si (在某些配置中)

        * stepOut / so (在某些配置中)

        * pause

        * restart

        * stop

    * 断点管理

        * break / b [文件名：行号] 或 [函数名] - 设置断点

            * 例如：b main.cpp:15 或 b MyClass::myFunction

        * breakpoints / bp - 列出所有断点

        * clear - 清除所有断点

        * clear [断点位置] - 清除特定断点

    * 查看变量和表达式

        * 这是最常用的功能：你可以直接输入任何有效的变量名或表达式。

            * 例如，如果有一个变量 myVar，直接输入 myVar 并按回车，VSCode 会显示它的值。

            * 例如，输入 array[5] 会显示数组第六个元素。

            * 例如，输入 str.length() 会调用该对象的成员函数并显示结果。

            * 例如，输入 a + b * c 会计算这个表达式。

        * watch - 添加监视表达式（通常通过 UI 完成，但命令也可用）。

        * unwatch - 移除监视。

    * 调用函数

        * 你可以直接调用程序中的函数。

            * 例如：myFunction(42)

            * 例如：someObject.toString()

        * 警告：调用函数可能会产生副作用（修改全局状态、释放内存等），从而改变程序的行为，请谨慎使用。

    * 堆栈和线程

        * backtrace / bt - 显示调用堆栈。

        * up - 在调用堆栈中上移一帧。

        * down - 在调用堆栈中下移一帧。

        * threads - 列出所有线程。

    * 其他实用命令

        * load [二进制文件路径] - 加载一个新的可执行文件进行调试。

        * disconnect - 断开调试器。

        * help - 显示可用命令的帮助信息。

    **必须使用 -exec 的命令**

    任何以 -exec 为前缀的命令都会将其后的所有内容直接传递给底层的 GDB。

    你需要使用 -exec 来执行所有原生的 GDB 命令，例如：

    * GDB 特有的断点命令：

        * -exec watch myVar (设置观察点)

        * -exec rbreak (通过正则表达式设置断点)

    * 寄存器操作：

        * -exec info registers

        * -exec p $rax

    * 内存查看：

        * -exec x/10xw 0x7fffffffe320

    * 信号处理：

        * -exec handle SIGUSR1 nostop

    * 线程锁定：

        * -exec set scheduler-locking on

    * 修改内存：

        * -exec set var myVar = 10

    * 任何 GDB 特有的设置和信息命令：

        * -exec set follow-fork-mode child

        * -exec info threads

    总结与类比

    你可以这样理解：

    | 场景 | 命令执行者 | 命令示例 | 用途 |
    | - | - | - | - |
    | 不加 -exec | VSCode 调试扩展 | myVar, next, b main:10 | 高级、通用、跨语言的调试操作，侧重于源码和变量。 |
    | 加 -exec | 底层 GDB | -exec info registers, -exec x/gx 0xaddr | 底层、特定于 GDB 和系统的操作，侧重于寄存器、内存和进程控制。 |

    最佳实践建议：

    * 对于日常调试（单步执行、查看变量、管理源码级断点），优先使用不加 -exec 的命令。它们更安全，与 VSCode 的 UI（如变量窗口、调用堆栈窗口）集成得更好。

    * 只有当你需要 GDB 的底层强大功能，而 VSCode 的高级命令无法满足需求时，才使用 -exec。

* vscode 中如何调试 mpi 启动的程序

    在 VSCode 中调试 MPI 程序需要进行一些配置。以下是几种主要方法：

    方法一：使用 VSCode 的 Launch 配置（推荐）

    1. 安装必要扩展

        * C/C++ 扩展

        * MPI 相关扩展（可选）

    2. 创建 launch.json 配置

        ```json
        {
            "version": "0.2.0",
            "configurations": [
                {
                    "name": "MPI Debug",
                    "type": "cppdbg",
                    "request": "launch",
                    "program": "${workspaceFolder}/your_program",
                    "args": [],
                    "stopAtEntry": false,
                    "cwd": "${workspaceFolder}",
                    "environment": [],
                    "externalConsole": false,
                    "MIMode": "gdb",
                    "setupCommands": [
                        {
                            "description": "为 gdb 启用整齐打印",
                            "text": "-enable-pretty-printing",
                            "ignoreFailures": true
                        }
                    ],
                    "miDebuggerPath": "gdb",
                    "miDebuggerArgs": "",
                    "preLaunchTask": "build-mpi"
                }
            ]
        }
        ```

    3. 创建 tasks.json 构建任务

        ```json
        {
            "version": "2.0.0",
            "tasks": [
                {
                    "label": "build-mpi",
                    "type": "shell",
                    "command": "mpic++",
                    "args": [
                        "-g",
                        "-o",
                        "your_program",
                        "your_source.cpp"
                    ],
                    "group": {
                        "kind": "build",
                        "isDefault": true
                    }
                }
            ]
        }
        ```

    方法二：使用 OpenMPI 的调试支持

    1. 通过终端启动调试

        ```bash
        mpirun -np 4 xterm -e gdb -ex run --args ./your_program
        ```

    2. 或者在 VSCode 中使用组合任务

        ```json
        {
            "version": "2.0.0",
            "tasks": [
                {
                    "label": "debug-mpi",
                    "type": "shell",
                    "command": "mpirun",
                    "args": [
                        "-np",
                        "4",
                        "xterm",
                        "-e",
                        "gdb",
                        "-ex",
                        "run",
                        "--args",
                        "${workspaceFolder}/your_program"
                    ],
                    "problemMatcher": []
                }
            ]
        }
        ```

    方法三：使用 Microsoft MPI（Windows）

    1. 安装 Microsoft MPI

        * 下载并安装 Microsoft MPI

        * 安装 Windows SDK（包含调试器）

    2. 配置 launch.json

        ```json
        {
            "name": "Debug MPI",
            "type": "cppvsdbg",
            "request": "launch",
            "program": "mpiexec.exe",
            "args": [
                "-n",
                "4",
                "${workspaceFolder}/your_program.exe"
            ],
            "stopAtEntry": false,
            "cwd": "${workspaceFolder}",
            "environment": [],
            "console": "integratedTerminal"
        }
        ```

    方法四：使用调试服务器（高级）

    1. 修改程序添加调试等待

        ```c
        #include <mpi.h>
        #include <unistd.h>

        int main(int argc, char** argv) {
            MPI_Init(&argc, &argv);
            
            int rank;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            
            // 等待附加调试器
            if (rank == 0) {
                printf("Process 0 waiting for debugger attach (pid=%d)\n", getpid());
                volatile int i = 0;
                while (i == 0) { sleep(1); }  // 等待时在此处设置断点
            }
            MPI_Barrier(MPI_COMM_WORLD);
            
            // 你的代码...
            
            MPI_Finalize();
            return 0;
        }
        ```

    2. 启动 MPI 程序

        ```bash
        mpirun -np 4 ./your_program
        ```

    3. 在 VSCode 中附加到进程

        * 使用 "request": "attach" 配置

        * 附加到相应的进程 ID

    调试技巧

    1. 条件断点

        * 根据进程号设置条件断点

            ```c
            if (rank == 1) {
                // 这里设置断点
            }
            ```

    2. 使用并行调试器（可选）

        * 安装 TotalView 或 DDT

        * 配置为外部调试器

    3. 日志输出调试

        ```c
        #ifdef DEBUG
            printf("[Rank %d] Debug info\n", rank);
        #endif
        ```

    常见问题解决

    * 权限问题：Linux 系统可能需要设置 ptrace 权限

    * 端口冲突：多进程调试可能涉及端口设置

    * 同步问题：调试时注意 MPI 调用的同步特性

    选择最适合你环境的方法进行配置。对于大多数情况，方法一配合条件断点是最实用的选择。

* vscode 的设置中，如何只显示已修改的

    在 VS Code 中，可以通过以下几种方式只显示已修改的设置：

    方法一：使用设置编辑器

    * 打开设置（Ctrl+, 或 Cmd+,）

    * 在搜索框中输入 @modified

    * 这样只会显示你已经修改过的设置项

    方法二：使用配置文件

    * 打开用户设置文件：

        * 命令面板（Ctrl+Shift+P 或 Cmd+Shift+P）

        * 输入 "Preferences: Open Settings (JSON)"

    * 这会直接打开 settings.json 文件，里面只包含你自定义的设置

    方法三：设置界面筛选

    在设置界面顶部，点击右上角的“更多操作”（⋯ 图标），然后选择：

    * 显示修改的设置：只显示已更改的设置

    * 重置设置：可以查看所有已修改的设置

    方法四：使用命令面板

    * 打开命令面板

    * 搜索并执行 "Preferences: Open User Settings"

    * 默认就会显示所有用户自定义设置

    方法五：查看设置差异

    * 打开命令面板

    * 输入 "Preferences: Open Default Settings (JSON)"

    * 这会在一个编辑器中显示默认设置，另一个编辑器中显示你的自定义设置，便于对比

    小贴士

    * 设置标识：已修改的设置前面会有一个蓝色的竖线标记

    * 搜索语法：

        * @modified - 已修改的设置

        * @tag:usesOnlineService - 按标签筛选

        * window.title - 搜索特定设置

    最常用的方法是直接在设置搜索框输入 @modified，这样最简单快捷！

* git log --all 是什么意思？

    git log --all 是一个 Git 命令，用于显示所有分支的提交历史，而不仅仅是当前分支。

    主要功能：

    * 显示所有分支的提交 - 包括本地分支和远程跟踪分支

    * 展示完整的项目历史 - 而不仅仅是当前分支的线性历史

    使用场景：

    对比没有 --all 的情况：

    ```bash
    # 只显示当前分支的提交历史
    git log

    # 显示所有分支的提交历史
    git log --all
    ```

    常用组合：

    ```bash
    # 以图形化方式显示所有分支历史
    git log --all --oneline --graph

    # 显示所有分支的历史，包含统计信息
    git log --all --stat

    # 查看所有分支中某个文件的修改历史
    git log --all -- path/to/file
    ```

    示例输出：

    ```text
    *   a1b2c3d (main) Merge branch 'feature/login'
    |\  
    | * e4f5g6h (feature/login) Add login validation
    | * i7j8k9l Add login form
    |/  
    * m1n2o3p Initial commit
    ```

    与其他选项的对比：

    | 命令 | 作用 |
    | - | - |
    | git log | 仅当前分支的历史 |
    | git log --all | 所有分支的历史 |
    | git log --branches | 所有本地分支的历史 |
    | git log --remotes | 所有远程分支的历史 |

    简单来说，git log --all 让你看到项目的完整历史画卷，而不仅仅是当前所在分支的局部视图。这在查看合并历史、理解分支结构时特别有用。

* 简述 git log --decorate 的作用

    git log --decorate 的作用是在提交历史中显示引用信息，让分支、标签等指针更直观地展示。

    主要作用：

    1. 显示引用位置

        * 在每个提交旁显示它所在的分支、标签

        * 用不同颜色区分不同类型的引用

    2. 查看分支拓扑关系

        * 清楚看到哪些提交属于哪个分支

        * 了解分支的合并点和起点

    示例对比：

    没有 --decorate：

    ```text
    commit abc123
    Author: user
    Date:   ...
        Add feature
    ```

    使用 --decorate：

    ```text
    commit abc123 (HEAD -> main, origin/main, tag: v1.0)
    Author: user
    Date:   ...
        Add feature
    ```

    常用组合：

    ```bash
    # 基础用法
    git log --decorate

    # 简洁的单行显示 + 图形化 + 引用
    git log --oneline --graph --decorate

    # 所有分支的引用信息
    git log --all --decorate
    ```

    显示的内容：

    * HEAD - 当前检出的位置

    * 分支名 - 本地分支（如 main, feature/login）

    * 远程分支 - 远程跟踪分支（如 origin/main）

    * 标签 - 版本标签（如 tag: v1.0）

    现代 Git 的默认行为：

    在较新的 Git 版本中（2.13+），--decorate 通常是默认启用的，可以通过以下配置查看：

    ```bash
    git config --get log.decorate  # 查看当前设置
    ```

    如果想永久启用，可以设置：

    ```bash
    git config --global log.decorate auto
    ```

    实际价值：

    通过 --decorate，你可以一目了然地：

    * 知道当前在哪个分支（HEAD 指向）

    * 看到哪些提交已经推送到了远程

    * 识别重要的版本标签

    * 理解分支的合并和分离状态

    这个选项让 Git 历史不再是冷冰冰的提交哈希列表，而是变成了一个有上下文、有位置信息的项目演化地图。

* vscode github copilot插件如何使用

    好的，VS Code 中的 GitHub Copilot 插件是一个非常强大的 AI 编程助手，可以极大地提高编码效率。下面我将为您提供一个从安装到使用的完整指南。

    一、安装与激活

    1. 安装插件：

        * 打开 VS Code。

        * 进入扩展市场 (Ctrl+Shift+X 或 Cmd+Shift+X)。

        * 搜索 “GitHub Copilot”。

        * 点击 “Install” 进行安装。

    2. 激活订阅：

        * 你需要一个 GitHub Copilot 的订阅。学生和热门开源项目的维护者可以免费使用，否则需要按月或按年付费。

        * 安装后，VS Code 左下角会出现一个 Copilot 图标，或者会弹出提示引导你登录 GitHub 账户进行授权。

        * 按照提示在浏览器中完成 GitHub 账户的登录和授权即可。

    3. 检查状态：

        * 授权成功后，你可以在 VS Code 左下角看到 Copilot 图标，将鼠标悬停在上方会显示 “GitHub Copilot is enabled”。

    二、核心功能与使用方法

    GitHub Copilot 主要有三种使用方式：

    1. 代码自动补全

        这是最常用的功能。当你打字时，Copilot 会自动分析你的代码上下文，并给出灰色的代码建议。

        * 使用方法：

            * 正常敲代码，当看到灰色建议时：

                * 接受建议：按 Tab 键。

                * 接受下一个单词：按 Alt + ] (Windows/Linux) 或 Option + ] (Mac)。

                * 拒绝建议：继续打字，或者按 Esc 键。

                * 查看下一个建议：按 Alt + ] 或 Option + ]。

                * 查看上一个建议：按 Alt + [ 或 Option + [。

    2. 代码注释生成代码

        你可以通过编写详细的注释（自然语言）来让 Copilot 生成整段代码。

        * 使用方法：

            * 在代码文件中，先写一行注释，描述你想要实现的功能。

            * 按 Enter 换行，Copilot 就会给出代码建议。

        * 示例：

            * 输入注释：// 函数：计算斐波那契数列的第n项

            * 按 Enter 后，Copilot 可能会生成：

                ```javascript
                function fibonacci(n) {
                    if (n <= 1) return n;
                    return fibonacci(n - 1) + fibonacci(n - 2);
                }
                ```

    3. Copilot Chat（聊天功能）

        这是一个更强大的交互式功能，允许你像与同事一样与 AI 对话，进行代码解释、重构、调试、生成测试等操作。注意：此功能可能需要你额外安装 “GitHub Copilot Chat” 扩展。

        * 打开方式：

            * 快捷键：Ctrl + I (Windows/Linux) 或 Cmd + I (Mac)。

            * 侧边栏：点击 VS Code 左侧活动栏的 Copilot 图标。

            * 内联聊天：在代码编辑器中选中一段代码，右键选择 “Copilot” -> “Start Inline Chat”。

        * 常用场景：

            * 解释代码：选中一段复杂的代码，在 Chat 中输入 “解释这段代码”。

            * 重构代码：输入 “帮我重构这段代码，提高可读性”。

            * 生成测试：输入 “为这个函数生成单元测试”。

            * 修复错误：将错误信息粘贴到 Chat 中，问 “这个错误是什么意思？如何修复？”。

            * 寻找漏洞：输入 “检查这段代码是否有安全漏洞”。

    三、实用技巧与最佳实践

    * 提供清晰的上下文：Copilot 非常依赖上下文。确保你的文件命名、已有的代码和注释足够清晰，这样它才能给出更准确的建议。

    * 善用注释：把你想要的功能用详细的英文或中文注释写出来，越具体越好。例如，写 // 使用快速排序算法对数组进行升序排序 比 // 排序 效果要好得多。

    * 循序渐进：对于复杂功能，可以尝试分步骤写注释，让 Copilot 一步步生成代码。

    * 审查生成的代码：Copilot 不是万能的，它生成的代码可能不是最优的，甚至可能存在错误或安全漏洞。 一定要仔细检查和测试它提供的代码。

    * 使用 @workspace 指令：在 Copilot Chat 中，使用 @workspace 可以让 AI 了解你整个项目的工作区上下文，从而给出更相关的答案。例如：“@workspace 这个项目的主要功能是什么？”

    四、常用命令与快捷键

    你可以在命令面板 (Ctrl+Shift+P 或 Cmd+Shift+P) 中搜索以下命令：

    * GitHub Copilot: Toggle Copilot：全局开启或关闭 Copilot。

    * GitHub Copilot: Toggle Completions：在当前编辑器中开启或关闭自动补全。

    * GitHub Copilot: Open Completions Panel：打开一个面板，查看更多的代码建议（在自动补全不出现时有用）。

    五、故障排除

    * 没有代码建议：

        * 检查 VS Code 左下角 Copilot 图标是否正常（不是带叉号或叹号）。

        * 检查你的订阅是否有效。

        * 尝试在命令面板中执行 GitHub Copilot: Toggle Completions 确保补全功能是开启的。

        * 检查网络连接，因为 Copilot 需要联网。

    * 聊天功能不工作：

        * 确保你安装了 “GitHub Copilot Chat” 扩展。

    希望这份详细的指南能帮助你快速上手 GitHub Copilot，享受 AI 辅助编程带来的乐趣和效率提升！

* remote host 无法联网时，vscode 安装 remote ssh 插件的解决方案

    目前 vscode 版本在安装 remote ssh 插件时，会

    1. 在 remote host 上下载 cli 文件

        cli 文件本质是一个小型的 bootstrap 程序。

        此时可以在本地的 vscode 设置里，找到`Remote.SSH: Local Server Download`，将其改为`always`，表示在本地下载完 cli 文件后，通过 ssh 上传到 remote host

    2. remote host 运行 cli 组件的功能，开始下载 vscode server 文件

        vscode server 才是真正具有 remote ssh 功能的文件。

        此时可以在本地的 vscode 设置里，找到`Remote.SSH: Http Proxy`和`Remote.SSH: Https Proxy`，点击`Edit in settings.json`后，将其配置为

        ```json
        "remote.SSH.httpsProxy": "http://127.0.0.1:8823",
        "remote.SSH.httpProxy": "http://127.0.0.1:8823"
        ```

        然后在本地启动 v2ray `http-to-freedom.json`，监听 8823 端口。

        再在本地执行`ssh -NR 8823:127.0.0.1:8823 remote_host`打开远程隧道即可。

        这时 vscode 会使用这个代理下载 vscode server。

* 简述 vscode 中 Snippets，macros 的用法

    **VSCode Snippets（代码片段）**

    基本用法

    * 触发方式：输入前缀 + Tab

    * 预置片段：很多语言自带（如 for、if、clg 等）

    创建自定义Snippet

    * 打开命令面板：Ctrl+Shift+P

    * 搜索：Configure User Snippets

    * 选择语言 或 新建全局片段文件

    JSON格式示例

    ```json
    {
      "Print to console": {
        "prefix": "log",
        "body": [
          "console.log('$1', $1);",
          "$2"
        ],
        "description": "Log output to console"
      }
    }
    ```

    特殊语法

    * $1, $2：制表位位置

    * ${1:label}：带默认值的制表位

    * $TM_FILENAME：当前文件名

    * $BLOCK_COMMENT_START：语言相关变量

    范围限定

    ```json
    // 仅在特定文件类型生效
    {
      "[javascript]": {
        "My Snippet": { ... }
      }
    }
    ```

    **VSCode Macros（宏）**

    1. 内置宏录制

        VSCode没有官方宏录制功能，但可通过扩展实现

    2. 使用 macros 插件

        ```json
        // settings.json 配置
        {
          "macros": {
            "deleteToEnd": [
              "cursorEndSelect",
              "deleteRight"
            ],
            "duplicateLine": [
              "editor.action.copyLinesDownAction",
              "cursorUp"
            ]
          }
        }

        // 绑定快捷键
        {
          "key": "ctrl+shift+d",
          "command": "macros.duplicateLine"
        }
        ```

    3. 使用 multi-command 插件

        更强大的宏功能：

        ```json
        // settings.json
        {
          "multiCommand.commands": [
            {
              "command": "multiCommand.saveAndFormat",
              "sequence": [
                "workbench.action.files.save",
                "editor.action.formatDocument"
              ]
            },
            {
              "command": "multiCommand.surroundWithDiv",
              "interval": 100, // 延迟（毫秒）
              "sequence": [
                "editor.action.insertSnippet",
                { "snippet": "<div>$TM_SELECTED_TEXT</div>" }
              ]
            }
          ]
        }

        // keybindings.json
        {
          "key": "ctrl+shift+f",
          "command": "extension.multiCommand.saveAndFormat"
        }
        ```

    4. 宏录制扩展

        * macros-re：录制和回放操作

        * multi-command：手动定义复杂序列

    **宏的典型用途**

    * 重复操作自动化

        * 格式化 + 保存

        * 注释切换 + 折叠代码

    * 文本处理

        * 包围选中文本

        * 批量修改格式

    * 工作流优化

        * 打开终端 + 运行命令

        * 切换侧边栏视图

    **实用技巧对比**

    | 功能 | Snippets | Macros |
    | - | - | - |
    | 最佳用途 | 代码模板 | 操作序列 |
    | 复杂度 | 简单文本替换 | 复杂动作流 |
    | 触发方式 | 前缀+Tab | 快捷键/命令 |
    | 动态性 | 有限变量 | 可包含条件逻辑 |

    **结合使用示例**

    创建一个“新建React组件”的宏：

    * Snippet 生成组件代码

    * Macro 执行：

        * 插入Snippet

        * 创建新文件

        * 保存到指定目录

* vscode 中与 vim 相关的插件

    1. VSCode Vim插件（已支持部分脚本功能）

        VSCodeVim/Vim：最流行的Vim模拟插件

        * 支持部分Vim脚本功能，如：

            * .vimrc 配置文件支持

            * 基本的映射（mapping）和缩写（abbreviations）

            * 一些自定义命令

    2. 专门扩展插件

        * VimL

            * 提供对Vim脚本语言的更多支持

            * 支持更复杂的Vim脚本功能

        * Neo Vim集成

            * vscode-neovim：使用真实的Neovim实例

            * 完全支持Vim脚本，因为它在后台运行真正的Neovim

            * 配置方式与Vim/Neovim相同

    3. 替代方案

        * VSCode原生扩展

            * 任务（Tasks）：自动化重复操作

            * 代码片段（Snippets）：自定义代码模板

            * 键盘快捷键（Keybindings）：JSON配置文件

        * 宏录制插件

            * macros：录制和回放操作序列

            * multi-command：创建复杂的命令序列

    4. 配置示例

        ```json
        // keybindings.json 示例
        {
          "key": "ctrl+shift+b",
          "command": "extension.multiCommand.execute",
          "args": {
            "sequence": [
              "editor.action.selectAll",
              "editor.action.copy",
              "editor.action.deleteLines"
            ]
          }
        }
        ```

* vscode 中，如果 tab 修改原代码的对齐格式，可以把

    `Editor: Use Tab Stops`

    这个配置取消。

    修改 indent / tab 相关的配置后，可能需要 reload window 才能生效。

* 如何让 vscode 显示所有隐藏的 unicode 字符

    插件：`Render Special Characters`

    未测试：

    * `Highlight Bad Chars`

* vscode 插件

    Code Runner - 运行代码片段

    GitLens - 增强代码提示功能

    安装 Settings Cycler 或 Settings Watcher 扩展来管理设置变更

    扩展：Compareit 来比较文件

* vscode 中查看哪些配置被改过

    * 使用设置界面（推荐）

        打开设置：Ctrl+,（Windows/Linux）或 Cmd+,（Mac）

        在搜索框中输入 @modified

    * 使用命令面板

        按 Ctrl+Shift+P

        输入 Preferences: Open Settings (JSON)

    * 文件

        用户设置: %APPDATA%\Code\User\settings.json（Windows）或 ~/.config/Code/User/settings.json（Linux/Mac）

        工作区设置: .vscode/settings.json（项目根目录）

* vscode 中 debug 时自动加载环境变量

    * 指定 envfile

        `"envFile": "${workspaceFolder}/.env"`

        注：

        1. `.env`是默认情况下就支持的吧？写`envFile`的时机是给`.env`換名字。

    * 使用 preLaunchTask

        适用于在 shell 脚本中配置环境变量。

        1. 创建 task (tasks.json)：

            ```json
            {
                "version": "2.0.0",
                "tasks": [
                    {
                        "label": "load-env",
                        "type": "shell",
                        "command": "source ${workspaceFolder}/env.sh && env > ${workspaceFolder}/.tmp.env",
                        "isBackground": false
                    }
                ]
            }
            ```

        2. 修改 launch.json：

            ```json
            {
                "version": "0.2.0",
                "configurations": [
                    {
                        "name": "Python: Debug",
                        "type": "python",
                        "request": "launch",
                        "program": "${file}",
                        "preLaunchTask": "load-env",
                        "envFile": "${workspaceFolder}/.tmp.env"
                    }
                ]
            }
            ```

* vscode 快捷键

    * `Ctrl + Shift + \`：跳转到匹配的括号/列表项

    * `Ctrl + Shift + [`：折叠当前内容

    * `Ctrl` + `Home`：跳转到文件开头

* vscode 插件 CJK Word Handler

    按 Ctrl+Left/Right 移动光标时，能正确处理中英文混合的情况（例如“VS Code是一个编辑器”）

* vscode 插件 Cursor Align

    按光标对齐多行文本，功能有点像 latex 中的`&`。

    example:

    ```
    name = "John"
    age = 25
    city = "New York"
    ```

    使用 alt 键选中三个`=`前面的位置，然后按 alt + A，即可对齐，效果如下：

    ```
    name = "John"
    age  = 25
    city = "New York"
    ```

    主要功能：

    1. 对齐多行光标位置的文本 —— 在多行同时编辑时，自动将每行光标所在的列对齐到同一位置。

    2. 按特定字符对齐文本 —— 可以按照 =、:、# 等符号对齐选中的多行文本。

    3. 快速格式化选中的代码或文本 —— 无需手动添加空格，一键对齐，提升可读性。

    上面展示的是功能 1。功能 2 和 3 待探索。

* vscode 的 ctrl + f 搜索功能有正则表达式选项

* vscode 增加路径提示功能

    安装插件`Path Intellisense`，输入一半路径后，使用 Ctrl + Space 喚出路径自动补全。

* vscode 中，可以在工程目录中创建`.env`文件，静态地配置环境变量

    比如 python 工程，如果想临时添加一些 module 搜索目录，在代码里如果写成

    ```py
    import sys
    sys.path.append('xxx')
    ```

    那么这段代码是动态执行的，无法用于 vscode 的静态代码分析。

    我们可以在`.env`文件中添加：

    ```conf
    PYTHONPATH=xxx
    ```

    添加搜索路径，此时再在代码里

    ```py
    import my_module
    ```

    便可以直接 ctrl + 鼠标左键点进去了。

    注意，这个方法只能用于 vscode 的静态代码分析和调试（F5 运行）。
    
    如果要在实际运行中使环境变量生效，必须按照 bash 的规则执行`export PYTHONPATH=xxx`。仅仅`source ./.env`是不行的。

    注：

    1. `.env`只有 work space 下的有效

        比如`A`文件夹下有`B`文件夹，`B`文件夹下有`C.py`。如果 vscode 打开的是`A`文件夹，但是`.env`被放到了`B`下，则无效。

    1. `.env`中`PYTHONPATH`可以使用相对路径，也可以使用绝对路径。使用相对路径时，相对的是`C.py`文件的路径。

        比如`PYTHONPATH=..`，等价于在`C.py`文件中添加

        `sys.path.append('..')`

* vscode 里，可以使用 ctrl + up / down 实现向上／下滚动一行，不改变光标位置

* c++ 中的 string & 在 vscode 中，debug 断点模式下，鼠标悬停不显示内容

    下面是实测结果：

    ```cpp
    #include <string>
    #include <unordered_map>
    using namespace std;

    int main() {
        string str = "hello, world";  // 显示
        string &str_2 = str;  // 不显示
        const string &str_3 = str;  // 不显示
        const string &str_4 = "hello, world";  // 不显示

        unordered_map<string, string> umap {
            {"hello", "world"},
            {"nihao", "zaijian"}
        };
        string &str_val = umap["hello"];  // 不显示
        const string &con_str_val = umap["nihao"];  // 不显示
        return 0;
    }
    ```

* vscode 中 gdb pretty print

    ```json
    "configurations": [{
        "name": "(gdb) Launch",
        // ...
        "setupCommands": [
            {
                "description": "Enable pretty-printing for gdb",
                "text": "-enable-pretty-printing",
            },
            // ...
        ]
    }]
    ```

    必须设置`-enable-pretty-printing`这个才可以直接显示 string 的内容。否则显示的都是原始的指针。

* vscode sync scroll

    vscode 中同时滚动左右两个分栏

    extension name: `Sync Scroll`

    安装完后，`Ctrl` + `Shift` + `P`打开命令栏，搜索 sync scroll，会看到一个 change sync scroll mode，选择之后，会有三个选项:

    * normal

        保持左右两栏行数相同。

    * offset

        保持左右两栏滚动相同的距离

    * off

    在 vscode 右下角也会有当前 sync scroll 模式的状态。

* vscode 快捷键

    * 移动到下一个词的开头	Ctrl + →

    * 移动到上一个词的开头	Ctrl + ←

    * 选择到下一个词的开头	Ctrl + Shift + →

    * 选择到上一个词的开头	Ctrl + Shift + ←

    * 删除前一个词	Ctrl + Backspace

    * 删除后一个词	Ctrl + Delete

    * 打开设置  Ctrl + ,

* vscode 在`launch.json`中没有设置`cwd`时，程序中的`./`表示用户目录。比如`/share_data/users/hlc`

* 关于 vscode 中 gdb 调试 c++ 时，无法鼠标悬停显示`const string &str`的调研

    1. ds 的输出为 GDB 显示的是 std::string 在 libstdc++（GCC 的标准库实现）中的内部结构，而非直接显示字符串内容。这是因为 GDB 默认以“结构体/类成员”的形式显示对象，而没有自动调用 std::string 的字符串解码逻辑。

    2. 只有 local 变量窗口和 watch 变量窗口可以正确显示`const string &str`的内容，鼠标悬停无法直接显示。试了下默认的 lldb，比 gdb 更差，鼠标悬停时根本不解析`const string&`，只解析一些基本的 C 语言的数据结构。

        重新看了下，只有`const string &str = xxx;`这一行里，`str`无法正常显示，在其他行里`str`在鼠标悬停时可以正常显示。

* vscode 中，使用`-exec p`打印字符串数组，会把`\000`也打印出来

    ```cpp
    #include <stdio.h>

    int main()
    {
        char str[16] = "hello";
        printf("%s\n", str);
        return 0;
    }
    ```

    在`return 0;`前下断点，在 vscode debug console 中调用`-exec p str`，输出如下：

    ```
    $1 = "hello\000\000\000\000\000\000\000\000\000\000"
    ```

    而正常的 terminal 中，`printf()`的输出如下：

    ```
    hello
    ```

* vscode 可以使用 ctrl + shift + B 编译，使用 F5 启动 debug。

* `\bold`无法被 vscode 和 markdown preview 渲染插件识别，可以使用`\mathbf`来指定正粗体。

* vscode 中，取消了 tab stop 后，还是会有 tab 缩进 2 个空格的现象，这时候还需要取消 Detect Indentation

* 如果 vscode 中在编辑 makefile 时，tab 键总是插入 4 个空格而不是 tab，可以在 vscode setting 里把 Detect indentation 选项关了再打开一次就好了

* vscode 的 pipe 模式

    vscode 可以在`launch.json`中设置 pipe 模式，通过 ssh 在 remote host 上调用 gdb，再把 gdb 的输入输出重定向到 local host，从而不需要在 remote host 上安装 vscode，也不需要安装任何 vscode 插件，即可远程调试程序。

    配置方法：

    1. 在 remote host 上新建一个工程文件夹`mkdir -p /home/hlc/Documents/Projects/vscode_test`

        创建程序文件`main.c`:

        ```c
        #include <stdio.h>

        int main()
        {
            printf("hello world\n");
            return 0;
        }
        ```

        编译：`gcc -g main.c -o main`

    2. remote host 上还需要安装 ssh server 和 gdb，此时即可满足最小调试要求。

    3. 在 local host 上创建`launch.json`：

        ```json
        {
            // Use IntelliSense to learn about possible attributes.
            // Hover to view descriptions of existing attributes.
            // For more information, visit: https://go.microsoft.com/fwlink/?linkid=830387
            "version": "0.2.0",
            "configurations": [
                {
                    "name": "(gdb) Pipe Launch",
                    "type": "cppdbg",
                    "request": "launch",
                    "program": "/remote_host/path/to/main",
                    "args": [],
                    "stopAtEntry": false,
                    "cwd": "${fileDirname}",
                    "environment": [],
                    "externalConsole": false,
                    "pipeTransport": {
                        "debuggerPath": "/usr/bin/gdb",
                        "pipeProgram": "/usr/bin/ssh",
                        "pipeArgs": [
                            // "-pw",
                            // "password",
                            "hlc@10.0.2.4"
                        ],
                        "pipeCwd": "/usr/bin"  // this line
                    },
                    "MIMode": "gdb",
                    "setupCommands": [
                        {
                            "description": "Enable pretty-printing for gdb",
                            "text": "-enable-pretty-printing",
                            "ignoreFailures": true
                        },
                        {
                            "description": "Set Disassembly Flavor to Intel",
                            "text": "-gdb-set disassembly-flavor intel",
                            "ignoreFailures": true
                        }
                    ]
                }
            ]
        }
        ```

        标注为`// this line`的那一行可以为空字符串，不影响。

        `-pw password`实测不支持。不清楚为什么 vscode 官网写了这个用法。

    4. 在 local host 上创建一份和 remote host 上一模一样的`main.c`文件，并打上断点

        按 F5 运行，此时会显示要求安装一个交互式输入 ssh 密码的小工具`ssh-askpass`。执行`sudo apt install ssh-askpass`。

        按照提示输入 ssh fingerprint 和密码后，即可正常 hit 断点。如果嫌麻烦可以在 local host 上运行`ssh-copy-id <user>@<remote_host_ip>`把 local host 的 ssh public key 添加到 remote host。

        debug console 的输出如下：

        ```
        =thread-group-added,id="i1"
        GNU gdb (Ubuntu 15.0.50.20240403-0ubuntu1) 15.0.50.20240403-git
        Copyright (C) 2024 Free Software Foundation, Inc.
        License GPLv3+: GNU GPL version 3 or later <http://gnu.org/licenses/gpl.html>
        This is free software: you are free to change and redistribute it.
        There is NO WARRANTY, to the extent permitted by law.
        Type "show copying" and "show warranty" for details.
        This GDB was configured as "x86_64-linux-gnu".
        Type "show configuration" for configuration details.
        For bug reporting instructions, please see:
        <https://www.gnu.org/software/gdb/bugs/>.
        Find the GDB manual and other documentation resources online at:
            <http://www.gnu.org/software/gdb/documentation/>.

        For help, type "help".
        Type "apropos word" to search for commands related to "word".
        Warning: Debuggee TargetArchitecture not detected, assuming x86_64.
        =cmd-param-changed,param="pagination",value="off"
        [Thread debugging using libthread_db enabled]
        Using host libthread_db library "/lib/x86_64-linux-gnu/libthread_db.so.1".

        Breakpoint 1, main () at main.c:5
        5	    printf("hello from ubuntu 2404\n");
        Loaded '/lib64/ld-linux-x86-64.so.2'. Symbols loaded.
        Loaded '/lib/x86_64-linux-gnu/libc.so.6'. Symbols loaded.
        Warning: Source file '/home/hlc/Documents/Projects/vscode_test/main.c' is newer than module file '/home/hlc/Documents/Projects/vscode_test/main'.
        Execute debugger commands using "-exec <command>", for example "-exec info registers" will list registers in use (when GDB is the debugger)
        ```

    说明：

    1. local host 的`main.c`文件与 remote host 不一致不影响远程调试，因为 remote gdb 在打断点时只关心文件名和第几行。

        如下图所示：

        <div style='text-align:center'>
        <img src='../../Reference_resources/ref_30/pic_1.png'>
        </div>

    refs:

    1. Pipe transport

        <https://code.visualstudio.com/docs/cpp/pipe-transport>

    2. VS Code Remote Development

        <https://code.visualstudio.com/docs/remote/remote-overview>

    3. How to debug with VSCode and pipe command

        <https://stackoverflow.com/questions/54052909/how-to-debug-with-vscode-and-pipe-command>

    4. How to specify password in ssh command

        <https://superuser.com/questions/1605215/how-to-specify-password-in-ssh-command>

* vscode `Ctrl` + `Shift` + `O` 可以跳转到 symbol，也可以使用 `Ctrl` + `T` 跳转。

    `Ctrl` + `Shift` + `O`只搜索当前文件，`ctrl` + `t`会搜索 work space 下的所有文件。

    ref: <https://code.visualstudio.com/docs/editor/editingevolved>

* vscode 中，取消了 tab stop 后，还是会有 tab 缩进 2 个空格的现象，这时候还需要取消 Detect Indentation

* 防止 vscode 里 tab 键做太多段落自动对齐的工作：

    取消 use tab stops

* vscode 关闭自动补全引号：

    auto closing quotes 设置成 never

* vscode 关闭自动补全括号：

    auto closing brackets 设置成 never

* 使用 vscode 调试 sudo 程序

    核心是需要 gdb 由 sudo 启动。

    可以在`launch.json`里加一行：

    `"miDebuggerPath": "/home/hlc/.local/bin/sudo_gdb.sh"`

    `sudo_gdb.sh`里只要写一行：

    ```bash
    #!/bin/bash
    sudo gdb "$@"
    ```

    然后`sudo chmod +x sudo_gdb.sh`。

    接着在 vscode 的 intergrated terminal 里输入`sudo echo 1`，正常输入密码。此时这个 terminal 里，root 权限会持续开启一段时间，使用`sudo`运行其他程序不需要再输入密码。

    这个时候就可以在 vscode 里运行 F5 调试程序了。

* vscode attach 不需要输入 root 的方法

    ```bash
    echo 0 | sudo tee /proc/sys/kernel/ya/ptrace_scope
    ```

    sudo 和 tee 连用，就可以让 echo 写字符到需要 root 权限的文件里？

* cuda vscode debug

    ```cu
    #include <stdio.h>
    #include <cuda_runtime.h>

    __global__ void vectorAdd(const float *A, const float *B, float *C, int numElements) 
    {
        int i = blockDim.x * blockIdx.x + threadIdx.x;

        if (i < numElements)
        {
            C[i] = A[i] + B[i] + 0.0f;
        }
    }

    int main()
    {
        int numElements = 1024;
        size_t size = numElements * sizeof(float);
        float *h_A = (float *) malloc(size);
        float *h_B = (float *) malloc(size);
        float *h_C = (float *) malloc(size);
        for (int i = 0; i < numElements; ++i)
        {
            h_A[i] = rand() / (float) RAND_MAX;
            h_B[i] = rand() / (float) RAND_MAX;
        }

        float *d_A = NULL;
        cudaMalloc((void**) &d_A, size);
        float *d_B = NULL;
        cudaMalloc((void**) &d_B, size);
        float *d_C = NULL;
        cudaMalloc((void**) &d_C, size);

        cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

        int threadsPerBlock = 256;
        int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
        vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);

        cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

        for (int i = 0; i < 4; ++i)
        {
            printf("%.2f + %.2f = %.2f\n", h_A[i], h_B[i], h_C[i]);
        }

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        free(h_A);
        free(h_B);
        free(h_C);

        return 0;
    }
    ```

    compile:

    ```bash
    nvcc -g main.cu -o main
    ```

    run:

    ```
    ./main
    ```

    output:

    ```
    0.84 + 0.39 = 1.23
    0.78 + 0.80 = 1.58
    0.91 + 0.20 = 1.11
    0.34 + 0.77 = 1.10
    ```

    vscode debug:

    1. install vscode extension: `Nsight Visual Studio Code Edition`

    2. add debug type: cuda-gdb

    3. press F5 start debugging

    也可以直接使用`gdb <exe_file>`去调试。

* vscode 可以使用`ctrl + p`搜索文件名

1. invoke call stack window: <https://stackoverflow.com/questions/1607065/how-to-show-call-stack-immediates-and-other-hidden-windows-in-visual-studio>

1. <https://learn.microsoft.com/en-us/visualstudio/debugger/how-to-use-the-call-stack-window?view=vs-2022>

* vscode 使用 lldb 调试的技巧：<https://www.codenong.com/cs105826090/>

    感觉有用的内容不多，有时间了看看。

* ssh 多级跳转

    ```ssh
    Host jump1
    HostName ip of jump1
    Port port id
    User user name
    IdentityFile key_path

    Host jump2
    HostName ip of jump2
    Port port id
    User user name
    IdentityFile key_path
    # command line,setting jump1
    ProxyCommand ssh -q -W %h:%p jump1


    # Target machine with private IP addressHost target
    Host target
    HostName ip_of target
    Port port id
    User user name
    IdentityFile key_pathProxyCommand ssh -q -W %h:%p jump2
    ```

    比如一台 server 要经过 jump1 连到 jump2，再通过 jump2 连到 target，那么就可以用上面的配置。

    Ref: <https://www.doc.ic.ac.uk/~nuric/coding/how-to-setup-vs-code-remote-ssh-with-a-jump-host.html>

    <https://support.cs.wwu.edu/home/survival_guide/tools/VSCode_Jump.html>

    也可以直接用`proxyjump`，example:

    ```s
    Host 10.211.10.67
    HostName 10.211.10.67
    ProxyJump liucheng@172.18.25.248
    User test

    Host 192.168.122.75
    HostName 192.168.122.75
    ProxyJump liucheng@172.18.25.248
    User ubuntu
    ```

* vscode debug with a root privilege

    一种方式是创建一个`gdb`的脚本：

    ```bash
    #!/bin/bash
    pkexec /usr/bin/gdb "$@"
    ```

    然后在 vscode 中将`miDebuggerPath`设置成 gdb 脚本的 path 就好了。

    另一种方法是设置权限：`user_name ALL=(ALL) NOPASSWD:/usr/bin/gdb`，可以直接让 gdb 获得 root 权限。

    Ref: <https://stackoverflow.com/questions/40033311/how-to-debug-programs-with-sudo-in-vscode>

## note

