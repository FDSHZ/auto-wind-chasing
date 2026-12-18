# 追风

> **非官方气象诊断工具，仅供科研与气象爱好者学习交流，防台减灾请以官方预警为准。**

追风用葵花卫星红外影像和极轨卫星微波观测分析热带气旋。首次使用可选择微波制图，直接按回车，用随附的 AMSR2 实测数据离线出图。

| 入口 | 功能 | 输出 |
| --- | --- | --- |
| 1 [自动德法](自动德法/自动德法说明.md) | 查询活跃风暴、分析历史单帧、复盘完整路径、管理风暴档案，或拖入本地 HSD 分段 | `自动德法/出图/`、`自动德法/记录/` |
| 2 [微波制图](微波制图/微波制图说明.md) | 绘制 89/91 GHz 单幅色块图或四联诊断图，支持 AMSR2、AMSR3、GMI、SSMIS 和 MWI | `微波制图/出图/` |

## 安装

建议使用 Python 3.11 或更新版本。在仓库根目录打开终端，按系统选择一组命令。两套工具共用根目录的 `.venv`。

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## 启动

Windows 双击 **`自动追风.bat`**，macOS 双击 **`自动追风.command`**。启动器依次查找 `ZHUIFENG_PYTHON` 指定的解释器、已激活的虚拟环境或 Conda 环境、根目录 `.venv`、系统 Python。macOS 也可双击各子目录内的同名 `.command` 直达对应菜单。

在已激活的环境中，从仓库根目录运行以下任一命令。未激活时，将 `python` 换成安装步骤中的解释器路径。

```sh
python zhuifeng.py
python zhuifeng.py --dvorak
python zhuifeng.py --microwave
python zhuifeng.py --microwave --demo --comparison --no-preview
```

总菜单和德法菜单直接回车退出。微波菜单直接回车绘制单幅示例，输入 `2` 绘制四联示例，也可拖入本地文件。加 `--no-preview` 只保存图片。若中文显示为方框，可将环境变量 `ZHUIFENG_FONT` 设为支持中文的字体文件路径。

## 数据与可选账号

**葵花红外实况、历史复盘、低云导风和本地微波制图均无需账号。** 在线查询和下载需要网络。

仅在使用极轨近实时数据时配置对应服务。NASA PPS 微波过境使用 `PPS_EMAIL`，EUMETSAT ASCAT 海面风使用 `EUMETSAT_KEY` 和 `EUMETSAT_SECRET`。可设置环境变量，或复制 [配置模板](.env.example) 为根目录的 `.env` 后填写。请勿提交个人凭据。

## 回归测试

在仓库根目录使用安装好依赖的 Python 分别运行两组测试。

```sh
python -m unittest discover -s 微波制图/tests
python -m unittest discover -s 自动德法/tests
```

代码采用 [MIT 许可证](LICENSE)。
