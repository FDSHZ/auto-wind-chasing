# 微波制图 — 模块状态锚点 (STATE.md)

> 覆盖式维护（严禁改写为追加式流水账，上限 ≤ 50 行）。每次阶段收口先重读保留顶栏项目定位与 `灵感暂存` 再就地刷新。

- **项目定位**：`自动追风` 开源仓库核心模块之一，面向 89 / 91 GHz 极轨卫星微波过境实测的**足迹感知制图、多传感器原生分辨率重采样与客观微波定心工具**（本地文件零账号即用，NASA PPS 近实时抓取为可选插件）。
- **非目标边界**：不引入 GIS/深度学习或重型地理绘图库依赖（严守 8 GB Apple M1 标准库 + `numpy / Pillow / h5py` 离线纯算）；不将大体积观测原始数据、个人 `.env` 凭据或多 MB 字体二进制包入库。

## 1. 锁定基线与生效口径

- **运行环境与测试**：独立仓库 `/Users/wuyun/Desktop/shenhanzhe/追风/自动追风`（`main` 分支，Python 统一用仓库根 `./.venv/bin/python` `3.13.3`）；离线单测 `微波制图/tests` 67 项（含跨平台启动器、缺包中文指引、经典横幅等比例 `native` 版式与弯曲弧无缝拼接、白底四联诊断图与中文字体回退），macOS 全绿 0 失败。
- **多传感器支持口径**：GCOM-W `AMSR2`（`.h5`）、GOSAT-GW `AMSR3`（`.h5`）、GPM `GMI`（`.h5`）、DMSP `SSMIS`（`F16/F17/F18`，含 NOAA CLASS `.NS` 二进制 SDR 与 `.nc`）、WSF-M1 `MWI`（`.nc`）；支持 `PCT / H / V` 通道单幅原生色块图（`native`）与四联足迹重采样诊断图（`comparison`）。
- **客观微波定心核心规则**：① 强切变微波定心采用 `V-H` 极化差 + 冰核钝化 + 同文件 `36.5 / 37 GHz` 低频穿透联合定心，抗深对流冰散射假中心偏移；② `--nrt` 裸露低层环流自动切换 `H` 通道并扩幅裁图；③ 与 `自动德法/center_fix.py` 协同提供无环中置信微波 ↔ `Δt = 0` 高置信 `vis_fix` 仲裁。
- **跨平台字体与预览底座**：统一复用仓库根目录 `zhuifeng_common.py`（支持 `ZHUIFENG_FONT` 覆盖，依次回退 macOS `STHeiti/PingFang`、Windows `%WINDIR%\Fonts` `msyhbd/msyh/simhei`、Linux `NotoSansCJK/WenQuanYi`；看图按 `darwin / win32 / linux` 自动分发，失败仅提示保存路径不崩进程）。

## 2. 已证伪死胡同

- **禁止仅用 89/91 GHz PCT 孤立搜索强切变气旋中心**：冰散射深对流团易吸偏中心，必须保留 `V-H` + 冰核钝化 + 同轨 `36.5 / 37 GHz` 联合约束。
- **禁止在 Windows 下对拖入路径使用 POSIX 模式 `shlex.split`**：会吞掉反斜杠 `\` 路径分隔符；统一走 `zhuifeng_common.split_dragged_paths`。

## 3. 当前焦点与灵感暂存

- **当前焦点（`--layout native` 经典风迷科研版式对齐与三项视觉精修完成，公开仓库 `auto-wind-chasing` 待推送就绪）**：单幅色块图已对齐为 `990×860` 1:1 等比例横幅画框、弯曲弧外凸侧无缝分割、默认 `≤ 225 K` 三位整数密排（`luma < 65 & max(RGB) < 140` 仅暗藏青冷核反白）、`chart_font` 紧凑西文/度数标注与右侧竖排 `Brightness Temperature (K)` 色标轴；两张 `175 km` 样图视觉核验全部 PASS，全仓单测全绿待推送。
- **灵感暂存**：① 眼壁置换（ERC）期提取微波双/单眼墙结构分，为 `自动德法` 脚本外多源综合定强上层协同提供结构依据；② 视需求扩展更多极轨微波源的统一足迹核与色标微调。

## 4. 关键入口路径

- **跨平台总入口与教程**：`../zhuifeng.py`、`../zhuifeng_common.py`、`../自动追风.command`、`../自动追风.bat`、`./微波制图.command`、`../教程/`
- **核心源码与单测**：`./microwave_hd.py`、`./microwave_inputs.py`、`./mw_center.py`、`./pps_nrt.py`、`./微波制图说明.md`、`./tests/`
- **本地不入库数据**：`./示例数据/`（本地示例 `.h5`）、`./缓存/`、`./出图/`
