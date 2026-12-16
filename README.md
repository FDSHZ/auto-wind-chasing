# 追风（热带气旋追踪与分析工作区）

用于热带气旋动力学学习、卫星定强参考与 89/91 GHz 微波过境实测制图的个人工作区。

## 目录结构

### 1. `参考资料/` — 笔记与速查手册
- `从斜压到受切热带气旋｜风迷气象学复习笔记.pdf`（18 页）：大气环流、PV/VRW、受切涡旋倾斜与 Xavier (04P) 卫星交叉判读
- `德沃夏克分析法｜教程版.pdf`（12 页）：CSC 定位、DT/MET/PT 到 FT/CI 全流程与复盘记录方法
- `气候指数｜追风速查手册.pdf`（7 页）：MJO/BSISO、ENSO、IOD/IOBW、PMM/PDO/IPO、AMM/ATL3/AMV、D20/WWV/TCHP 速查
- `热带气旋与垂直风切变：从位涡反演到涡旋韧性及舒力基个例.pdf`（30 页）：垂直风切变动力学与舒力基（2626 / 25W）个例

### 2. `论文/` — 垂直风切变与涡旋动力学核心文献
- DeMaria (1996, JAS) — *The Effect of Vertical Shear on Tropical Cyclone Intensity Change*（已补充可检索 OCR 文本层）
- Montgomery & Kallenbach (1997, QJRMS) — *A theory for vortex Rossby-waves and its application to spiral bands and intensity changes in hurricanes*
- Jones (2004, JAS) — *On the Ability of Dry Tropical-Cyclone-like Vortices to Withstand Vertical Shear*
- Reasor, Montgomery & Grasso (2004, JAS) — *A New Look at the Problem of Tropical Cyclones in Vertical Shear Flow*
- Li & Wang (2017, JAS) — *A Numerical Study of Outer Rainband Formation in a Sheared Tropical Cyclone*
- Rios-Berrios et al. (2024, JAS) — *A Review of the Interactions between Tropical Cyclones and Environmental Vertical Wind Shear*

### 3. `微波制图/` — 89 / 91 GHz 卫星微波制图工具
支持 GCOM-W AMSR2、GOSAT-GW AMSR3、GPM GMI、DMSP SSMIS（F16/F17/F18，含 NOAA CLASS `.NS` 二进制 SDR）与 WSF-M1 MWI 的原生色块图及四联足迹重采样诊断图。

- 详细说明：[微波制图/微波制图说明.md](微波制图/微波制图说明.md)
- 双击交互启动：`微波制图/微波制图.command`
- 出图归档：`微波制图/出图/<年份编号-风暴名>/`（命名规范：`<风暴名> <编号>｜<传感器> <通道>｜<YYYYMMDD HHMMZ>.png`），临时测试图置于 `微波制图/出图/测试/`
- 回归测试：`cd 微波制图 && ./.venv/bin/python -m unittest discover -s tests -v`

### 4. `自动德法/` — 葵花 8 / 9 号自动德法诊断与复盘工具
基于 Himawari-8/9 红外 HSD 制作 BD 增强与定心证据图，支持四级自动定心（红外眼、ASCAT、微波、低云导风）、四类云型与外带客观测量、历史全周期复盘及 MET / FT / CI / Koba 气压推算。

- 详细说明：[自动德法/自动德法说明.md](自动德法/自动德法说明.md)
- 双击交互启动：`自动德法/自动德法.command`（菜单 1–4 涵盖活跃风暴归档/速览、历史单帧、全周期复盘、档案改名及拖入本地分段）
- 出图与记录：`自动德法/出图/<风暴ID>/`、`自动德法/记录/<风暴ID>.json` 及 `<风暴ID>_报文.md`
- 回归测试：`./微波制图/.venv/bin/python -m unittest discover -s 自动德法/tests -v`
