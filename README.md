# 自动追风 (auto-wind-chasing)

> 非官方气象诊断程序，防台避险请以官方气象部门预警为准。

自动追风支持热带气旋客观定心、连续时间德沃夏克红外定强和多波段微波亮温制图。主菜单 `3 云图制图` 支持向日葵 8/9（葵花）和 GK-2A 在线与本地制图，也能直读 FY-4A/4B 本地 `.HDF`。可按固定坐标或气旋路径批量绘制红外、可见光、夜间伪可见光和水汽图。全仓仅依赖 Python 标准库与 `numpy`、`Pillow`、`h5py`。

| 模块 | 用途 | 默认输出目录 | 参数手册 |
| --- | --- | --- | --- |
| 1 自动德法 | 活跃风暴实况诊断、历史单帧分析、全周期路径复盘与强度曲线绘制、本地 HSD 分段直读 | `自动德法/出图/`、`自动德法/记录/` | [自动德法说明.md](自动德法/自动德法说明.md) |
| 2 微波制图 | 89/91 GHz（H/V/PCT 单幅、宽画幅平滑全景与白底四联诊断）、37H、37COLOR 青-粉假彩色合成、10H 多波段制图与双频螺旋客观定心；支持 AMSR2、AMSR3、GMI、SSMIS、MWI 及菜单 4 历史台风过境检索 | `微波制图/出图/` | [微波制图说明.md](微波制图/微波制图说明.md) |
| 3 云图制图 | 向日葵 8/9 与 GK-2A 在线选星或本地读取（HSD、`.nc`），FY-4A/4B 本地 `.HDF`，支持快扫、全圆盘、历史路径与昼夜自适应套图 | `云图制图/出图/` | [云图制图说明.md](云图制图/云图制图说明.md) |
| 4 暖心测压 | 葵花 8/9 暖心重定位、五折压差估计、眼区质量标牌、单帧暖心廓线诊断卡与多帧时序折线图，可给定 POCI 估算中心气压 | `暖心测压/出图/`，可选 `暖心测压/记录/` | [暖心测压说明.md](暖心测压/暖心测压说明.md) |

新手配置、已有虚拟环境接入、极轨账号申请与国内网络排障见 [快速上手与账号配置](教程/快速上手与账号配置.md)。几何量尺、连续时间规则与 11 个台风 421 帧双标尺误差对账见 [白盒原理与实测评估](教程/白盒原理与实测评估.md)。

## 安装依赖

需 Python 3.11 或更新版本。可以在仓库根目录新建 `.venv`，也可以直接装进你电脑上已有的 Conda 或虚拟环境。

**新建仓库虚拟环境 — Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**新建仓库虚拟环境 — macOS / Linux**

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

**复用已有 Conda 或自建虚拟环境**

激活你的环境后，在仓库根目录执行 `pip install -r requirements.txt` 即可，无需再建 `.venv`。

## 启动方式

Windows 双击 `自动追风.bat`，macOS 双击 `自动追风.command`。启动脚本按以下顺序查找 Python 解释器：`ZHUIFENG_PYTHON` 环境变量、当前已激活的虚拟环境或 Conda 环境、仓库根目录 `.venv`、系统默认 Python。

首次验证安装是否成功，可在启动后选 `2` 进入微波制图并直接按回车，程序会用随附的 AMSR2 实测样本离线生成一张单幅 `89PCT` 亮温图。

命令行也可直接从仓库根目录调用：

```sh
python zhuifeng.py
python zhuifeng.py --dvorak
python zhuifeng.py --microwave
python zhuifeng.py --cloud
python zhuifeng.py --cloud --sat gk2a
python zhuifeng.py --cloud --sat auto
python zhuifeng.py --warm-core
python 暖心测压/warm_core.py --center 16 135 --utc latest --poci 1010
python zhuifeng.py --microwave --demo --comparison --no-preview
```

云图默认使用 `--sat himawari`。在云图菜单输入 `s` 可轮换向日葵、GK-2A 和自动择优，也可输入 `s auto` 直接切换。本地文件可直接拖入。

### 暖心测压

默认 `--model-set m2` 与第三代纯 `G2` 多波段 `--center-mode geo` 定心（融合锚帧 `B13` 相对反差微眼捕眼、大眼冷环协同、`< 453 px` 亚像素抛物面精修、6 帧窗配对重开与 `>= 453 px` 巨眼纯几何面积质心）。第二代模型基于 673 条纯 C7 五波段样本，`m2` 用 53 个核引入 B13 窗区与跨波段解耦，`m3` 用 55 个核增加大倾角耦合。南半球输入整段上下硬镜像，定位后以 `499.0 - wc_y` 还原原生行号。仍可选第一代 `lat` 或 `v1`。

```sh
python zhuifeng.py --warm-core --init-weights
python zhuifeng.py --warm-core --model-set m3 --init-weights --from-dir PATH --offline
```

每套约 205 MB，文件名为 `m2_fold{0..4}.v1m` 或 `m3_fold{0..4}.v1m`。初始化优先用本地权重，缺失时从 GitHub Release [weights-v2](https://github.com/FDSHZ/auto-wind-chasing/releases/tag/weights-v2) 下载，可用 `ZHUIFENG_WEIGHTS_BASE_URL` 指定镜像目录。离线导入时将 `PATH` 换成五折文件所在目录。

菜单 `1` 的 `latest` 优先只读 `自动德法/记录` 中的实测定心，再取近 12–24 小时官方实况短路径，最后退回所选中心。外推限速 65 km/h，最长 18 小时。菜单 `3` 可手填坐标或路径。菜单 `4` 及历史路径回放仍严格限制在路径首尾各 ±60 min 内。初猜来源见终端和 JSON/CSV 的 `initial_track_source`。

默认先查暖心测压缓存，再只读复用云图制图、自动德法的葵花 HSD 缓存，下载只写入暖心测压缓存。可拖入本地 HSD 离线测算，或用 `--offline` 仅读缓存。

主菜单留空回车即退出。默认生成图片后自动调用系统看图软件预览，批量跑图可加 `--no-preview`。云图菜单仅在整轮成功一张且无跳过项时预览。精简系统若缺少中文字体导致图面汉字显示为方框，将环境变量 `ZHUIFENG_FONT` 指向任意支持中文的 `.ttf` 或 `.ttc` 字体文件即可。

## 数据源与可选账号

葵花 8/9 号与 GK-2A 在线云图、葵花红外实况、历史台风全周期复盘、可见光与夜间低云导风定心、本地微波轨道制图、NOAA TC PRIMED 公开历史裁剪与 NASA CMR 历史过境列表检索均无需注册任何账号，联网即可拉取公开数据。

只有需要程序自动下载近 7 天 PPS NRT 或历史整轨 PPS Research 极轨微波文件，以及拉取 EUMETSAT 近实时散射计风场时，才需配置对应免费凭据：

- NASA PPS 近实时（NRT）与历史整轨（Research）微波过境：配置 `PPS_EMAIL`，供微波自动抓轨、菜单 4 按需下载与德法 `--mw-fix` 调用。
- EUMETSAT 近实时 ASCAT 海面散射计风场：配置 `EUMETSAT_KEY` 与 `EUMETSAT_SECRET`，供德法弱系统 `--ascat-fix` 调用。

复制根目录 `.env.example` 为 `.env` 后填入即可，`.gitignore` 已默认屏蔽 `.env`，切勿将个人凭据上传至公开仓库。

## 离线回归测试

在安装好依赖的环境中，于仓库根目录运行：

```sh
python -m unittest discover -s 云图制图/tests
python -m unittest discover -s 微波制图/tests
python -m unittest discover -s 自动德法/tests
python -m unittest discover -s 暖心测压/tests
```

代码采用 [MIT 许可证](LICENSE) 发布。
