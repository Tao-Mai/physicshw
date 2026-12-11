# 三维 SPH 溃坝模拟

用光滑粒子流体动力学（SPH）模拟水柱在水箱中塌落和扩散的过程。本地导出的视频文件名为 `sph_dam_break.mp4`。

## 运行环境

本机验证环境为 64 位 Windows、Python 3.10.11、Taichi 1.7.4 和 NumPy 2.2.6。程序使用 Vulkan，需要支持 Vulkan 的显卡和驱动。

## 运行方法

在项目根目录打开 PowerShell，首次运行时执行以下命令安装依赖。

```powershell
python -m pip install taichi==1.7.4 numpy==2.2.6
```

安装完成后，运行 `main.py` 打开模拟窗口。

```powershell
python main.py
```

在模拟窗口中，按住鼠标左键拖动可旋转视角，空格键可暂停或继续，`R` 键可重置水柱。
