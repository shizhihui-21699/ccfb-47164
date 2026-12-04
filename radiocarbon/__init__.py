"""碳十四测年助手（纯 Python 标准库实现，可在隔离内网运行）。

模块划分
--------
- curve      : 简化校准曲线（含平台与回摆）的数据结构与插值
- calibrate  : 单样品碳十四校准，输出互不相连的日历区间（HPD）
- reservoir  : 贝壳 / 鱼骨的海洋储存库效应（ΔR）校正
- combine    : 同一单位多样品的加权平均与卡方一致性合并检验
- sequence   : 按地层叠压顺序的贝叶斯序列建模（网格前向-后向精确解）、
               一致性指数与留一法剔样诊断
- site       : 遗址数据（单位 / 样品 / 地层顺序）加载
- tools      : 暴露给模型的工具注册表（JSON-schema 风格）
- agent      : 口语助手循环、仿真模型替身、内网真实模型 HTTP 适配器
- report     : 中文报告渲染
- cli        : 命令行入口（ask / repl / demo / selftest）

.. note::
    ``data/calibration_curve_simple.csv`` 是为演示与测试构造的**简化合成曲线**，
    不是 IntCal / Marine 真实曲线，输出不得用于真实考古断代。
"""

__version__ = "0.1.0"
