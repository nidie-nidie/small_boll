# 小球逃离圆环

这是独立的小球逃离圆环项目。一个小球在旋转开口圆环中真实碰撞，从每一层的缺口逐层逃出，支持成功和倒计时失败两种结算。

从本目录运行：

```powershell
.\run.ps1
```

默认输出文件为 `outputs/ring_escape_video/ring_escape_30s_2k90.mp4`。

使用失真音乐版本：

```powershell
python work\ring_escape_video\music_escape.py
```

验证成片和物理结果：

```powershell
python work\ring_escape_video\verify_sample.py outputs\ring_escape_video\ring_escape_30s_2k90.mp4
python -m pytest work\ring_escape_video\test_ring_escape_physics.py -q
```

输出、模拟缓存、音频和分段视频都保存在本项目目录内。

