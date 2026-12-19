# Small Ball Video Projects

工作区包含两个可以独立运行的项目。两个项目各自拥有源码、资源、运行依赖和输出目录，项目之间没有导入关系。

## 小球下落竞赛

目录：[small_ball_fall](small_ball_fall)

```powershell
Set-Location small_ball_fall
.\run.ps1
```

准备物理状态和音频而暂不渲染视频：

```powershell
.\run.ps1 --stage prepare
```

验证准备结果：

```powershell
python work/verify_race.py
```

## 小球逃离圆环

目录：[small_ball_escape](small_ball_escape)

```powershell
Set-Location small_ball_escape
.\run.ps1
```

验证成片和物理结果：

```powershell
python work/ring_escape_video/verify_sample.py outputs/ring_escape_video/ring_escape_30s_2k90.mp4
python -m pytest work/ring_escape_video/test_ring_escape_physics.py -q
```

两个项目都默认使用 2K 竖屏和 90 FPS。生成视频、物理缓存、分段视频和日志都会写入各自项目目录，不会写入另一个项目。

