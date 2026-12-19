# 小球下落竞赛

这是独立的小球下落项目。多个小球在八个连续机关关卡中真实碰撞下落，当前最靠下的小球决定播放的歌曲。

从本目录运行：

```powershell
.\run.ps1
```

只准备物理状态和音频：

```powershell
.\run.ps1 --stage prepare
python work\verify_race.py
```

只根据已经准备的状态渲染：

```powershell
.\run.ps1 --stage render
```

输出文件为 `outputs/album_marble_pastel_2k_90fps.mp4`。歌曲、专辑图片和来源记录保存在 `work/assets`。运行产生的状态缓存和日志保存在 `work`，成片保存在 `outputs`。

