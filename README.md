# 羊圈产羔识别（模拟训练）

冬天母羊在羊圈里产羔，人不能一直守着。这个项目想做到：**用几个摄像头看着整圈羊，哪只开始生、生完了、难产了，5 分钟之内告诉人。**

没有足够的真实录像，所以先在电脑里造一个尽量真实的羊圈，用它来训练和测试。

> **现在还不能用在真的羊圈里。** 模拟里的跟踪和判断已经不错，但第一版识别模型在真实照片上认不好羊羔。下面写了真实成绩，包括不好的。
>
> *English summary below.*

![长墙摄像头](docs/img/wallc1_002520.jpg)

| 屋顶，夜视 | 墙角，灯光 | 近处，正在分娩 |
|---|---|---|
| ![](docs/img/roofc1_006226.jpg) | ![](docs/img/cornerc0_002142.jpg) | ![](docs/img/s1e7p_011509.jpg) |

都是模拟画面，不是照片。短片：[分娩过程](docs/img/birth_film.mp4)，[骨骼和产道的模拟](docs/img/skeleton_birth.mp4)。

## 预告

- **会做实际的实验**：接下来会到真实的羊圈里装摄像头，看它在真的产羔季里能认出多少、漏掉多少、误报多少。成绩好坏都会写在这里。
- **会让整个系统简单部署**：目标是普通养羊户也能自己装好，接上摄像头和电脑，按说明做几步就能用，手机收提醒。

这两件事都还没做完，做好一步更新一步。

## 怎么做的

1. **分娩**：按论文里的尺寸做羊羔和母羊骨盆的骨骼模型，用物理引擎（MuJoCo）把羊羔推出来，包括顺产和七种难产。
2. **羊圈**：25 到 85 只母羊各自走动、吃草、喝水、休息，到时间就产羔。刚出生的羊羔是软的，会垂下来贴着地。
3. **画面**：用 Blender 渲染，再加上便宜摄像头的噪点、变形、夜视和灰尘。每只羊的框和 17 个关节自动标好。
4. **识别**：YOLO26 同时学框和关节，分五类：站着、卧着、侧躺、羊羔、身后露出的部分。
5. **跟踪**：所有摄像头一起认，每只羊一个号码，一直跟着。
6. **判断**：每只羊都有状态：生产中、难产、羊羔出来了、生产结束。

参数是论文里查到的，还是自己定的，都写在 [docs/参数来源.md](docs/参数来源.md)。

## 成绩（2026-12-26）

**在模拟羊圈里测跟踪和判断**：4 个羊圈各 5 小时，屋顶加四角的摄像头。这里没有用真的识别模型，而是用正确答案加上误差来代替；这些羊圈也用来调过程序，所以成绩偏好。

| 项目 | 结果 |
|---|---|
| 5 分钟内发现生产中 | 22 次里 22 次，最慢 164 秒 |
| 发现难产 | 4 次里 4 次，一般用力后 15 分钟左右 |
| 顺产被错报成难产 | 18 次里 2 次 |
| 5 小时后号码还对 | 80% 到 100% |

**第一次拿一段真实分娩的录像试判断规则，没有通过**：真实的母羊侧躺的时间比模拟里短得多，只靠侧躺时没有报"生产中"；加上"用力"的信号后，又错报成难产。所以上面这张表只说明模拟里的情况，规则还要按真实录像改。

**真实照片考试**：127 张公开的真实画面，第一版模型（只用 1257 张模拟画面训练）。

| 项目 | 没训练过的现成模型 | 第一版 |
|---|---|---|
| 83 只羊羔里找到 | 25 | **9，更差** |
| 75 张没有羊羔的画面里认错 | 26 | 19 |
| 羊舍顶上拍的 349 只大羊里找到 | 26 | **264** |

羊羔认不好的主要原因：训练画面都是从高处拍的，羊羔很小；考试照片多是近处平拍的。新一版加了近处画面，正在训练。

## 怎么用

需要 Ubuntu 22.04 以上、[uv](https://docs.astral.sh/uv/)，渲染和训练最好有 NVIDIA 显卡。

```bash
bash tools/setup.sh                                   # 装 Blender、Python 环境，下载地面和墙的贴图
.venv/bin/python src/make_train.py 1 2 demo           # 模拟 2 个羊圈，挑出要拍的时刻
bash src/render_all.sh demo                           # 渲染
.venv/bin/python src/post.py runs/demo/raw runs/demo/ds   # 变成摄像头画面和标注
SETS=demo VAL=demo bash src/train.sh first 40 yolo26s-pose.pt bones 4 960   # 训练（这样只是试流程，正式训练要另外准备检查用的画面）
```

只想试跟踪和状态判断，不用显卡，也不用渲染：

```bash
.venv/bin/python src/pen_sim.py 7 0.5 runs/test           # 模拟一个羊圈半小时
.venv/bin/python src/night.py runs/test.npz fps=2         # 所有摄像头一起跟踪每只羊，要几分钟
.venv/bin/python src/herd_test.py runs/test.npz show=1    # 和正确答案比
```

其他程序的用法写在各自文件的开头。

**没有放进来的**：真实照片和录像（版权属于各自作者），以及训练好的模型（等能认好羊羔再放）。

## 许可

- 程序：[AGPL-3.0](LICENSE)，因为训练用到的 Ultralytics YOLO 是这个许可。
- 羊的模型和用它渲染的画面：CC BY 4.0，要写明原作者，见 [ATTRIBUTION.md](ATTRIBUTION.md)。

这不是兽医建议。遇到难产请找兽医。

---

## English summary

Goal: a few barn cameras watch a whole pen and report within five minutes which ewe has started lambing, has finished, or is in trouble. Real footage is scarce, so the pen is simulated: a musculoskeletal birth simulation (MuJoCo, normal births and seven kinds of difficult ones), 25 to 85 ewes with their own behaviour, Blender rendering with cheap-camera effects, and automatic boxes plus 17 joints. YOLO26 learns boxes and joints, all cameras together keep one number per ewe, and a rule-based register follows the state of each ewe.

**Not ready for a real barn.** With simulated detections (truth plus errors, on pens also used for tuning) lambing was reported within 5 minutes in 22 of 22 cases, 4 of 4 difficult births were found, and 2 of 18 normal births were wrongly called difficult. On 127 real pictures the first detector found only 9 of 83 lambs, worse than an untrained open-vocabulary model (25 of 83), although it found 264 of 349 adult sheep seen from barn roofs (26 of 349 without training). The next version adds close-up views. **A first try of the state rules on a recording of one real birth failed**: the real ewe lay on her side far less than the simulated ones, so lambing was not reported without a pushing signal, and was wrongly called difficult with it. The rules still have to be adapted to real recordings.

**Coming next:** real experiments in a real lambing pen, with the results published here whether good or bad, and a version of the whole system that is simple to deploy. Neither is finished yet.

Code: AGPL-3.0. Animal models and renders: CC BY 4.0, see [ATTRIBUTION.md](ATTRIBUTION.md). Real pictures and trained weights are not included. This is not veterinary advice.
