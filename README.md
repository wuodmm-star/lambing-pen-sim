# 羊圈产羔识别 ・ 羊の分娩みまもり ・ Lambing Watch

**[中文](#中文) ・ [日本語](#日本語) ・ [English](#english)**

![pen](docs/img/wallc1_002520.jpg)

| 屋顶，夜视 ・ 天井、夜間 ・ roof, night vision | 墙角，灯光 ・ 隅、照明 ・ corner, lamp light | 近处，正在分娩 ・ 近く、分娩中 ・ close up, giving birth |
|---|---|---|
| ![](docs/img/roofc1_006226.jpg) | ![](docs/img/cornerc0_002142.jpg) | ![](docs/img/s1e7p_011509.jpg) |

都是模拟画面，不是照片。・ すべてシミュレーションの画像で、写真ではありません。・ All pictures are simulated, not photographs.

短片 ・ 動画 ・ films: [分娩过程 ・ 分娩の様子 ・ a birth](docs/img/birth_film.mp4), [骨骼和产道 ・ 骨格と産道 ・ skeleton and birth canal](docs/img/skeleton_birth.mp4)

| | 预告 ・ 予告 ・ Coming next |
|---|---|
| 中文 | **会做实际的实验**：到真实的羊圈里装摄像头，成绩好坏都公布。<br>**会让整个系统简单部署**：普通养羊户也能自己装好。<br>**会从底层优化**：让它在手机或很便宜的设备上也能跑。 |
| 日本語 | **実際の羊舎で実験します**：本物の羊舎にカメラを付けて試し、良い結果も悪い結果も公開します。<br>**システム全体を簡単に導入できるようにします**：ふつうの羊農家が自分で設置できることを目指します。<br>**土台から軽くします**：スマートフォンやとても安い機器でも動くようにします。 |
| English | **Real experiments**: cameras in a real lambing pen, with good and bad results published here.<br>**Simple deployment of the whole system**: an ordinary sheep farmer should be able to set it up alone.<br>**Optimised from the ground up**: it should run on a phone or on very cheap hardware. |

---

## 中文

冬天母羊在羊圈里产羔，人不能一直守着。这个项目想做到：**用几个摄像头看着整圈羊，哪只开始生、生完了、难产了，5 分钟之内告诉人。**

没有足够的真实录像，所以先在电脑里造一个尽量真实的羊圈，用它来训练和测试。

> **现在还不能用在真的羊圈里。** 模拟里的跟踪和判断已经不错，但第一版识别模型在真实照片上认不好羊羔，判断规则在一段真实录像上也没有通过。下面写了真实成绩，包括不好的。

### 预告

- **会做实际的实验**：接下来会到真实的羊圈里装摄像头，看它在真的产羔季里能认出多少、漏掉多少、误报多少。成绩好坏都会写在这里。
- **会让整个系统简单部署**：目标是普通养羊户也能自己装好，接上摄像头和电脑，按说明做几步就能用，手机收提醒。
- **会从底层优化，在手机或很便宜的设备上也能跑**：现在要同时看很多个摄像头，还需要一台带较好显卡的电脑。以后会把模型和计算量压小，让便宜的设备也带得动。

这三件事都还没做完，做好一步更新一步。

### 怎么做的

1. **分娩**：按论文里的尺寸做羊羔和母羊骨盆的骨骼模型，用物理引擎（MuJoCo）把羊羔推出来，包括顺产和七种难产。
2. **羊圈**：25 到 85 只母羊各自走动、吃草、喝水、休息，到时间就产羔。刚出生的羊羔是软的，会垂下来贴着地。
3. **画面**：用 Blender 渲染，再加上便宜摄像头的噪点、变形、夜视和灰尘。每只羊的框和 17 个关节自动标好。
4. **识别**：YOLO26 同时学框和关节，分五类：站着、卧着、侧躺、羊羔、身后露出的部分。
5. **跟踪**：所有摄像头一起认，每只羊一个号码，一直跟着。
6. **判断**：每只羊都有状态：生产中、难产、羊羔出来了、生产结束。

参数是论文里查到的，还是自己定的，都写在 [docs/参数来源.md](docs/参数来源.md)。

### 成绩（2026-12-26）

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

### 怎么用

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

### 许可

- 程序：[AGPL-3.0](LICENSE)，因为训练用到的 Ultralytics YOLO 是这个许可。
- 羊的模型和用它渲染的画面：CC BY 4.0，要写明原作者，见 [ATTRIBUTION.md](ATTRIBUTION.md)。

这不是兽医建议。遇到难产请找兽医。

---

## 日本語

冬の羊舎では分娩が続きますが、人がずっと見張っていることはできません。このプロジェクトの目標は、**数台のカメラで羊舎全体を見て、どの羊が産み始めたか、産み終わったか、難産になっているかを 5 分以内に人へ知らせること**です。

本物の映像が足りないため、まずコンピューターの中にできるだけ本物に近い羊舎を作り、それで学習とテストをしています。

> **まだ本物の羊舎では使えません。** シミュレーションの中では追跡と判定がかなりできるようになりましたが、最初の認識モデルは本物の写真で子羊をうまく見つけられず、判定ルールも本物の分娩映像 1 本で失敗しました。悪い結果も含めて、下にそのまま書いています。

### 予告

- **実際の羊舎で実験します**：これから本物の羊舎にカメラを付け、実際の分娩シーズンで、いくつ見つけられたか、いくつ見逃したか、誤報がいくつあったかを調べます。結果は良くても悪くてもここに書きます。
- **システム全体を簡単に導入できるようにします**：ふつうの羊農家が自分で設置できることが目標です。カメラとパソコンをつなぎ、説明どおりに数ステップ進めれば使えて、スマートフォンに知らせが届く形を目指します。
- **土台から軽くして、スマートフォンやとても安い機器でも動くようにします**：いまは多くのカメラを同時に見るために、性能の良いグラフィックボードを積んだパソコンが必要です。モデルと計算量を小さくして、安い機器でも動くことを目指します。

3 つとも、まだ完成していません。進むたびに更新します。

### しくみ

1. **分娩**：論文の寸法をもとに子羊と母羊の骨盤の骨格モデルを作り、物理エンジン（MuJoCo）で子羊を押し出します。正常な分娩と 7 種類の難産があります。
2. **羊舎**：25〜85 頭の母羊がそれぞれ歩き、食べ、飲み、休み、時期が来ると出産します。生まれたばかりの子羊は柔らかく、だらりと地面に横たわります。
3. **画像**：Blender で描画し、安価なカメラのノイズ、ゆがみ、夜間撮影、ほこりを加えます。羊ごとの枠と 17 か所の関節は自動で記録されます。
4. **認識**：YOLO26 が枠と関節を同時に学びます。分類は 5 つです：立っている、伏せている、横倒し、子羊、後ろから出ている部分。
5. **追跡**：すべてのカメラを合わせて見分け、1 頭に 1 つの番号を付けて追い続けます。
6. **判定**：どの羊にも状態があります：分娩中、難産、子羊が出た、分娩終了。

どの数値が論文によるもので、どれを自分で決めたかは [docs/parameters.ja.md](docs/parameters.ja.md) にあります。

### 結果（2026-12-26）

**シミュレーションの羊舎での追跡と判定**：4 つの羊舎で各 5 時間、カメラは天井と四隅。ここでは本物の認識モデルを使わず、正解に誤差を加えたもので代用しています。また、これらの羊舎はプログラムの調整にも使ったため、結果は良めに出ています。

| 項目 | 結果 |
|---|---|
| 5 分以内に分娩中と分かった | 22 回中 22 回、最も遅くて 164 秒 |
| 難産を見つけた | 4 回中 4 回、いきみ始めてから 15 分ほど |
| 正常な分娩を難産と誤報 | 18 回中 2 回 |
| 5 時間後も番号が正しい | 80〜100 % |

**本物の分娩映像 1 本で判定ルールを初めて試したところ、失敗しました**：本物の母羊が横倒しになっている時間はシミュレーションよりずっと短く、横倒しだけでは「分娩中」と知らせられませんでした。いきみの信号を加えると、今度は誤って難産と知らせました。上の表はシミュレーションの中だけの結果で、ルールは本物の映像に合わせて直す必要があります。

**本物の写真でのテスト**：公開されている本物の画像 127 枚、最初のモデル（シミュレーション画像 1257 枚だけで学習）。

| 項目 | 学習していない既成モデル | 最初のモデル |
|---|---|---|
| 子羊 83 頭のうち見つけた数 | 25 | **9、悪化** |
| 子羊のいない 75 枚での間違い | 26 | 19 |
| 羊舎の天井から撮った大人の羊 349 頭のうち見つけた数 | 26 | **264** |

子羊を見つけられない主な理由：学習用の画像は高い所から撮ったものばかりで子羊が小さく、テストの写真は近くから水平に撮ったものが多いためです。次の版では近くからの画像を加え、いま学習中です。

### 使い方

Ubuntu 22.04 以降と [uv](https://docs.astral.sh/uv/) が必要です。描画と学習には NVIDIA のグラフィックボードがあると便利です。

```bash
bash tools/setup.sh                                   # Blender と Python 環境を入れ、地面と壁の画像を取得
.venv/bin/python src/make_train.py 1 2 demo           # 羊舎を 2 つシミュレーションし、撮る瞬間を選ぶ
bash src/render_all.sh demo                           # 描画
.venv/bin/python src/post.py runs/demo/raw runs/demo/ds   # カメラらしい画像と正解データにする
SETS=demo VAL=demo bash src/train.sh first 40 yolo26s-pose.pt bones 4 960   # 学習（これは手順の確認用。本番では確認用の画像を別に用意する）
```

追跡と判定だけを試すなら、グラフィックボードも描画も要りません：

```bash
.venv/bin/python src/pen_sim.py 7 0.5 runs/test           # 羊舎を 30 分ぶんシミュレーション
.venv/bin/python src/night.py runs/test.npz fps=2         # 全カメラで 1 頭ずつ追跡（数分かかる）
.venv/bin/python src/herd_test.py runs/test.npz show=1    # 正解と比べる
```

ほかのプログラムの使い方は、それぞれのファイルの先頭にあります。

**入れていないもの**：本物の写真と映像（権利は各作者にあります）、学習済みモデル（子羊をきちんと見つけられるようになったら公開します）。

### ライセンス

- プログラム：[AGPL-3.0](LICENSE)。学習に使う Ultralytics YOLO がこのライセンスのためです。
- 羊のモデルと、それを使って描画した画像：CC BY 4.0。原作者の表示が必要です。[ATTRIBUTION.md](ATTRIBUTION.md) を見てください。

これは獣医師の助言ではありません。難産のときは獣医師に相談してください。

---

## English

In winter, ewes give birth in the barn and nobody can stand there all the time. The goal of this project: **a few cameras watch the whole pen and tell a person within 5 minutes which ewe has started lambing, has finished, or is in trouble.**

There is not enough real footage, so a pen that is as realistic as possible is built in the computer first and used for training and testing.

> **Not ready for a real barn yet.** Tracking and judging work fairly well in the simulation, but the first detector is poor at finding lambs in real photographs, and the rules failed on one recording of a real birth. The honest numbers are below, the bad ones included.

### Coming next

- **Real experiments**: cameras will be put up in a real pen to see how many births are found, missed and falsely reported in a real lambing season. The results will be written here whether they are good or bad.
- **Simple deployment of the whole system**: an ordinary sheep farmer should be able to set it up alone, by connecting the cameras and a computer and following a few steps, with messages arriving on the phone.
- **Optimised from the ground up, to run on a phone or very cheap hardware**: watching many cameras at once still needs a computer with a good graphics card today. The model and the amount of computing will be made much smaller so that cheap devices can cope.

None of the three is finished yet. This page is updated with every step.

### How it works

1. **Birth**: skeleton models of the lamb and the ewe's pelvis with sizes from papers; a physics engine (MuJoCo) pushes the lamb out. Normal births and seven kinds of difficult ones.
2. **Pen**: 25 to 85 ewes walk, eat, drink and rest on their own and give birth when it is time. A newborn lamb is limp and sags onto the ground.
3. **Pictures**: rendered with Blender, then given the noise, distortion, night vision and dust of cheap cameras. The box and 17 joints of every animal are labelled automatically.
4. **Detection**: YOLO26 learns boxes and joints together, in five classes: standing, lying, flat on the side, lamb, and parts showing at the rear.
5. **Tracking**: all cameras work together, and every ewe keeps one number.
6. **Judging**: every ewe has a state: giving birth, difficult birth, lamb is out, birth finished.

Which numbers come from papers and which were chosen by the author: [docs/parameters.en.md](docs/parameters.en.md).

### Results (2026-12-26)

**Tracking and judging in simulated pens**: 4 pens of 5 hours each, cameras on the roof and in the four corners. The real detector is not used here; the true answer plus errors stands in for it. These pens were also used for tuning, so the numbers are on the good side.

| | Result |
|---|---|
| Birth reported within 5 minutes | 22 of 22, slowest 164 seconds |
| Difficult births found | 4 of 4, usually about 15 minutes after pushing began |
| Normal births wrongly called difficult | 2 of 18 |
| Numbers still right after 5 hours | 80 % to 100 % |

**The first try of the rules on a recording of one real birth failed**: the real ewe lay flat on her side far less than the simulated ones, so lying alone did not trigger a message, and with a pushing signal added the birth was wrongly called difficult. The table above only describes the simulation; the rules still have to be adapted to real recordings.

**Test on real photographs**: 127 public real pictures, first model (trained on 1257 simulated pictures only).

| | Ready-made model without training | First version |
|---|---|---|
| Lambs found, of 83 | 25 | **9, worse** |
| Pictures without a lamb judged wrongly, of 75 | 26 | 19 |
| Adult sheep seen from barn roofs found, of 349 | 26 | **264** |

Main reason for the missed lambs: the training pictures were all taken from high up, with very small lambs, while most test pictures are close and at eye level. The next version adds close views and is being trained now.

### How to use it

You need Ubuntu 22.04 or newer and [uv](https://docs.astral.sh/uv/). An NVIDIA graphics card helps for rendering and training.

```bash
bash tools/setup.sh                                   # installs Blender and the Python environments, downloads ground and wall textures
.venv/bin/python src/make_train.py 1 2 demo           # simulates 2 pens and picks the moments to photograph
bash src/render_all.sh demo                           # renders
.venv/bin/python src/post.py runs/demo/raw runs/demo/ds   # camera look and labels
SETS=demo VAL=demo bash src/train.sh first 40 yolo26s-pose.pt bones 4 960   # trains (this only tries out the steps; use separate check pictures for real training)
```

To try only tracking and judging, without a graphics card and without rendering:

```bash
.venv/bin/python src/pen_sim.py 7 0.5 runs/test           # simulates one pen for half an hour
.venv/bin/python src/night.py runs/test.npz fps=2         # all cameras follow every ewe, takes a few minutes
.venv/bin/python src/herd_test.py runs/test.npz show=1    # compares with the true answer
```

How to use the other programs is written at the top of each file.

**Not included**: real photographs and recordings (they belong to their authors) and trained models (they will follow once lambs are found reliably).

### Licence

- Programs: [AGPL-3.0](LICENSE), because Ultralytics YOLO, used for training, has this licence.
- Animal models and pictures rendered with them: CC BY 4.0, credit the original authors, see [ATTRIBUTION.md](ATTRIBUTION.md).

This is not veterinary advice. Call a vet for a difficult birth.
