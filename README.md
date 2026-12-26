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

> **现在还不能用在真的羊圈里。** 模拟里的跟踪和判断已经不错，但在真实照片上还有近一半羊羔认不出，判断规则也只在一段真实录像上试过。下面写了真实成绩，包括不好的。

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

### 成绩（2026-12-27）

**在模拟羊圈里测跟踪和判断**：6 个羊圈各 5 小时，屋顶加四角的摄像头。这里没有用真的识别模型，而是用正确答案加上误差来代替，并且假定母羊用力时有 60% 的画面认得出，这一点还没有在真实画面上证明；这些羊圈也用来调过程序，所以成绩偏好。

| 项目 | 结果 |
|---|---|
| 5 分钟内发现生产中 | 33 次里 33 次，最慢 164 秒 |
| 发现难产 | 6 次里 6 次，但要到开始用力后 37 到 51 分钟，太晚 |
| 顺产被错报成难产 | 27 次里 0 次 |
| 5 小时后号码还对 | 80% 到 100% |

**如果"用力"认不出，或者常常认错**：同样这 6 个羊圈，30 只母羊里有 29 只会过早报"生产中"，每晚约 14 条多余的消息。认准"用力"的部分还没有做出来，这是除羊羔以外最大的缺口。

**一段真实分娩的录像**（同一只羊，生了两只）：第一次试，没有通过，因为真实的母羊反复起卧，每次侧躺的时间比模拟里短得多。按这段录像改过规则后，两次分娩都在羊羔出来之前报了"生产中"，也没有错报难产。但规则就是照它改的，羊的姿势也是人看着标的，所以这不算独立的证明。

**真实照片考试**：127 张公开的真实画面。第一、二版只用模拟画面训练；第三版又加了甘肃一个产羔棚的 1431 张真实照片。

| 项目 | 没训练过的现成模型 | 第一版，1257 张 | 第二版，2675 张 | 第三版，再加 1431 张真实照片 |
|---|---|---|---|---|
| 83 只羊羔里找到 | 25 | 9 | **46** | 38 |
| 75 张没有羊羔的画面里认错 | 26 | 19 | 16 | 16 |
| 羊舍顶上拍的 349 只大羊里找到 | 26 | 264 | 295 | **314** |

第一版认不好羊羔，是因为训练画面都从高处拍，羊羔很小，而考试照片多是近处平拍的；第二版加了近处画面，就好了很多。第三版加了一个羊棚的真实照片，别处的羊羔反而认得少了。仍有近一半羊羔认不出，还不够用。

**换一个地方，第二版就差很多**：甘肃一个产羔棚的 183 张照片里有 45 只羊羔，只找到 8 到 13 只，还有 20 到 69 张照片认出了不存在的羊羔（随画面大小变化）。上面那段真实分娩录像抽出 320 张画面，只有 3 到 14 张找到了母羊。

**在新羊圈标几张照片，帮助很大**：同一段分娩录像，前 50 分钟里标 10 张用来学，后面的 40 张画面用来考。

| 项目 | 第三版直接用 | 第三版加 10 张标注 | 没见过模拟画面的普通模型加 10 张标注 |
|---|---|---|---|
| 40 张里找到母羊 | 5 | **37** | 34 |
| 29 只羊羔里找到 | 5 | **22** | 19 |
| 27 张里认错羊羔 | 0 | 0 | 2 |

这里学的和考的是同一个羊圈、同一只母羊、同一个摄像头，每组也只训练了一次，所以只说明方向，不能当作大羊圈里的成绩。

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

> **まだ本物の羊舎では使えません。** シミュレーションの中では追跡と判定がかなりできるようになりましたが、本物の写真ではまだ子羊の半分近くを見つけられず、判定ルールも本物の映像 1 本でしか試していません。悪い結果も含めて、下にそのまま書いています。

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

### 結果（2026-12-27）

**シミュレーションの羊舎での追跡と判定**：6 つの羊舎で各 5 時間、カメラは天井と四隅。ここでは本物の認識モデルを使わず、正解に誤差を加えたもので代用しています。母羊がいきんでいる画像の 60 % で、それを認識できると仮定していますが、本物の画像ではまだ確かめていません。また、これらの羊舎はプログラムの調整にも使ったため、結果は良めに出ています。

| 項目 | 結果 |
|---|---|
| 5 分以内に分娩中と分かった | 33 回中 33 回、最も遅くて 164 秒 |
| 難産を見つけた | 6 回中 6 回、ただし、いきみ始めてから 37〜51 分後で遅すぎる |
| 正常な分娩を難産と誤報 | 27 回中 0 回 |
| 5 時間後も番号が正しい | 80〜100 % |

**いきみを認識できない、または、よく間違える場合**：同じ 6 つの羊舎で、母羊 30 頭のうち 29 頭で「分娩中」の知らせが早すぎ、一晩に約 14 件の余計な知らせが出ます。いきみを正しく認識する部分はまだできておらず、子羊の認識と並ぶ最大の課題です。

**本物の分娩映像 1 本**（同じ羊が 2 頭を出産）：最初の試験は失敗でした。本物の母羊は何度も寝起きし、1 回の横倒しの時間がシミュレーションよりずっと短かったためです。この映像に合わせてルールを直すと、2 回とも子羊が出る前に「分娩中」と知らせ、難産の誤報もありませんでした。ただし、ルールはこの映像に合わせて直したもので、羊の姿勢も人が見て記録したため、独立した証明にはなりません。

**本物の写真でのテスト**：公開されている本物の画像 127 枚。第 1 版と第 2 版はシミュレーション画像だけで学習しました。第 3 版では、甘粛省のある分娩用の羊舎の本物の写真 1431 枚を加えました。

| 項目 | 学習していない既成モデル | 第 1 版、1257 枚 | 第 2 版、2675 枚 | 第 3 版、本物の写真 1431 枚を追加 |
|---|---|---|---|---|
| 子羊 83 頭のうち見つけた数 | 25 | 9 | **46** | 38 |
| 子羊のいない 75 枚での間違い | 26 | 19 | 16 | 16 |
| 羊舎の天井から撮った大人の羊 349 頭のうち見つけた数 | 26 | 264 | 295 | **314** |

第 1 版が子羊を見つけられなかったのは、学習用の画像が高い所から撮ったものばかりで子羊が小さく、テストの写真は近くから水平に撮ったものが多かったためです。第 2 版では近くからの画像を加え、大きく良くなりました。第 3 版では 1 つの羊舎の本物の写真を加えましたが、ほかの場所の子羊はかえって見つけにくくなりました。それでも子羊の半分近くを見つけられず、まだ実用にはなりません。

**場所が変わると、第 2 版の成績は大きく下がります**：甘粛省のある分娩用の羊舎の写真 183 枚では、子羊 45 頭のうち 8〜13 頭しか見つけられず、20〜69 枚で、いない子羊を見つけたと間違えました（画像の大きさで変わります）。上の本物の分娩映像から取った 320 枚では、母羊を見つけたのは 3〜14 枚だけでした。

**新しい羊舎の写真に数枚だけ印を付けると、大きく良くなります**：同じ分娩映像の最初の 50 分から 10 枚に印を付けて学習し、その後の 40 枚でテストしました。

| 項目 | 第 3 版をそのまま使用 | 第 3 版に印付き 10 枚を追加 | シミュレーション画像を見ていない普通のモデルに印付き 10 枚を追加 |
|---|---|---|---|
| 40 枚のうち母羊を見つけた数 | 5 | **37** | 34 |
| 子羊 29 頭のうち見つけた数 | 5 | **22** | 19 |
| 27 枚のうち子羊を間違えた数 | 0 | 0 | 2 |

学習とテストは同じ羊舎、同じ母羊、同じカメラで、学習も各 1 回だけです。方向を示すだけで、大きな羊舎での成績とは言えません。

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

> **Not ready for a real barn yet.** Tracking and judging work fairly well in the simulation, but in real photographs nearly half of the lambs are still missed, and the rules have been tried on only one real recording. The honest numbers are below, the bad ones included.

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

### Results (2026-12-27)

**Tracking and judging in simulated pens**: 6 pens of 5 hours each, cameras on the roof and in the four corners. The real detector is not used here; the true answer plus errors stands in for it, and it is assumed that pushing is recognised in 60 % of the pictures in which a ewe pushes, which has not been shown on real pictures yet. These pens were also used for tuning, so the numbers are on the good side.

| | Result |
|---|---|
| Birth reported within 5 minutes | 33 of 33, slowest 164 seconds |
| Difficult births found | 6 of 6, but only 37 to 51 minutes after pushing began, which is too late |
| Normal births wrongly called difficult | 0 of 27 |
| Numbers still right after 5 hours | 80 % to 100 % |

**If pushing is not recognised, or is often mistaken**: in the same 6 pens, 29 of 30 ewes are reported as giving birth too early, with about 14 needless messages per night. Recognising pushing reliably has not been built yet; next to the lambs it is the biggest gap.

**One real recording** (one ewe giving birth to two lambs): the first try failed, because the real ewe got up and lay down again and again and stayed on her side for much shorter times than the simulated ones. After the rules were changed to fit this recording, both births were reported before the lamb came out, with no false report of a difficult birth. But the rules were changed using this very recording, and a person read the postures, so it is not independent proof.

**Test on real photographs**: 127 public real pictures. The first and second versions were trained on simulated pictures only; the third adds 1431 real photographs from one lambing shed in Gansu, China.

| | Ready-made model without training | First version, 1257 pictures | Second version, 2675 pictures | Third version, plus 1431 real photographs |
|---|---|---|---|---|
| Lambs found, of 83 | 25 | 9 | **46** | 38 |
| Pictures without a lamb judged wrongly, of 75 | 26 | 19 | 16 | 16 |
| Adult sheep seen from barn roofs found, of 349 | 26 | 264 | 295 | **314** |

The first version missed the lambs because its training pictures were all taken from high up, with very small lambs, while most test pictures are close and at eye level. The second version adds close views and is much better. The third version adds real photographs from one shed, and finds fewer lambs in other places. Nearly half of the lambs are still missed, which is not good enough.

**In other places the second version does much worse**: in 183 photographs from a lambing shed in Gansu, China, it found only 8 to 13 of 45 lambs and saw a lamb that was not there in 20 to 69 of the pictures (depending on picture size). In 320 pictures taken from the real birth recording above, it found the ewe in only 3 to 14.

**Marking a few pictures from the new pen helps a lot**: 10 pictures from the first 50 minutes of the same birth recording were marked and used for training; 40 later pictures were the test.

| | Third version as it is | Third version plus 10 marked pictures | Ordinary model that never saw the simulation, plus 10 marked pictures |
|---|---|---|---|
| Ewe found, of 40 pictures | 5 | **37** | 34 |
| Lambs found, of 29 | 5 | **22** | 19 |
| Pictures with a wrong lamb, of 27 | 0 | 0 | 2 |

Training and test show the same pen, the same ewe and the same camera, and each model was trained only once. This shows a direction; it is not a result for a large pen.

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
