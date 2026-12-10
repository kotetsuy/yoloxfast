# YOLOX-Tiny 416×416

## ONNX 変換・量子化・NPU 用モデル作成

YOLOX-Tiny 416×416 は、公式 FP32 ONNX の `models/yolox_tiny.onnx` を出発点とする。

| 工程 | スクリプト | 入力と出力 |
| --- | --- | --- |
| A8W8・A16W8 量子化 | [benchmarks/build_yolox_npu.py](benchmarks/build_yolox_npu.py) の `quantize` | FP32 ONNX と校正データを入力し、`--precision a8w8` または `--precision a16w8` で QDQ ONNX を生成する |
| NPU 用 ONNX の作成 | 同じスクリプトの `compile` | A8W8・A16W8 は量子化済み ONNX、BF16 は元の FP32 ONNX を入力し、Ryzen AI の `EPContext` を埋め込んだ ONNX を生成する |

### YOLO26n の .pt から ONNX への変換

| 用途 | スクリプト | 入力と出力 |
| --- | --- | --- |
| 640×640 の NPU 向け変換元 | `~/yolofast/benchmarks/export_npu.py` | `models/yolo26n.pt` → `models/npu/yolo26n-640.onnx` |
| 448×448 の MIGraphX 用モデル | `~/yolofast/scripts/export_migraphx.sh` | `models/yolo26n.pt` → FP32 と FP16 の ONNX をそれぞれ直接出力 |

### YOLO26n の NPU 用 ONNX 作成

640×640 の FP32 ONNX は、`yoloxfast` で次の順に処理する。

1. 検出ヘッドの出力を分離する。 [benchmarks/prepare_npu_split.py](benchmarks/prepare_npu_split.py)
2. 校正画像を使って、分離済み ONNX を A16W8 に量子化する。README の実行例では `--per-channel` を指定する。 [benchmarks/quantize_npu.py](benchmarks/quantize_npu.py)
3. 量子化済み ONNX の入力を INT16 に変更し、入力量子化パラメータを JSON に保存する。 [benchmarks/prepare_npu_int16.py](benchmarks/prepare_npu_int16.py)

各工程の引数は [README.md の手順](README.md#手順) に記載している。448×448 のデモ用モデルは、`~/yolodemo/create_models.sh` が `~/yolodemo/scripts/prepare_models.py` の `export → split → quant → int16` を順に実行して生成する。

作業ディレクトリは `~/yoloxfast`、ベースは `yolofast_pub`。開発ホストは Ubuntu 26.04、NPU 開発は Ryzen AI Software 1.9.0 と Python 3.12、最終実行は Ryzen AI Software 1.8.0 と Python 3.12 を使う。GPU の検証対象は ROCm 10.2 とする。YOLOX の実行と評価に Ultralytics や PyTorch のインストールは不要。プロジェクトコードは Apache 2.0 で、SDK と画像はそれぞれの利用条件に従う。

## モデルと入出力

[公式の YOLOX-Tiny FP32 ONNX](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx) を `models/yolox_tiny.onnx` に置く。SHA-256 は `427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7`。

- 入力 `images` は FP32 NCHW `[1, 3, 416, 416]`。縦横比を保って縮尺を決め、左上に配置して右と下を 114 で埋める。画素は BGR、値域は 0–255。
- 出力は浮動小数点 `[1, 3549, 85]`。公式 ONNX と同じ未デコードの座標、objectness、COCO 80 クラスの順序を維持する。ホスト側で stride 8・16・32 の座標変換とクラス別 NMS を行う。
- 開発用の EP コンテキストは SDK 1.9.0 で生成する。BF16、A8W8、A16W8 いずれも上記の外部 I/O を維持した ONNX または EP コンテキスト ONNX を評価できる。外部 I/O が整数型、分割出力、デコード済み出力のモデルには、その形式に応じた取り込み処理が必要になる。

前処理はプレリリースの重み変更に対応する公式 main の実装に準拠する。 [0.1.1rc0 の変更記録](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) · [公式の前処理](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/data/data_augment.py)

## Ryzen AI Software 1.9.0 と 1.8.0 の差分

| 項目 | 1.9.0 開発 | 1.8.0 最終実行 |
| --- | --- | --- |
| Linux インストーラー | `ryzen_ai-1.9.0.tgz`。オプションの DEB 方式はプレビュー | `ryzen_ai-1.8.0.tgz` |
| 公式 Linux 手順に記載の XRT | 2.26.89 | 2.25.37 |
| 同手順に記載の amdxdna プラグイン | 2.26.260102.59 | 2.25.260102.56 |
| Python | 3.12.x、SDK 同梱の Vitis AI EP | 3.12.x、SDK 同梱の Vitis AI EP |
| CNN コンパイラ | 1.9 のリリースノートに CNN／Transformer のバグ修正と全般的な改善 | 1.8 のコンパイラと演算子配置で精度と性能を再測定 |
| 生成物 | `models/ryzenai-1.9.0/` に保存 | `models/ryzenai-1.8.0/` に再コンパイルした EP コンテキストと専用キャッシュを保存 |

AMD の 1.9 Linux 前提条件は Ubuntu 24.04 LTS。1.8 の Linux 手順も 24.04 向けドライバーパッケージを指定している。プロジェクト指定の Ubuntu 26.04 では、SDK ごとに `xrt-smi examine` と付属の `quicktest.py` を通し、対象 APU とドライバーの組み合わせを確認する。A16W8 の演算配置と速度は両 SDK の実機で測る。 [AMD Linux 1.9](https://ryzenai.docs.amd.com/en/latest/linux.html) · [AMD Linux 1.8](https://ryzenai.docs.amd.com/en/1.8/linux.html) · [AMD リリースノート](https://ryzenai.docs.amd.com/en/latest/relnotes.html)

### 1.8.0 向けの再コンパイル

1.8.0 の公式仕様には、`build_yolox_npu.py compile` が使う Vitis AI EP の設定と EP コンテキストの埋め込み機能がある。そのため、同じスクリプトを使う想定で、切り替えるのは SDK 同梱の Python 環境と `--output` の保存先。実機検証済みの SDK は 1.9.0。 [AMD 1.8.0 のコンパイルとデプロイ手順](https://ryzenai.docs.amd.com/en/1.8/modelrun.html)

- BF16 は元の FP32 ONNX `models/yolox_tiny.onnx` を入力にする。
- A8W8 と A16W8 は `models/ryzenai-1.9.0/` の Quark 量子化済み ONNX（`yolox_tiny_a8w8.onnx`、`yolox_tiny_a16w8.onnx`）を入力にする。まず既存の量子化済み ONNX を使い、コンパイラが受け付けない場合に量子化設定を見直す。
- 最終実行には 1.8.0 で生成した `*_ctx.onnx` を使う。`--output` を `models/ryzenai-1.8.0/` 配下に指定すると、キャッシュもその配下に作成される。

## 校正入力の作成

SDK の Python 3.12 環境に NumPy と OpenCV を用意する。COCO 評価には pycocotools も必要になる。NPU 環境の ONNX Runtime は SDK 同梱版を使う。CPU 専用の別環境には `requirements.txt` を使える。

```bash
cd ~/yoloxfast
python benchmarks/yolox_tiny.py calibration \
  --images ~/yolotest/calib_images ~/yolotest/calib2 \
  --output outputs/yolox-tiny-calibration
```

画像を SHA-256 で重複排除し、`manifest.json` と 1 枚ずつの FP32 NPY を保存する。校正リーダーはマニフェスト順に各 NPY を読み、`{"images": tensor}` を渡せる。校正データの作成とモデル変換は別工程で、再生成時は新しい出力ディレクトリを指定する。

## NPU向けの変換

A8W8 と A16W8 は AMD Quark 0.11.2 の同名プリセットで校正する。Quark 環境で次を実行する。

```bash
for precision in a8w8 a16w8; do
  python benchmarks/build_yolox_npu.py quantize \
    --model models/yolox_tiny.onnx --precision "$precision" \
    --calibration outputs/yolox-tiny-calibration/manifest.json \
    --output "models/ryzenai-1.9.0/yolox_tiny_${precision}.onnx"
done
```

SDK 1.9.0 の Python 環境に切り替え、各形式をコンパイルする。BF16 の入力には元の FP32 ONNX を渡し、SDK の BF16 コンパイラを使う。Linux で `libflexmlrt.so` が `libpython3.12.so.1.0` を見つけられない場合は、SDK の Python が使うライブラリディレクトリを `LD_LIBRARY_PATH` に追加する。EP コンテキストを ONNX に埋め込む。 [AMD のコンパイルとデプロイ手順](https://ryzenai.docs.amd.com/en/latest/modelrun.html)

```bash
python_lib=$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export LD_LIBRARY_PATH="$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

for precision in bf16 a8w8 a16w8; do
  model="models/ryzenai-1.9.0/yolox_tiny_${precision}.onnx"
  if [ "$precision" = bf16 ]; then model=models/yolox_tiny.onnx; fi
  python benchmarks/build_yolox_npu.py compile \
    --model "$model" --image ~/yolotest/calib2/c000.jpg \
    --output "models/ryzenai-1.9.0/yolox_tiny_${precision}_ctx.onnx"
done
```

## 精度と性能の測定

```bash
python benchmarks/yolox_tiny.py evaluate \
  --images ~/yolofast/datasets/coco/val2017 \
  --annotations ~/yolofast/datasets/coco/annotations/instances_val2017.json \
  --output results/yolox-tiny-fp32-coco.json
```

各候補でも `evaluate` に `--backend npu --model <変換済みONNX>` を指定し、COCO val2017 全 5,000 枚の AP@[.50:.95] と AP50 を FP32 基準と比較する。必要な Vitis AI EP 設定は `--ep-options` に JSON オブジェクトで渡せる。EP コンテキスト ONNX が外部ファイルを参照する場合は、生成時の相対パスを保つ。

```bash
mkdir -p results
python benchmarks/yolox_tiny.py benchmark --backend npu \
  --model models/ryzenai-1.9.0/yolox_tiny_a8w8_ctx.onnx \
  --image ~/yolotest/calib2/c000.jpg --warmup 100 --runs 1000 \
  --profile results/yolox-tiny-a8w8 --output results/yolox-tiny-a8w8.json
```

目標は `pipeline_fps` で 200 FPS（batch=1、平均 5 ms/枚以内）。メモリに読み込んだ画像の前処理、同期推論、座標変換、NMS を含める。画像の読み込みとセッション初期化は計測外。推論呼び出しだけの `inference_fps` も出力する。最終値の採取時はプロファイルを外し、画像、しきい値、スレッド数、電力設定を揃える。

NPU の検証ではコンパイルログに出る NPU サブグラフ数、ORT プロファイルの演算配置、XRT のデバイス認識を確認する。`--strict` は ORT の CPU EP へのグラフ分割を禁止する。Vitis AI EP 内部の CPU 実行はコンパイルログで別途確認する。GPU 比較では ROCm 10.2 環境に MIGraphX EP 対応 ORT を用意し、`--backend gpu` で同じ入出力を測定する。

## 確認結果

公式 FP32 ONNX を CPU で評価した結果、COCO val2017 全 5,000 枚で AP@[.50:.95] は 32.63%、AP50 は 49.99% だった。校正には `yolotest` の 2 ディレクトリから重複を除いた 82 枚を使用し、全テンソルの形状、型、値域を確認した。

SDK 1.9.0、ONNX Runtime 1.30.0、XRT 2.26.89 の環境で Strix Halo NPU を使用した。SDK 1.8.0 での実機動作と ROCm 10.2 での GPU 比較は未確認。

| 形式 | AP@[.50:.95] | FP32比 | AP50 | AP50のFP32比 | 前後処理込み FPS | 推論 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 CPU | 32.63% | 100% | 49.99% | 100% | — | — |
| BF16 NPU | 32.46% | 99.49% | 49.94% | 99.90% | 90.89 | 100.88 |
| A8W8 NPU | 28.56% | 87.54% | 46.86% | 93.74% | 100.18 | 107.23 |
| A16W8 NPU | 31.06% | 95.18% | 49.16% | 98.34% | 91.54 | 98.04 |

FP32 比は同じ COCO 評価で測った各 AP を FP32 の AP で割った値。コンパイルログには BF16 で 1 個、A8W8 と A16W8 でそれぞれ 2 個の NPU サブグラフの実行が記録された。FPS は `c000.jpg`、ウォームアップ 100 回、測定 1,000 回の結果。3 形式とも前後処理込み 200 FPS には達していない。生データは `results/ryzenai-1.9.0/`、EP コンテキストは `models/ryzenai-1.9.0/` に保存した。

BF16 の `vectorized` 設定では EP コンテキストの生成まで完了したが、実機の最初の推論で XRT が `ERT_CMD_STATE_TIMEOUT` を返した。表の BF16 は、SDK の既定設定で新たにコンパイルして実行した結果。失敗した試験設定は [yolox-bf16-vitisai-vectorized.json](configs/yolox-bf16-vitisai-vectorized.json) に記録した。
