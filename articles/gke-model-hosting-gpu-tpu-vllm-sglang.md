---
title: "vLLM や SGLang を使えば GKE でのモデルホスティングは GPU と TPU でそんなに変わらない"
emoji: "😺"
type: "tech" # tech: 技術記事 / idea: アイデア
topics: ["googlecloud", "gke", "tpu", "vllm", "sglang"]
publication_name: "google_cloud_jp"
published: false
---

[Google Cloud Japan Advent Calendar 2026](https://zenn.dev/google_cloud_jp/articles/gcj-advent-calendar-2026) の 17 日目の記事です。

本日のテーマは Google Kubernetes Engine (GKE) 上で TPU を使ってモデルをホストしてみようという話です。GKE 上で LLM をホストする場合は vLLM や SGLang を NVIDIA GPU 上で動かす構成が一般的かと思います。TPU でもモデルホスティングはできますが、既存コードを JAX に書き直さなければいけない、GPU 用に作った運用を別で組み直すことになるといったイメージを持たれていることもまだまだ多いように思います。

実際に少し前まではそういう側面もありましたが、TorchTPU や推論エンジン側の対応が進んだことでモデルをホストして API を立てるだけであれば GPU と TPU でやることは思ったほど変わらなくなってきています。本記事では、まず TorchTPU の登場前後で TPU の扱いやすさがどう変わったのかを軽く紹介し、GKE 上での vLLM のマニフェスト比較や TPU / GPU の使い分けの考え方を整理してみます。なお、本記事ではパフォーマンスを最適化するためのパラメータ チューニングやベンチマーク比較は扱いません。

# tl;dr

- TorchTPU の登場によって PyTorch ベースのまま TPU を扱いやすくなり、vLLM や SGLang といった推論エンジン経由で GPU に近い感覚でモデルをホストできるようになった
- 単一ホストに収まるモデルを GKE 上の vLLM でホストする場合、GPU と TPU で書き換えるのは主にコンテナ イメージ、resources、nodeSelector の 3 箇所くらいで済む
- GPU はエコシステムの広さや新モデル対応の速さ、TPU は主要オープンモデルの定常的なサービングや並列スケールに強みがあり、同じ GKE クラスタ上で使い分けることもできる

# TorchTPU で変わった TPU の使い勝手

そもそも TPU がなんとなく取っつきにくいと感じられる一番の理由はハードウェアそのものよりもソフトウェア スタックの違いだと思っています。これまで TPU を利用する場合は大きく分けて JAX ベースのフレームワーク (MaxText など) を使うか、PyTorch/XLA を挟んで PyTorch コードを動かすかでした。

JAX を使うことで高い性能を出しやすく、大規模な学習や Google 社内外での豊富な実績を活かせるという大きな強みがあります (この点は今でも変わらないので JAX は引き続きおすすめの方法のひとつです)。ただし、普段 PyTorch と Hugging Face を中心に開発している方々からすると JAX へ改修するのはコストがかかります。また PyTorch/XLA もパフォーマンスの観点で課題が生じたり PyTorch の新機能にリアルタイムに追従できなかったり、GPU の延長で気軽に試すには少しクセがありました。

このあたりの状況を変えたのが、2026 年 10 月に OSS で公開された [TorchTPU](https://github.com/google-pytorch/torch_tpu) です。Google と Meta の PyTorch チームが共同開発しているもので、従来の PyTorch/XLA は非推奨になり、これから TPU で PyTorch を動かすときは TorchTPU が標準になっていきます。公式の背景や概要は[こちらの Google Cloud ブログ](https://cloud.google.com/blog/products/ai-machine-learning/torch-tpu-open-source-native-pytorch-on-tpu)や [PyTorch Blog](https://pytorch.org/blog/introducing-torchtpu/) にもまとまっています。

TorchTPU は PyTorch 側のバックエンドとして直接組み込まれる作りになっていて、ランタイムで JAX に依存せず `torch.device("tpu")` として TPU を扱えます。普段どおり Eager 実行で手元デバッグをしつつ、速度を出したい箇所は `torch.compile` に乗せる、という GPU と近い開発の流れが取りやすくなりました。特に今回のテーマであるモデルホスティングでは vLLM や SGLang のような推論エンジン側が GPU と TPU の違いを吸収してくれるケースも多く、TPU 固有の最適化を自分で書かなくても普段 GPU で使っている推論エンジンのコマンドや OpenAI 互換 API がそのまま通るようになるわけです。

ただし、まだ発展途上の部分があるのも事実です。PyPI の `torch_tpu` パッケージ自体は現時点でまだ Beta 表記であり、CUDA を前提に書かれたサードパーティ製のカスタム カーネル (Triton や `flash-attn` など) がそのまま TPU で動くわけではありません。公式の [feature_set.md](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md) を見ると推論やファイン チューニングはすでに本番利用を想定した領域に入っていますが、すべての PyTorch 機能が完全互換というわけではないです。また、自分でモデルを書いて TPU のピーク性能を突き詰めるような場面では、やはり `torch.compile` や固定シェイプなど TPU ならではの実装が必要な場合もあるのでこの点はご留意ください。

# GKE のマニフェストを見比べてみる

それでは実際に GKE でモデルをホストするときの Kubernetes マニフェストを見比べてみます。クラスタやノード プールの作成手順まで書くと長くなってしまうので、ここではワークロード側の YAML に絞って見ていきます。(GKE で TPU ノード プールを作る手順自体は[こちら](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/tpus)のドキュメントをご参照ください。)

## vLLM を使う場合

vLLM の TPU バックエンドには JAX ベースの [vllm-jax (旧 tpu-inference)](https://github.com/vllm-project/tpu-inference) と PyTorch ネイティブな [vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu) がありますが、ここでは PyTorch のモデル定義をそのまま使える vLLM-TorchTPU を使います。vLLM-TorchTPU は vLLM 本体のプラグインとして提供されており、Docker Hub に `vllm/vllm-torchtpu` という公式イメージが公開されています。

単一ホストで OpenAI 互換の API サーバーを立てる Deployment を GPU 版と TPU 版で並べてみます。まずは GPU (NVIDIA H100 80GB × 4 枚) の例です。

```yaml:vllm-gpu-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-gpu
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm-server
  template:
    metadata:
      labels:
        app: vllm-server
    spec:
      nodeSelector:
        cloud.google.com/gke-accelerator: nvidia-h100-80gb
        cloud.google.com/gke-gpu-driver-version: latest
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        command: ["vllm", "serve"]
        args:
          - meta-llama/Llama-3.1-70B-Instruct
          - --host=0.0.0.0
          - --port=8000
          - --tensor-parallel-size=4
          - --max-model-len=8192
        ports:
        - containerPort: 8000
        resources:
          limits:
            nvidia.com/gpu: "4"
          requests:
            nvidia.com/gpu: "4"
        volumeMounts:
        - name: dshm
          mountPath: /dev/shm
      volumes:
      - name: dshm
        emptyDir:
          medium: Memory
```

次に、同じモデルを vLLM-TorchTPU の推奨世代である Ironwood (TPU7x) の 4 チップ構成で動かす場合の Deployment です。

```yaml:vllm-tpu-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-tpu
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm-server
  template:
    metadata:
      labels:
        app: vllm-server
    spec:
      nodeSelector:
        cloud.google.com/gke-tpu-accelerator: tpu7x
        cloud.google.com/gke-tpu-topology: 2x2x1
      containers:
      - name: vllm
        image: vllm/vllm-torchtpu:latest
        command: ["vllm", "serve"]
        args:
          - meta-llama/Llama-3.1-70B-Instruct
          - --host=0.0.0.0
          - --port=8000
          - --tensor-parallel-size=8
          - --max-model-len=8192
        ports:
        - containerPort: 8000
        resources:
          limits:
            google.com/tpu: "4"
          requests:
            google.com/tpu: "4"
        volumeMounts:
        - name: dshm
          mountPath: /dev/shm
      volumes:
      - name: dshm
        emptyDir:
          medium: Memory
```

Hugging Face のトークンが必要なモデルを使う場合は、GPU でも TPU でも Secret から `HF_TOKEN` を渡す必要がありますがここでは見やすくするため省略しています。並べてみると、変わっているのはだいたい以下の 3 箇所くらいです。

- `nodeSelector` (GPU の種類とドライバ指定か、TPU の種類とスライス トポロジー指定か)
- `image` (`vllm/vllm-openai` か `vllm/vllm-torchtpu` か)
- `resources` (`nvidia.com/gpu` か `google.com/tpu` か)

`vllm serve` のコマンドや OpenAI 互換 API の呼び出し方、後ろにつなぐ Service やメトリクス監視まわりは GPU でも TPU でもそのまま使い回せます。

ひとつだけ最初は少し戸惑いやすいのが TPU の物理チップ数と TensorCore 数の数え方です。上の例で使った Ironwood (TPU7x) の `tpu7x-standard-4t` は 1 物理チップに 2 つの TensorCore が載っているため、`google.com/tpu: "4"` と書いても論理デバイス数は 8 になり、`--tensor-parallel-size=8` を指定できます。一方、TPU v6e (Trillium) は 1 チップ = 1 TensorCore なので、`google.com/tpu: "4"` (`tpu-v6e-slice` / `2x2`) に対して `--tensor-parallel-size=4` になります。GPU のようにチップの枚数がそのまま Tensor Parallel の数と一致するわけではないのでご注意ください。

## SGLang を使う場合

今回はマニフェスト比較を vLLM に絞りましたが、もうひとつの代表的な推論エンジンである SGLang でも考え方はほとんど同じです。TPU 向けのバックエンドとして PyTorch ベースの [SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu) (現時点では TPU7x 中心の開発・検証) と、JAX ベースの [SGLang-JAX](https://github.com/sgl-project/sglang-jax) が公開されており、どちらも Docker イメージやモデル別の対応状況、起動手順がリポジトリ内のドキュメントにまとまっています。普段 GPU で SGLang を使っている方はそれぞれのリポジトリをご参照ください。

## 複数レプリカで運用する場合も仕組みは共通

実運用を想定すると、Pod を複数並べてオートスケールさせたり、長いプロンプトの KV (Key-Value) キャッシュが乗っている Pod にうまくリクエストをルーティングしたくなります。このニーズに対しては、[GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) や、Kubernetes 向けのオープンソース分散推論スタックである [llm-d](https://llm-d.ai/) を GPU でも TPU でも同じように使えます。前段にゲートウェイを置いてしまえば、アプリ側から見ると後ろが GPU ノード プールなのか TPU ノード プールなのかをほとんど意識せずに済むのは、GKE を使う大きなメリットかと思います。

# TPU と GPU の使い分けユースケース

ここまで読んでいただくと、「どちらも同じように GKE で動かせるなら、結局 TPU と GPU はどう選べばいいのか」という疑問が出てくるかと思います。どちらか一方が常に優れているわけではないので、現時点でのざっくりした使い分けの目安を整理してみます。

## GPU を選んだほうが進めやすいケース

- リリースされたばかりの最新モデルや、特定の CUDA カーネル・周辺ライブラリに依存するモデルをすぐ動かしたい場合 (やはりエコシステムの広さと新モデル対応の速さは GPU が強いです)
- 音声の長さや画像の解像度のように、入力の形状がリクエストごとに大きく変わるマルチモーダル処理や、独自コードで動的シェイプを扱うワークロードの場合 (通常のテキスト推論は推論エンジン側で吸収されますが、形状が頻繁に変わると XLA の再コンパイルが走って性能が落ちやすいです)
- まずは小規模に 1 枚だけ軽く試したい場合や、Cloud Run の GPU サポート、GKE の [Pod Snapshots](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/pod-snapshots) のように GPU 前提の周辺機能と組み合わせたい場合

## TPU を検討する価値が大きいケース

- Llama や Qwen、Gemma などの主要なオープンモデルを、ある程度まとまったトラフィックや常時稼働で安定してさばく前提で、コスト効率も含めて検討したい場合
- パラメータ数の大きいモデルや長いコンテキストを扱うために、高速なチップ間接続 (ICI) を持つ TPU スライスでまとめて並列処理したい場合
- GPU のキャパシティ確保が読みにくいタイミングに備えて、アクセラレータの選択肢を分散しておきたい場合 (すでに JAX で組んだモデル資産がある場合も、そのまま TPU が有力な候補になります)

実際のシステムでは、必ずしもどちらか一方に統一する必要はありません。たとえば定常的にリクエストが来るメインのモデルは TPU ノード プールに寄せつつ、リリース直後のモデルを検証する場合や GPU のソフトウェア エコシステムの利用が必要なワークロードは GPU ノード プールに残すといった組み合わせも GKE を利用することで可能となります。

# 実際に TPU を使うときに気になるところ

使い分けの判断材料として、いざ GPU から TPU へ広げてみようとしたときに引っかかりやすい点も少し触れておきます。

初回起動のときは、XLA コンパイルの待ち時間に少し注意が必要です。TPU ではモデルの重みを読み込んだあとにグラフのコンパイルが走るため、リクエストを受け付けられるようになるまで数分かかります。GPU の感覚のまま `startupProbe` や `readinessProbe` のタイムアウトを短くしていると起動途中で Pod が落ち続けることがあるため、猶予時間は長めに取っておくのが無難です。(繰り返し起動する環境では、vLLM-TorchTPU の[コンパイル キャッシュ](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/compilation_cache/)を永続ストレージに逃がしておく運用も有効です。)

次に、TPU の世代とリージョンの組み合わせです。vLLM-TorchTPU の推奨世代は上のサンプルで使った TPU7x (Ironwood) で、TPU v6e (Trillium) もサポート対象ですが CI 対象外という立ち位置です。一方で、[TPU のリージョン・ゾーン一覧](https://docs.cloud.google.com/tpu/docs/regions-zones)を見ると、現時点で東京リージョン (`asia-northeast1-b`) で使えるのは TPU v6e になっており、TPU7x を使う場合は米国リージョンなど別のリージョンを選ぶ必要があります。東京リージョンで v6e を使いたい場合は、vLLM-TorchTPU を試しつつ、モデルによっては JAX バックエンドの vllm-jax もあわせて見ておくと判断しやすいかと思います。

あと、モデルが大きくなって単一ホストに収まらない場合は、通常の Deployment ではなく LeaderWorkerSet や JobSet、Ray といったマルチホスト向けの構成に切り替える必要があります。(マルチノードの GPU 推論でも似た話にはなりますが、TPU ではスライス全体のトポロジー指定とセットで扱う点が少し異なります。)

# まとめ

簡単ではありますが、TorchTPU の登場で TPU まわりの前提がどう変わったのか、そして GKE 上で vLLM を使ってモデルをホストするときに GPU と TPU でどれくらいやり方が違うのかを整理してみました。普段 GKE 上で GPU を使って vLLM を動かしている方であれば、マニフェストのイメージと resources、nodeSelector を少し書き換えるくらいで TPU でも試せる状態になってきています (SGLang も同様に TPU 向けバックエンドが公開されています)。

初回起動のコンパイル待ちや、TPU 世代・リージョンと対応エンジンの組み合わせなど、インフラ側で気をつけたい点はまだいくつかありますが、要件に合わせて GPU と TPU を同じ GKE クラスタの延長線上で使い分けられるようになってきたのは個人的にも嬉しい変化だと感じています。モデルホスティングの基盤を検討される際に、「TPU も思ったより普通に動かせるんだな」と思い出していただける材料のひとつになっておりましたら幸いです！
