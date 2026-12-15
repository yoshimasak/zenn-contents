---
title: "vLLM や SGLang を使えば GKE でのモデルホスティングは GPU と TPU でそんなに変わらない"
emoji: "😺"
type: "tech" # tech: 技術記事 / idea: アイデア
topics: ["googlecloud", "gke", "tpu", "vllm", "sglang"]
publication_name: "google_cloud_jp"
published: false
---

[Google Cloud Japan Advent Calendar 2026](https://zenn.dev/google_cloud_jp/articles/gcj-advent-calendar-2026) の 17 日目の記事です。

本日のテーマは、Google Kubernetes Engine (GKE) 上でオープンモデルをホストするときに、GPU を使う場合と TPU を使う場合でどれくらいやり方が違うのか、という話です。GKE 上で LLM をホストしようとすると、今は vLLM や SGLang を NVIDIA GPU で動かす構成が定番かと思います。一方で TPU を使う話になると、JAX で書き直さないといけないんじゃないか、GPU 用に作った運用を別で組み直すことになるのでは、といったイメージを持たれていることもまだまだ多いように感じます。

以前は確かにそういう面も強かったのですが、最近は vLLM や SGLang の TPU 対応がだいぶ進んでいて、モデルをホストして API を立てるだけであれば、GPU と TPU でやることは思ったほど変わらなくなってきています。

なお、本記事は GKE 上でモデルをホストする手順やマニフェストの違いに焦点を当てているので、パラメータのチューニングやベンチマーク比較は扱いません。また、GPU と TPU のどちらか一方だけをおすすめする趣旨でもなく、要件やコストに合わせて TPU も選択肢に入れてみようかな、くらいの判断材料になればと思っています。

# tl;dr

- TorchTPU の公開によって PyTorch のモデル定義をそのまま TPU 上で動かしやすくなり、vLLM や SGLang の PyTorch ベースな TPU バックエンドが揃ってきた
- 単一ホストに収まるモデルを GKE 上でホストする場合、GPU と TPU で書き換えるのは主にコンテナ イメージ、resources、nodeSelector の 3 箇所くらいで済む
- ただし初回起動時のコンパイル時間や、TPU の世代・リージョンと推論エンジンの組み合わせなど、実際に触る前に知っておくとよい違いもいくつかある

# TPU でのモデルホスティングと TorchTPU

そもそも TPU がなんとなく取っつきにくく感じられる一番の理由は、ハードウェアそのものよりもソフトウェア スタックの違いかなと思います。GPU であれば PyTorch のエコシステムと vLLM や SGLang をそのまま使えますが、以前の TPU は JAX で実装されたフレームワークを使うか、PyTorch/XLA を挟んで独自の書き方に合わせる必要がありました。正直、推論サーバーを 1 つ立てたいだけなのにそのあたりを全部覚えるのはハードルが高いですよね。

このあたりの状況を変えたのが、2026 年 10 月にオープンソース (Apache 2.0) として公開された [TorchTPU](https://github.com/google-pytorch/torch_tpu) です。Google と Meta の PyTorch チームが共同開発しているもので、従来の PyTorch/XLA は非推奨になり、これから TPU で PyTorch を動かすときは TorchTPU が標準になっていきます。公式の背景や概要は[こちらの Google Cloud ブログ](https://cloud.google.com/blog/products/ai-machine-learning/torch-tpu-open-source-native-pytorch-on-tpu)や [PyTorch Blog](https://pytorch.org/blog/introducing-torchtpu/) にもまとまっています。

TorchTPU は PyTorch 側のバックエンドとして直接組み込まれる作りになっていて、ランタイムで JAX に依存せず `torch.device("tpu")` として TPU を扱えるようになります。PyPI のパッケージ (`torch_tpu`) 自体は現時点でまだ Beta 表記ですが、公式の [feature_set.md](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md) を見ると、推論とファインチューニングはすでに本番利用を想定した領域に入っています。

もちろん、自分で書いた PyTorch コードの `.to("cuda")` を `.to("tpu")` に変えただけでいつでも TPU の性能を出し切れるわけではなく、速度を出すには `torch.compile` や固定シェイプの意識、場合によっては Pallas で書かれたカスタム カーネルも必要になります。ただ、モデルを自社でホストして推論 API を立てたいだけであれば、そのあたりを自分で作り込む必要はあまりありません。vLLM や SGLang の TPU プラグイン側が、裏で TorchTPU や Pallas カーネル (PagedAttention や MoE、量子化まわりの演算など) をまとめて面倒を見てくれるためです。使う側から見ると、普段 GPU で動かしているのと同じ感覚で推論サーバーを起動できるようになります。

ちなみに [Cloud TPU の推論ドキュメント](https://docs.cloud.google.com/tpu/docs/tpu-inference) を見ると、TPU 上の vLLM と SGLang にはそれぞれ JAX バックエンド (vllm-jax / sglang-jax) と PyTorch バックエンド (vllm-torchtpu / sglang-torchtpu) の 2 系統が用意されています。(vllm-jax は旧 tpu-inference からの移行中です。) すでに JAX 資産がある場合や、後述する TPU 世代との相性によっては JAX バックエンドを選ぶのもありですが、Hugging Face にある標準的なオープンモデルをそのままホストしたいなら、今は TorchTPU ベースのバックエンドから見ていくのが素直かと思います。

# GKE のマニフェストを見比べてみる

それでは実際に、GKE で動かすときの Kubernetes マニフェストを見比べてみます。クラスタやノード プールの作成手順まで書くと長くなってしまうので、ここではワークロード側の YAML に絞って見ていきます。(GKE で TPU ノード プールを作る手順自体は[こちら](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/tpus)のドキュメントをご参照ください。)

## vLLM を使う場合

まずは vLLM です。PyTorch ネイティブな TPU バックエンドである [vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu) は vLLM 本体のプラグインとして提供されており、Docker Hub に `vllm/vllm-torchtpu` という公式イメージが公開されています。

単一ホストで OpenAI 互換の API サーバーを立てる Deployment を、NVIDIA GPU 版と TPU 版で並べてみます。まずは GPU 版です。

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
        cloud.google.com/gke-accelerator: nvidia-l4
        cloud.google.com/gke-gpu-driver-version: latest
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        command: ["vllm", "serve"]
        args:
          - meta-llama/Llama-3.1-8B-Instruct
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

次に、同じモデルを TPU v6e (Trillium) の 4 チップ構成で動かす場合の Deployment です。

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
        cloud.google.com/gke-tpu-accelerator: tpu-v6e-slice
        cloud.google.com/gke-tpu-topology: 2x2
      containers:
      - name: vllm
        image: vllm/vllm-torchtpu:latest
        command: ["vllm", "serve"]
        args:
          - meta-llama/Llama-3.1-8B-Instruct
          - --host=0.0.0.0
          - --port=8000
          - --tensor-parallel-size=4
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

(Hugging Face のトークンが必要なモデルを使う場合は、GPU でも TPU でも Secret から `HF_TOKEN` を渡す必要があります。ここでは見やすくするため省略しています。)

並べてみると、変わっているのはだいたい以下の 3 箇所くらいです。

- `nodeSelector` (GPU の種類とドライバ指定か、TPU の種類とスライス トポロジー指定か)
- `image` (`vllm/vllm-openai` か `vllm/vllm-torchtpu` か)
- `resources` (`nvidia.com/gpu` か `google.com/tpu` か)

`vllm serve` のコマンドや並列化の引数、共有メモリ (`/dev/shm`) のマウント、後ろにつなぐ Service や `/v1/chat/completions` の呼び出し方、あるいは Managed Service for Prometheus で `vllm:num_requests_waiting` を見てオートスケールするような運用まわりはそのまま使い回せます。また、TPU VM 上で素の `docker run` をするときはデバイス アクセスのために `--privileged` を付けることが多いですが、GKE 上では TPU のデバイス プラグインが `/dev/vfio/*` を Pod に割り当ててくれるため、基本的に特権コンテナにする必要もありません。

なお、1 点だけ最初は少し戸惑いやすいのが、TPU の物理チップ数と TensorCore 数の数え方です。上の例で使った TPU v6e (Trillium) は 1 チップ = 1 TensorCore なので、`google.com/tpu: "4"` (`2x2`) に対して `--tensor-parallel-size=4` になります。一方、Ironwood (TPU7x) の `tpu7x-standard-4t` は 1 物理チップに 2 つの TensorCore が載っているため、`google.com/tpu: "4"` (`cloud.google.com/gke-tpu-accelerator: tpu7x`、`cloud.google.com/gke-tpu-topology: 2x2x1`) と書いても論理デバイス数は 8 になり、`--tensor-parallel-size=8` まで指定できます。GPU の「枚数 = TP 数」という感覚のまま書くとあれ？となりやすいところなので、頭の片隅に入れておくとよさそうです。

## SGLang を使う場合

続いて [SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu) の場合も見てみます。こちらも考え方はほとんど同じで、Docker Hub に TPU 向けイメージ (`lmsysorg/sglang:v0.1.0-tpu`) が公開されています。

GPU 版のコンテナ定義を抜粋すると、だいたいこんな感じになります。

```yaml:sglang-gpu-snippet.yaml
containers:
- name: sglang
  image: lmsysorg/sglang:latest
  command: ["sglang", "serve"]
  args:
    - --model-path=Qwen/Qwen3-30B-A3B
    - --host=0.0.0.0
    - --port=30000
    - --tp-size=8
  resources:
    limits:
      nvidia.com/gpu: "8"
```

これを TPU7x の 1 ホスト (4 チップ / 8 TensorCore) で動かす場合は、次のようにコンテナ イメージと `resources`、`nodeSelector` を差し替えつつ、TPU 用の環境変数とフラグを少し足します。

```yaml:sglang-tpu-snippet.yaml
nodeSelector:
  cloud.google.com/gke-tpu-accelerator: tpu7x
  cloud.google.com/gke-tpu-topology: 2x2x1
containers:
- name: sglang
  image: lmsysorg/sglang:v0.1.0-tpu
  env:
  - name: SGLANG_PLATFORM
    value: tpu_oot
  command: ["sglang", "serve"]
  args:
    - --model-path=Qwen/Qwen3-30B-A3B
    - --device=tpu
    - --enable-torch-compile
    - --host=0.0.0.0
    - --port=30000
    - --tp-size=8
  resources:
    limits:
      google.com/tpu: "4"
```

vLLM と比べると `SGLANG_PLATFORM=tpu_oot` や `--device=tpu`、`--enable-torch-compile` の指定が少し増えますが、サーバーの起動コマンドや OpenAI 互換のエンドポイント (デフォルト 30000 番ポート)、Kubernetes 側のリソースの組み方自体は GPU 版とあまり変わりません。

## 複数レプリカで運用する場合も仕組みは共通

少し先の実運用を想定すると、Pod を複数並べてオートスケールさせたり、長いプロンプトの KV (Key-Value) キャッシュが乗っている Pod にうまくリクエストを振り分けたりしたくなる場面が出てきます。このあたりも、Kubernetes Gateway API Inference Extension をベースにした [GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) や、vLLM を軸にした分散推論スタックの [llm-d](https://llm-d.ai/) など、GKE 側の仕組みを GPU でも TPU でも同じように使えます。前段にゲートウェイを置いてしまえば、アプリ側から見ると後ろが GPU ノード プールなのか TPU ノード プールなのかをほとんど意識せずに済むのは、GKE を使う大きなメリットかなと思います。

# 実際に使うときに気になるところ

ここまで「ほとんど変わらない」という話をしてきましたが、いざ GPU から TPU へ広げてみようとすると、いくつか気をつけておきたい点もあります。

初回起動のときは、XLA コンパイルの待ち時間に少し注意が必要です。TPU ではモデルの重みを読み込んだあとにグラフのコンパイルが走るため、リクエストを受け付けられるようになるまで数分かかります。GPU の感覚のまま `startupProbe` や `readinessProbe` のタイムアウトを短く設定していると、コンパイルが終わる前に Pod が落ち続ける、ということが起きがちです。プローブの猶予時間は少し長めに取っておくのが無難です。また、毎回ゼロからコンパイルし直すとスケール アウトのたびに待たされるので、`vllm-torchtpu` を使う場合は環境変数 `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` でコンパイル済みキャッシュを永続ストレージに逃がしておく運用も検討しておくとよいかと思います。(キャッシュの仕組みは[こちら](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/compilation_cache/)に詳しくまとまっています。)

もうひとつ事前に確認しておきたいのが、TPU の世代・リージョンと推論エンジンの組み合わせです。ここはまだ動きが速い領域なので、試す前に一度見ておいたほうが安心です。vLLM-TorchTPU は README を見ると TPU7x (Ironwood) で毎回の PR や Nightly の CI が回っていて推奨になっており、TPU v6e (Trillium) も動くものの CI 対象外、v5e や v5p は Experimental という立ち位置です。SGLang-TorchTPU は今のところ TPU7x を中心に開発・検証が進められていて、どのモデルと量子化がどれくらいテスト済みかは [SUPPORT.md](https://github.com/sgl-project/sglang-torchtpu/blob/main/SUPPORT.md) で Tier ごとに管理されています。

これに加えて、[TPU のリージョン・ゾーン一覧](https://docs.cloud.google.com/tpu/docs/regions-zones)を見ると、現時点で東京リージョン (`asia-northeast1-b`) で使えるのは TPU v6e になっており、TPU7x を使う場合は米国リージョンなど別のリージョンを選ぶ必要があります。そのため、東京リージョンで v6e を使いたい場合は、vLLM-TorchTPU を試しつつ、使いたいモデルによっては JAX バックエンドの vllm-jax (旧 tpu-inference) もあわせて見ておくと判断しやすいかと思います。

あと、モデルのサイズが大きくなって単一ホストに収まらなくなるケースについても少し触れておきます。ここまでの例はすべて 1 ホストで完結する Deployment でしたが、複数ホストの TPU スライスをまたいで巨大なモデルを動かす場合は、通常の Deployment ではなく LeaderWorkerSet や JobSet、あるいは Ray といったマルチホスト向けの構成に切り替える必要があります。(このあたりはマルチノードの GPU 推論でも似た話にはなりますが、TPU ではスライス全体のトポロジー指定とセットで扱う点が少し異なります。)

# まとめ

簡単ではありますが、GKE 上で vLLM や SGLang を使ってモデルをホストするときに、GPU と TPU でどれくらいやり方が違うのかを整理してみました。TorchTPU とその上に乗る vLLM-TorchTPU / SGLang-TorchTPU が出てきたことで、普段 GKE 上で NVIDIA GPU を使って vLLM や SGLang を動かしている方であれば、マニフェストのイメージと resources、nodeSelector を少し書き換えるくらいで TPU でも試せる状態になってきています。

初回起動のコンパイル待ちや、TPU 世代・リージョンと対応エンジンの組み合わせなど、インフラ側で気をつけたい点はまだいくつかありますが、GPU と TPU を同じ GKE クラスタの延長線上で比較できるようになってきたのは個人的にも嬉しい変化だと感じています。モデルホスティングの基盤を検討される際に、「TPU も思ったより普通に動かせるんだな」と思い出していただける材料のひとつになっておりましたら幸いです！
