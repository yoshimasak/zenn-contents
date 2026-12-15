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

以前は確かにそういう面も強かったのですが、最近は TorchTPU や推論エンジン側の対応が進んでいて、モデルをホストして API を立てるだけであれば、GPU と TPU でやることは思ったほど変わらなくなってきています。

本記事では、まず入門 (101) レベルで「TorchTPU がある世界とない世界で何が変わったのか」を整理したうえで、GKE 上での vLLM のマニフェストを見比べてみます。あわせて、実際に TPU と GPU をどう使い分けるとよさそうか、現場目線での判断軸もまとめてみました。(なお、パラメータの細かなチューニングやベンチマーク比較は扱いません。)

# tl;dr

- TorchTPU の登場によって、PyTorch ベースのまま TPU を扱いやすくなり、vLLM や SGLang といった推論エンジン経由で GPU に近い感覚でモデルをホストできるようになった
- 単一ホストに収まるモデルを GKE 上の vLLM でホストする場合、GPU と TPU で書き換えるのは主にコンテナ イメージ、resources、nodeSelector の 3 箇所くらいで済む
- GPU はエコシステムの広さや新モデル対応の速さ、TPU は主要オープンモデルの定常的なサービングや並列スケールに強みがあり、同じ GKE クラスタ上で使い分けることもできる

# TorchTPU がある世界とない世界 (101)

そもそも TPU がなんとなく取っつきにくく感じられる一番の理由は、ハードウェアそのものよりもソフトウェア スタックの違いかなと思います。GPU であれば PyTorch の資産と vLLM や SGLang をそのまま使えますが、TPU はこれまで少し違う前提で動かす必要がありました。細かい内部実装まで追うと長くなるので、ここでは入門レベルで「TorchTPU がなかった世界」と「TorchTPU がある世界」の違いをざっくり整理しておきます。

## TorchTPU がなかった世界

これまでの TPU 利用は、大きく分けて JAX ベースのフレームワーク (MaxText など) を使うか、PyTorch/XLA を挟んで PyTorch コードを動かすかの 2 択でした。

JAX を使うアプローチには、TPU と XLA コンパイラの特性に噛み合った高い性能を出しやすく、大規模な学習や Google 社内外での豊富な実績を活かせるという大きなメリットがあります。(この強みは今でも変わらないので、TorchTPU が出たからといって JAX が不要になるわけではありません。)

一方で、普段 PyTorch と Hugging Face を中心に開発しているチームからすると、JAX 向けにモデルや周辺コードを書き直すコストはどうしても重くなります。その橋渡しとして用意されていた PyTorch/XLA も、遅延実行 (Lazy Tensor) という仕組み上、明示的にグラフの区切りを意識する必要があったり、デバッグがしづらかったり、PyTorch 本体の新機能への追従にタイムラグが出やすかったりと、GPU の延長で気軽に試すには少しクセがありました。正直、推論サーバーを 1 つ立てたいだけなのにそのあたりを全部覚えるのはハードルが高いですよね。

## TorchTPU がある世界

このあたりの状況を変えたのが、2026 年 10 月にオープンソース (Apache 2.0) として公開された [TorchTPU](https://github.com/google-pytorch/torch_tpu) です。Google と Meta の PyTorch チームが共同開発しているもので、従来の PyTorch/XLA は非推奨になり、これから TPU で PyTorch を動かすときは TorchTPU が標準になっていきます。公式の背景や概要は[こちらの Google Cloud ブログ](https://cloud.google.com/blog/products/ai-machine-learning/torch-tpu-open-source-native-pytorch-on-tpu)や [PyTorch Blog](https://pytorch.org/blog/introducing-torchtpu/) にもまとまっています。

TorchTPU は PyTorch 側のバックエンドとして直接組み込まれる作りになっていて、ランタイムで JAX に依存せず `torch.device("tpu")` として TPU を扱えます。普段どおり Eager 実行で手元デバッグをしつつ、速度を出したい箇所は `torch.compile` に乗せる、という GPU と近い開発の流れが取りやすくなったのが一番のメリットです。

そして、今回のテーマであるモデルホスティングにおいては、vLLM や SGLang のような推論エンジン側がこの TorchTPU と TPU 向けのカスタム カーネル (Pallas で書かれた Attention や MoE、量子化まわりの演算など) を裏側でまとめて面倒を見てくれる点が効いています。使う側からすると、TPU 固有の最適化を自分で書かなくても、普段 GPU で使っている推論エンジンのコマンドや OpenAI 互換 API がそのまま通るようになります。

もちろんいいことばかりではなく、まだ発展途上の部分もあります。PyPI の `torch_tpu` パッケージ自体は現時点でまだ Beta 表記であり、CUDA を前提に書かれたサードパーティ製のカスタム カーネル (Triton や `flash-attn` など) がそのまま TPU で動くわけではありません。(公式の [feature_set.md](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md) を見ると、推論やファインチューニングはすでに本番利用を想定した領域に入っていますが、すべての PyTorch 機能が完全互換というわけではないです。) また、自分でモデルを書いて TPU のピーク性能を突き詰めるような場面では、やはり `torch.compile` や固定シェイプなど TPU ならではの意識が必要になります。

ただ、まずは推論エンジンを使って既存のオープンモデルをホストする範囲であれば、こうした違いの大半をエンジン側が吸収してくれます。ちなみに [Cloud TPU の推論ドキュメント](https://docs.cloud.google.com/tpu/docs/tpu-inference) を見ると、TPU 上の vLLM と SGLang にはそれぞれ JAX バックエンド (vllm-jax / sglang-jax) と PyTorch バックエンド (vllm-torchtpu / sglang-torchtpu) の 2 系統が用意されています。(vllm-jax は旧 tpu-inference からの移行中です。) すでに JAX 資産がある場合や TPU 世代との相性によっては JAX バックエンドを選ぶのもありですが、Hugging Face にある標準的なオープンモデルをそのままホストしたいなら、今は TorchTPU ベースのバックエンドから見ていくのが素直かと思います。

# GKE のマニフェストを見比べてみる

それでは実際に、GKE で動かすときの Kubernetes マニフェストを見比べてみます。クラスタやノード プールの作成手順まで書くと長くなってしまうので、ここではワークロード側の YAML に絞って見ていきます。(GKE で TPU ノード プールを作る手順自体は[こちら](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/tpus)のドキュメントをご参照ください。)

## vLLM を使う場合

PyTorch ネイティブな TPU バックエンドである [vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu) は vLLM 本体のプラグインとして提供されており、Docker Hub に `vllm/vllm-torchtpu` という公式イメージが公開されています。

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

今回はマニフェスト比較を vLLM に絞りましたが、もうひとつの代表的な推論エンジンである SGLang でも考え方はほとんど同じです。TPU 向けのバックエンドとして PyTorch ベースの [SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu) (現時点では TPU7x 中心の開発・検証) と、JAX ベースの [SGLang-JAX](https://github.com/sgl-project/sglang-jax) が公開されており、どちらも Docker イメージやモデル別の対応状況、起動手順がリポジトリ内のドキュメントにまとまっています。普段 GPU で SGLang を使っている方は、あわせて覗いてみてください。

## 複数レプリカで運用する場合も仕組みは共通

少し先の実運用を想定すると、Pod を複数並べてオートスケールさせたり、長いプロンプトの KV (Key-Value) キャッシュが乗っている Pod にうまくリクエストを振り分けたりしたくなる場面が出てきます。このあたりも、Kubernetes Gateway API Inference Extension をベースにした [GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) や、vLLM を軸にした分散推論スタックの [llm-d](https://llm-d.ai/) など、GKE 側の仕組みを GPU でも TPU でも同じように使えます。前段にゲートウェイを置いてしまえば、アプリ側から見ると後ろが GPU ノード プールなのか TPU ノード プールなのかをほとんど意識せずに済むのは、GKE を使う大きなメリットかなと思います。

# TPU と GPU の使い分けユースケース

ここまで読んでいただくと、「どちらも同じように GKE で動かせるなら、結局 TPU と GPU はどう選べばいいのか」という疑問が出てくるかと思います。どちらか一方が常に優れているわけではないので、現時点でのざっくりした使い分けの目安を整理してみます。

## GPU を選んだほうが進めやすいケース

- リリースされたばかりの最新モデルや、特定の CUDA カーネル・周辺ライブラリに依存するモデルをすぐ動かしたい場合 (やはりエコシステムの広さと新モデル対応の速さは GPU が強いです)
- 入力データの長さや画像・音声の解像度など、テンソルの形状がリクエストごとに大きく変わるような動的ワークロードの場合 (TPU は XLA コンパイルの都合上、形状が頻繁に変わると再コンパイルが走って性能が落ちやすいです)
- まずは小規模に 1 枚だけ軽く試したい場合や、Cloud Run の GPU サポート、GKE の [Pod Snapshots](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/pod-snapshots) のように GPU 前提の周辺機能と組み合わせたい場合

## TPU を検討する価値が大きいケース

- Llama や Qwen、Gemma などの主要なオープンモデルを、ある程度まとまったトラフィックや常時稼働で安定してさばき、コスト効率を重視したい場合
- パラメータ数の大きいモデルや長いコンテキストを扱うために、高速なチップ間接続 (ICI) を持つ TPU スライスでまとめて並列処理したい場合
- GPU のキャパシティ確保が読みにくいタイミングに備えて、アクセラレータの選択肢を分散しておきたい場合 (すでに JAX で組んだモデル資産がある場合も、そのまま TPU が有力な候補になります)

実際のシステムでは、必ずしもどちらか一方に統一する必要はありません。たとえば定常的にリクエストが来るメインのモデルは TPU ノード プールに寄せつつ、リリース直後のモデルを検証する枠や特殊な前処理・後処理が絡むワークロードは GPU ノード プールに残す、といった組み合わせも、同じ GKE クラスタと Inference Gateway の上で無理なく組めます。

# 実際に TPU を使うときに気になるところ

使い分けの判断材料として、いざ GPU から TPU へ広げてみようとしたときに引っかかりやすい点も少し触れておきます。

初回起動のときは、XLA コンパイルの待ち時間に少し注意が必要です。TPU ではモデルの重みを読み込んだあとにグラフのコンパイルが走るため、リクエストを受け付けられるようになるまで数分かかります。GPU の感覚のまま `startupProbe` や `readinessProbe` のタイムアウトを短く設定していると、コンパイルが終わる前に Pod が落ち続ける、ということが起きがちです。プローブの猶予時間は少し長めに取っておくのが無難です。また、毎回ゼロからコンパイルし直すとスケール アウトのたびに待たされるので、`vllm-torchtpu` を使う場合は環境変数 `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` でコンパイル済みキャッシュを永続ストレージに逃がしておく運用も検討しておくとよいかと思います。(キャッシュの仕組みは[こちら](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/compilation_cache/)に詳しくまとまっています。)

もうひとつ事前に確認しておきたいのが、TPU の世代・リージョンと推論エンジンの組み合わせです。ここはまだ動きが速い領域なので、試す前に一度見ておいたほうが安心です。vLLM-TorchTPU は README を見ると TPU7x (Ironwood) で毎回の PR や Nightly の CI が回っていて推奨になっており、TPU v6e (Trillium) も動くものの CI 対象外、v5e や v5p は Experimental という立ち位置です。これに加えて、[TPU のリージョン・ゾーン一覧](https://docs.cloud.google.com/tpu/docs/regions-zones)を見ると、現時点で東京リージョン (`asia-northeast1-b`) で使えるのは TPU v6e になっており、TPU7x を使う場合は米国リージョンなど別のリージョンを選ぶ必要があります。そのため、東京リージョンで v6e を使いたい場合は、vLLM-TorchTPU を試しつつ、使いたいモデルによっては JAX バックエンドの vllm-jax (旧 tpu-inference) もあわせて見ておくと判断しやすいかと思います。

あと、モデルのサイズが大きくなって単一ホストに収まらなくなるケースについても少し触れておきます。ここまでの例はすべて 1 ホストで完結する Deployment でしたが、複数ホストの TPU スライスをまたいで巨大なモデルを動かす場合は、通常の Deployment ではなく LeaderWorkerSet や JobSet、あるいは Ray といったマルチホスト向けの構成に切り替える必要があります。(このあたりはマルチノードの GPU 推論でも似た話にはなりますが、TPU ではスライス全体のトポロジー指定とセットで扱う点が少し異なります。)

# まとめ

簡単ではありますが、TorchTPU の登場で TPU まわりの前提がどう変わったのか、そして GKE 上で vLLM を使ってモデルをホストするときに GPU と TPU でどれくらいやり方が違うのかを整理してみました。普段 GKE 上で NVIDIA GPU を使って vLLM や SGLang を動かしている方であれば、マニフェストのイメージと resources、nodeSelector を少し書き換えるくらいで TPU でも試せる状態になってきています。

初回起動のコンパイル待ちや、TPU 世代・リージョンと対応エンジンの組み合わせなど、インフラ側で気をつけたい点はまだいくつかありますが、要件に合わせて GPU と TPU を同じ GKE クラスタの延長線上で使い分けられるようになってきたのは個人的にも嬉しい変化だと感じています。モデルホスティングの基盤を検討される際に、「TPU も思ったより普通に動かせるんだな」と思い出していただける材料のひとつになっておりましたら幸いです！
