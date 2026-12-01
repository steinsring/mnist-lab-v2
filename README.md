# NumPy로 구현하는 MNIST 손글씨 분류기

## 개요

NumPy로 구현한 MNIST 손글씨 분류기

![784개 픽셀을 입력받아 ReLU 은닉층의 뉴런 128개를 거쳐 숫자 0~9의 점수를 계산하는 완전연결 신경망](docs/mnist-network.png)

학습할 때는 순전파로 숫자별 점수와 손실을 계산하고, 역전파로 구한 기울기로 가중치를 갱신한다.

<details>
<summary>미니배치 학습 수식과 텐서 크기</summary>

![MNIST 한 배치의 순전파와 역전파 수식, 텐서 크기, SGD 갱신](docs/mnist-training-flow.png)

</details>

### 유사역행렬

목표 숫자의 확률을 99%로 두고 각 층에서 가중치의 유사역행렬로 구한 최소 norm 해

![최소 노름으로 역산한 숫자 0~9와 각 목표 숫자의 분류 확률](docs/digits-inverse-minimum-norm.png)

### 픽셀 공분산

손글씨 4,096장에서 픽셀 평균과 공분산을 구해, 함께 밝아지는 픽셀의 관계를 역산에 반영

![공통 공분산으로 역산한 숫자 0~9와 각 목표 숫자의 분류 확률](docs/digits-inverse-covariance.png)

### 픽셀 최적화

가중치를 고정하고 목표 숫자의 확률이 커지도록 입력 픽셀 784개의 밝기를 조정

![픽셀 최적화로 얻은 숫자 0~9와 각 목표 숫자의 분류 확률](docs/digits-pixel-optimization.png)

### 은닉층에서 본 실제 손글씨

닮은 숫자가 은닉층에서도 가까운지 확인하기 위해 테스트 손글씨 10,000장의 은닉층 출력(128차원)을 두 판별축에 투영했다. 판별축은 SGD(학습률 0.1)로 100에포크 학습한 모델의 훈련 데이터에서 구해 고정했다. 점의 색은 정답 숫자, 번호는 숫자별 훈련 데이터의 중심이다.

| 0~100에포크 | 100에포크 정지 이미지 |
| --- | --- |
| ![학습률 0.1의 SGD로 100에포크까지 학습하는 동안 두 판별축에서 본 손글씨의 이동](docs/hidden-clusters-lr-0.1.gif) | ![100에포크에서 본 MNIST 테스트 손글씨 10,000장과 각 숫자의 훈련 중심](docs/hidden-clusters-epoch-100.png) |

### 최적화 방법과 학습률에 따른 변화

초기 가중치와 미니배치 순서를 고정하고 SGD, Momentum, AdaGrad, Adam을 각각 300에포크 학습

학습률 $`\eta=0.1`$ (위), $`\eta=0.01`$ (아래)

미니배치 손실 $`L`$, 가중치 $`W`$, 기울기 $`g=\frac{\partial L}{\partial W}`$

| 방법 | 누적식 | 갱신식 |
| --- | --- | --- |
| SGD | — | $`W\leftarrow W-\eta g`$ |
| Momentum | 이동량 $`v\leftarrow 0.9v-\eta g`$ | $`W\leftarrow W+v`$ |
| AdaGrad | 기울기 제곱합 $`h\leftarrow h+g\odot g`$ | $`W\leftarrow W-\eta\frac{g}{\sqrt h+10^{-8}}`$ |
| Adam | 기울기 이동평균 $`m\leftarrow 0.9m+0.1g`$<br>기울기 제곱의 이동평균 $`v\leftarrow 0.999v+0.001(g\odot g)`$ | 편향 보정 $`\hat m=\frac{m}{1-0.9^t},\quad\hat v=\frac{v}{1-0.999^t}`$<br>$`W\leftarrow W-\eta\frac{\hat m}{\sqrt{\hat v}+10^{-8}}`$ |

$`t`$는 미니배치 갱신 횟수. 곱 $`\odot`$, 나눗셈, 제곱근은 원소별로 계산.

![학습률 0.1과 0.01에서 SGD, Momentum, AdaGrad, Adam으로 300에포크 동안 학습한 MNIST 손글씨 군집의 변화](docs/optimizer-clusters-300-epochs.gif)

![100에포크에서 네 가지 가중치 갱신 방법과 두 학습률의 손글씨 군집, 테스트 정확도와 손실](docs/optimizer-clusters-epoch-100.png)

![300에포크의 손글씨 군집, 테스트 정확도와 손실](docs/optimizer-clusters-epoch-300.png)

## 빠른 시작

저장소 루트에서 아래 두 방법 중 하나로 가상환경을 준비합니다.

**macOS·Linux에서 venv 사용**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**macOS·Windows에서 Conda 사용**

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
```

Windows에서는 Anaconda Prompt를 사용합니다. macOS에서 Miniconda를 설치할 때는 Apple Silicon용 `arm64` 또는 Intel용 `x86_64`를 선택합니다. [Miniconda 설치 안내](https://docs.conda.io/en/latest/miniconda.html)

**설치, 데이터 준비, 첫 검증**

```bash
python -m pip install -r requirements.txt
python download_mnist.py
python tools/selfcheck.py --day 1
```

### 데이터

`python download_mnist.py`가 MNIST를 `data/mnist.npz`에 저장합니다. 노트북이나 `load_mnist()`를 처음 실행할 때도 파일이 없으면 자동으로 내려받습니다.
