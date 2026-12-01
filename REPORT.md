# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| SW-AI LAB | 6팀 | 이상민, 이종민, 안도현 | 신경망의 동작 원리와 수학적 개념을 학습한 뒤 구현, 코드 리뷰를 통해 구현 방식과 수학적 타당성을 검토 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.
forward 로 현재 가중치의 loss 를 구하고, 정답과 비교하면서 backward 로 바꿀 값을 찾고, 실제 update 를 진행하기 때문

입력을 순전파해 예측값을 구하고, 정답과 비교해 손실을 계산
역전파로 각 가중치와 편향이 손실에 미치는 영향을 구함
옵티마이저가 그 기울기를 사용해 값을 갱신

## 2. 핵심 구현

**### 2.1 Affine**

- `x @ W + b`에서 각 배열의 shape:
(B, 784) @ (784, 128) + (128,) → (B, 128)

- `dW = x.T @ dout`이 되는 이유:

  층의 출력 $`y = XW + b`$에 대한 손실의 기울기 $`\nabla_y L`$이 `dout`이다. $`X`$와 $`b`$를 고정하면 $`\mathrm{d}y = X\,\mathrm{d}W`$이므로

```math
\begin{aligned}
\mathrm{d}L
  &= \mathrm{tr}\!\left((\nabla_y L)\,(\mathrm{d}y)^\top\right)
  \\ &= \mathrm{tr}\!\left((\nabla_y L)\,(X\,\mathrm{d}W)^\top\right)
  \\ &= \mathrm{tr}\!\left((X^\top \nabla_y L)\,(\mathrm{d}W)^\top\right).
\end{aligned}
```

따라서 $`\nabla_W L = X^\top \nabla_y L`$이다.

- `db`를 batch 방향으로 합산하는 이유:
  배치의 모든 샘플이 같은 편향을 쓰므로.

- forward 입력을 저장해야 하는 이유:
  정방행렬이 아니라 정확한 X값을 수학만을 통해 추론할 수 없기 때문

**### 2.2 ReLU**

- forward에서 저장한 mask:
  역전파 때 그 위치의 기울기를 0으로 만든다.

- backward에서 gradient가 0이 되는 위치와 이유:
  입력이 음수인 구간에서는 입력 쪽 기울기가 0이 된다.

**### 2.3 SoftmaxWithLoss**

- logits와 확률의 차이:
  사건이 일어날 확률과 일어나지 않을 확률의 비에 로그를 취한 값 $`\log\!\frac{p}{1-p}`$

- max-shift를 적용한 이유:
  `exp`의 최댓값이 1이 되어 오버플로를 막는다.

- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:

```math
p_i = \frac{e^c}{\sum_{j=1}^{10} e^c}
    = \frac{e^c}{10e^c}
    = \frac{1}{10}
```

```math
\begin{aligned}
L &= -\sum_{i=1}^{10} y_i \ln p_i
  \\ &= -\sum_{i=1}^{10} y_i \ln \frac{1}{10}
  \\ &= -\ln \frac{1}{10} \sum_{i=1}^{10} y_i
  \\ &= \ln(10).
\end{aligned}
```

- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:

```math
\begin{aligned}
L &= -\sum_i y_i \ln p_i
  \\ &= -\sum_i y_i \ln \frac{e^{z_i}}{\sum_j e^{z_j}}
  \\ &= -\sum_i y_i z_i + \ln \sum_j e^{z_j}.
\end{aligned}
```

```math
\frac{\partial L}{\partial z_k}
= -y_k + \frac{e^{z_k}}{\sum_j e^{z_j}}
= p_k-y_k.
```

```math
\frac{\partial L_{\mathrm{batch}}}{\partial z_{nk}}
= \frac{p_{nk}-y_{nk}}{B}
```

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
  Local minimum을 찾아야하기 때문

- 파라미터를 제자리에서 갱신해야 하는 이유:
  파라미터 관리 방식상 옵티마이저와 각 Layer가 동일한 파라미터 배열을 참조해서

- 한 미니배치에서 실행한 네 단계:
  `Forward -> Loss -> Backward -> Update`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | 28/28 통과 | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (기준 2.3026) | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.0 (절대 허용 오차 1e-8), 통과 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | loss 1.650 → 0.007, 모든 파라미터 배열 갱신 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36/36 통과 | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% (테스트 10,000장) |
| 실행 시간 | 20.32초 (10에포크 학습) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| ReLU 역전파에서 음수 입력에 대한 기울기가 전달됨 | forward에서 저장한 mask를 backward에 적용해야 한다고 판단 | 양수와 음수가 혼재된 배열 | mask를 저장했지만 backward에서 dout을 그대로 반환함 | 입력이 0 이하인 위치의 gradient가 0이 되는지 확인 |
| Softmax에서 의도한 확률 분포가 계산되지 않음 | NumPy의 합산 방향과 broadcasting 문제로 추정 | 복수의 샘플을 포함하는 2차원 배열 | 클래스 방향이 아닌 배치 방향으로 합산함 | axis=1, keepdims=True 적용 후 각 샘플의 확률 합이 1인지 확인 |
| Cross Entropy 계산 중 예외 발생 | np.clip 사용법에 문제가 있다고 판단 | 확률 배열 | np.clip 호출 시 범위 인자를 전달하지 않음 | 하한과 상한 지정 후 scalar loss가 반환되는지 확인 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 / 동료 / AI |  |  |  |
| AI | db를 합산이 아닌 내적으로 계산할 수 있는지 | 편향의 gradient를 행렬의 내적으로 표현하고자 시도 | 모든 원소가 1인 벡터와의 내적이 배치 방향 합산과 수학적으로 동일함을 확인 |
| AI | ReLU에서 mask를 저장하는 이유 | forward와 backward를 직접 구현 | ReLU의 구간별 미분과 mask 연산의 대응 관계 확인 |
| AI | NumPy의 axis, keepdims, broadcasting 동작 | 배치 단위 Softmax 구현 | 합산 전후 배열의 shape 비교 |
| AI | NumPy의 고급 인덱싱 | 정답 클래스의 확률을 추출하는 코드 작성 | 배치 인덱스와 클래스 인덱스의 대응 관계 확인 |
| AI | Softmax와 Cross Entropy를 결합한 함수의 미분 | 각 함수의 수학적 정의를 바탕으로 구현 | logits에 대한 편미분을 통해 gradient 유도 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: 각 층의 입력·출력 shape, 학습의 네 단계
- 아직 설명하기 어려운 개념: 연쇄법칙과 backward 식이 나오는 과정
- 다시 구현한다면 먼저 확인할 것: 작은 입력으로 값과 shape부터 확인하고 전체 학습 돌리기
