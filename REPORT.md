# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| 302 | 6팀 | 이상민 이종민 안도현 | 함수 단위 단계별 구현 및 리뷰 |
|  |  |  |  |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, 128)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.
forward 로 현재 가중치의 loss 를 구하고, 정답과 비교하면서 backward 로 바꿀 값을 찾고, 실제 update 를 진행하기 때문

## 2. 핵심 구현

**### 2.1 Affine**

- `x @ W + b`에서 각 배열의 shape: x는 배치 크기/입력 노드 수, W는 입력 노드 수/출력 노드 수, b는 출력 노드 수. 결과는 배치 크기/출력 노드 수
- `dW = x.T @ dout`이 되는 이유: 각 가중치의 기울기는 입력값에 해당 출력의 기울기를 곱한 값임. 이걸 배치 전체에 대해 합산하는 연산이 `x.T @ dout`
- `db`를 batch 방향으로 합산하는 이유: 같은 b를 배치의 모든 데이터가 공유하므로, 각 데이터를 통해 loss에 미친 영향을 합쳐야 하기 때문
- forward 입력을 저장해야 하는 이유: 이후 backward에서 dW를 계산할 때 그때 사용한 입력값 x가 필요하기 때문

**### 2.2 ReLU**

- forward에서 저장한 mask: 입력이 0 이하인 위치를 저장한 것. backward에서 참고하기 위해 저장함
- backward에서 gradient가 0이 되는 위치와 이유: 마스킹한 곳. 0 이하는 0 으로 처리되어 기울기가 0 이라서 

**### 2.3 SoftmaxWithLoss**

- logits와 확률의 차이: logits는 모델이 만든 클래스별 점수라 음수도 가능하고 합이 1일 필요도 없음. 확률은 softmax를 거친 값으로 0~1 사이이고 클래스 전체 합이 1
- max-shift를 적용한 이유: 큰 값이 overflow를 낼 수 있어서. 모든 logits에서 같은 최댓값을 빼도 softmax 결과는 같음
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 클래스가 10개면 확률이 전부 1/10이 됨. 정답의 확률도 1/10이라 loss는 `-ln(1/10) = ln(10)`
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 각 logit을 바꿀 때 loss가 얼마나 변하는지 나타냄. 정답 클래스는 음수, 나머지는 양수라 반대 방향으로 움직이면 정답 점수를 올리고 나머지는 낮추는 방향이 됨. batch_size로 나누는 건 평균 loss를 사용했기 때문

**### 2.4 SGD와 학습 루프**

- gradient 반대 방향으로 이동하는 이유: gradient는 loss가 증가하는 방향이라 반대로 조금 움직여 loss를 줄이려고
- 파라미터를 제자리에서 갱신해야 하는 이유: 레이어와 params가 같은 배열을 참조하기 때문
- 한 미니배치에서 실행한 네 단계: forward로 예측 점수 구하기 → 정답과 비교해서 loss 계산 → backward로 각 파라미터의 기울기 계산 → optimizer로 파라미터 갱신

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 |  | 값과 shape |
| 초기 loss | `ln(10)`과 비교 |  | 출력층 forward |
| gradient check | 최대 상대 오차 |  | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` |  | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561  |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% |
| 실행 시간 | 19.6s |

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| backward에 loss를 넣으려 함 | loss를 전달해야 미분할 수 있다고 생각 | `criterion.backward(loss)` | 필요한 값은 forward에서 이미 저장함 | 함수 정의에서 인자를 받지 않는 것 확인 |
| 배치 크기를 128로 생각했는데 4가 나옴 | 배치 설정이 잘못된 줄 알았음 | `x_train[:4]` | 학습 셀이 아닌 shape 확인용 셀이었음 | 입력 코드와 `(4, 784)` 출력 비교 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI(ChatGPT) | 역전파, 제자리 갱신, shape 흐름 질문 | TODO 직접 구현 후 테스트 실행 | pytest 오류 확인, 노트북에서 shape 출력 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: 각 층의 입력·출력 shape, 학습의 네 단계
- 아직 설명하기 어려운 개념: 연쇄법칙과 backward 식이 나오는 과정
- 다시 구현한다면 먼저 확인할 것: 작은 입력으로 값과 shape부터 확인하고 전체 학습 돌리기
