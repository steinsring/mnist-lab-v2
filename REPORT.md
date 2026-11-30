# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 6 | 안도현, 이종민, 이상민 | 코어타임 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, 128)
-> ReLU                       (B, 128)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, 128)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.
Forward로 모델이 각 이미지를 분류하고, 정답일 확률을 낸다.
그리고 실제 정답과 비교해서 얼마나 틀렸는지 Loss로 알아낸다.
Backward로 갱신해야할, loss로 미분한 기울기를 알아낸다.
이 기울기를 기반으로 가중치와 편향을 업데이트해 정확성을 높인다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x: (B, D), W: (D, H), b: (H,), 출력: (B, H)
- `dW = x.T @ dout`이 되는 이유: 해당 입력 × 해당 출력의 기울기
- `db`를 batch 방향으로 합산하는 이유: 배치의 모든 이미지에 b가 더해져서
- forward 입력을 저장해야 하는 이유: backward에서 forward를 기반으로 계산해서

### 2.2 ReLU

- forward에서 저장한 mask: 입력이 0 이하인 위치를 표시한 bool 배열
- backward에서 gradient가 0이 되는 위치와 이유: 0이하면 어차피 forward에서 영향을 줄 수 없음. 따라서 bacward에서도 동일하게 영향을 줄 수 없다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: 각 이미지에 매긴 점수와 그 이미지가 정답일 확률
- max-shift를 적용한 이유: 오버플로우를 방지
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 확률이 모두 0.1이어서 -ln(0.1)
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 오답이면 손실률을 줄이는 방향으로, 정답이면 정답률을 늘리는 방향으로. 평균을 내서 이미지1장당 틀린걸 알려고

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: loss를 줄이려고
- 파라미터를 제자리에서 갱신해야 하는 이유: 원래 배열을 계속 가리키고 있어서 새 배열을 만들어봤자 갱신이안됨.
- 한 미니배치에서 실행한 네 단계: forward, loss, backward, update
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
| hidden size |  |
| optimizer / learning rate |  |
| epochs / batch size |  |
| 파라미터 수 |  |
| 첫 epoch loss |  |
| 마지막 epoch loss |  |
| 관찰한 정확도 |  |
| 실행 시간 |  |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |
|  |  |  |  |  |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 / 동료 / AI |  |  |  |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
- 아직 설명하기 어려운 개념:
- 다시 구현한다면 먼저 확인할 것:
