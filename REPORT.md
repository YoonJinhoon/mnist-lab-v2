# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302호 | 11팀 | 양웅진, 윤진훈 | 각자 브랜치에서 전부 구현 (MNIST 발표: 양웅진, GPT 발표: 윤진훈) |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

baseline 실행 기준 B = 128 (마지막 배치는 96), H = 128

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

- **Loss는 Forward의 출력이 있어야** 계산된다. logits가 있어야 softmax 확률과 교차 엔트로피를 낼 수 있다.
- **Backward는 Loss에서 출발해 거꾸로** 간다. 출력층 gradient `(확률 - 정답) / B`가 시작점이고, 각 층은 Forward 때 저장한 값(Affine의 `x`, ReLU의 `mask`)을 꺼내 쓴다. 그래서 Forward가 먼저 돌아야 한다.
- **Update는 Backward가 만든 gradient가 있어야** 파라미터를 고칠 수 있다.
- 비유로 정리하면, 연습 문제 128개를 풀고(Forward) → 채점하고(Loss) → 오답 원인을 찾고(Backward) → 개념을 조금 고친다(Update). 이것을 미니배치마다 반복한다(한 epoch에 469번, 10 epoch).

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x (B, 784) @ W (784, 128) → (B, 128). 여기에 b (128,)가 broadcasting으로 이미지마다 똑같이 더해진다.
- `dW = x.T @ dout`이 되는 이유: dW는 W와 shape이 같아야 해서 x를 뒤집어야 한다. x.T (784, B) @ dout (B, 128) → (784, 128) = W의 shape.
- `db`를 batch 방향으로 합산하는 이유: forward에서 b (128,) 한 줄이 broadcasting으로 B장의 이미지 모두에 똑같이 더해졌다. 그래서 b의 한 칸은 B장 모두의 loss에 영향을 주고, 그 영향을 모두 더해야 b의 gradient가 된다. `np.sum(dout, axis=0)`으로 (B, 128)을 세로로 합치면 (128,)이 되어 b와 shape이 같다.
- forward 입력을 저장해야 하는 이유: Affine.backward에서 x를 재사용하기 위해서다. backward는 dout만 받고 불리기 때문에, dW = x.T @ dout을 계산하려면 forward 때 받은 x를 self.x에 저장해 둬야 한다.

### 2.2 ReLU

- forward에서 저장한 mask: 입력 x에서 `x <= 0`인 자리를 True로 표시한 배열이다. x와 shape이 같다(배치 × 은닉 = (B, 128)). x의 원소마다 `<= 0` 비교를 한 결과다.
  - 손으로 확인: x = `[[-2, 3], [0.5, -1]]` → mask = `[[True, False], [False, True]]`, 출력 = `[[0, 3], [0.5, 0]]`. 원래 x는 `copy()` 덕분에 바뀌지 않는다.
- backward에서 gradient가 0이 되는 위치와 이유: **forward 때 입력이 0 이하였던 자리**다.
  - 확인: forward에 `[-1, 2, 0, 3]`, backward에 `[10, 10, 10, 10]`을 넣으면 `[0, 10, 0, 10]`이 나왔다. 0번(-1), 2번(0) 자리가 0이 됐다.
  - 이유: ReLU는 x <= 0 구간이 y = 0인 가로 직선(기울기 0), x > 0 구간이 y = x(기울기 1)다. backward는 넘어온 gradient에 이 기울기를 곱한다. 그래서 x > 0이던 자리는 그대로 통과하고, x <= 0이던 자리는 0이 된다. 그 자리를 표시해 둔 것이 mask라서 forward의 mask를 그대로 재사용할 수 있다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 두 번째 Affine이 낸 점수 10개로, 음수도 되고 합이 1이 아니어도 된다. 확률은 logits에 softmax를 씌운 것으로, 범위가 0~1이고 한 행(이미지 한 장)의 합이 1이다. softmax는 크기 순서를 바꾸지 않는다(exp가 단조 증가).
- max-shift를 적용한 이유: exp는 입력이 크면 64비트 범위를 넘어 `inf`가 되고(e^710부터), `inf / inf = nan`이 되어 loss가 망가진다. 각 행에서 그 행의 최댓값을 빼면 모든 값이 0 이하가 되어 exp가 1 이하로 유지된다. 분자와 분모가 똑같이 exp(최댓값)으로 나눠질 뿐이라 softmax 결과는 수학적으로 같다.
  - 손으로 확인: `[[1, 3, 2], [5, 5, 0]]` → 행별 최댓값 `[[3], [5]]` → `[[-2, 0, -1], [0, 0, -5]]`.
  - 행마다 해야 하므로 `axis=1, keepdims=True`를 쓴다. (책 3장에서 만든 softmax는 배열 전체의 max와 sum을 써서, 배치를 넣으면 이미지 한 장의 확률 합이 0.0015가 되는 버그가 있었다.)
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: logits가 모두 같으면 softmax 확률은 10개 모두 0.1이다. 정답이 몇 번이든 정답 칸 확률이 0.1이므로 loss = -log(0.1) = log(10) ≈ 2.3026이다. 실제 초기 loss 2.4359도 이 근처라 정상이다(학습 전에는 거의 고르게 찍기 때문).
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: logits의 각 칸을 어느 쪽으로 바꿔야 loss가 줄어드는지를 나타낸다.
  - 정답 칸은 (확률 - 1)이라 음수다 → 그 점수를 올려야 loss가 준다.
  - 나머지 칸은 (확률 - 0)이라 양수다 → 그 점수를 내려야 loss가 준다.
  - 확률이 정답에 가까울수록 값이 0에 가까워진다(고칠 게 적다).
  - 한 행의 합은 1 - 1 = 0이다(확률 합 1, one-hot 합 1). 테스트 `sums_to_zero`가 이것을 확인한다.
  - batch_size로 나누는 이유는 forward에서 loss를 batch 평균으로 냈기 때문이다.
  - 구현에서는 one-hot을 만들지 않고, 확률을 복사한 뒤 `np.arange(B), y_true` 자리에서 1을 뺐다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient는 "그 값을 조금 늘리면 loss가 얼마나 늘어나는가"다. 양수면 늘릴수록 loss가 커지니 줄여야 하고, 음수면 그 반대다. L(w) = w², w = 3이면 gradient가 +6이다. w를 3.1로 늘리면 L이 9.61로 커지고, 2.9로 줄이면 8.41로 작아진다. 그래서 `param -= lr * grad`로 반대 방향으로 조금(lr = 0.1배) 옮긴다.
  - 예: W1의 어떤 칸이 0.50, gradient가 0.20이면 0.50 - 0.1 × 0.20 = 0.48.
- 파라미터를 제자리에서 갱신해야 하는 이유: Affine 층은 `params` dict와 **같은 배열 객체**를 공유한다. `params[key] = params[key] - ...`처럼 새 배열을 만들어 대입하면 dict만 새 배열을 가리키고 Affine은 예전 배열을 계속 본다. 그러면 층의 출력이 바뀌지 않아 학습이 안 된다. `-=`는 같은 배열의 내용을 직접 바꾸므로 층에도 반영된다. 테스트 `update_is_in_place`가 이것을 확인한다.
- 한 미니배치에서 실행한 네 단계:
  1. Forward: `logits = model.forward(x_batch, train=True)` → (128, 784)에서 (128, 10)
  2. Loss: `loss = criterion.forward(logits, y_batch)` → 숫자 1개
  3. Backward: `model.backward(criterion.backward())` → dW1, db1, dW2, db2 (각각 W, b와 같은 shape)
  4. Update: `optimizer.update(model.params, model.grads)` → 101,770개 파라미터를 제자리에서 갱신

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Day 1 13 passed, Day 2 26 passed (`selfcheck --day 1/2`) | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln(10) = 2.3026, 정상 범위 2.0~2.8 안). 첫 sample 확률 합 1.000000 | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.00e+00 (허용 1e-06). 제공 코드가 절대 차이 1e-8 이하를 0으로 처리하므로, 차이가 1e-8보다 작다는 뜻 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터, Adam lr 0.001, 5 epochs | 1.650 -> 0.007, 모든 parameter 변화 True | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `python tools/selfcheck.py --all` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 (epoch 1 평균) |
| 마지막 epoch loss | 0.0903 (10 epoch 모두 감소: 0.4561, 0.2478, 0.1990, 0.1681, 0.1464, 0.1300, 0.1169, 0.1067, 0.0979, 0.0903) |
| 관찰한 정확도 | 97.05% (시험 데이터 10,000장) |
| 실행 시간 | 24.6초 (CPU, seed 0) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

시험 데이터 앞 10장으로 비교했다.

```text
정답        : [7 2 1 0 4 1 4 9 5 9]
학습 전 예측 : [3 2 2 3 2 2 2 2 1 0]   (1장만 맞음)
학습 후 예측 : [7 2 1 0 4 1 4 9 6 9]   (9장 맞음, 5를 6으로 틀림)
```

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| `SoftmaxWithLoss.forward` 1단계를 못 씀 | 행/열이 헷갈린다 (axis=0과 1을 구분 못 함) | `[[1, 3, 2], [5, 5, 0]]` (2×3) | axis=1은 행마다 결과가 하나씩 나오고, keepdims=True여야 (2, 1) 모양이 되어 행마다 뺄 수 있음 | `>>>`에서 `[[3], [5]]`, `[[-2, 0, -1], [0, 0, -5]]`가 손계산과 같음 → Forward 테스트 6개 통과 |
| `TypeError: sum() got an unexpected keyword argument 'exis'` | 에러 메시지에 찍힌 단어가 틀렸다 | 테스트 실행 출력 | `axis`를 `exis`로 오타 | 수정 후 Forward 테스트 6개 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI (Claude) | Day 1 용어(forward, Affine, logits 등)를 3장 `predict()` 코드와 짝지은 설명 | 과제 문서와 docstring을 먼저 읽었으나 단어 대부분을 몰라서 질문함 | 테스트 통과 |
| AI (Claude) | `ReLU.forward`: `copy()`와 불리언 인덱싱 문법 예제 | TODO 1 `self.mask = x <= 0`은 직접 씀. TODO 2는 예제를 보고 작성 | 2×2 입력으로 mask와 출력을 손으로 예측 → 테스트 3개 통과 |
| AI (Claude) | `SoftmaxWithLoss.forward`: `axis=1, keepdims=True`, `np.clip` 설명과 빈칸 뼈대 코드 | 1단계(행별 최댓값 빼기)를 손으로 먼저 계산함. 코드는 문법을 몰라 뼈대를 받아 작성 | `>>>`에서 손계산과 비교 → 테스트 6개 통과 |
| AI (Claude) | `SoftmaxWithLoss.backward`: 빈칸 뼈대 코드 | docstring의 구현 순서를 읽음. `>>>`에서 정답 칸 빼기를 먼저 실행해 봄 | `>>>`에서 정답 칸만 1 줄어드는지 확인, 행 합 0 → 테스트 5개 통과 |
| AI (Claude) | `ReLU.backward`: forward 코드 패턴을 재사용하라는 빈칸 뼈대 | forward와 같은 모양이라는 안내를 듣고 `dout.copy()` 등을 직접 씀 | `[-1, 2, 0, 3]` 입력으로 0이 되는 자리 확인 → 테스트 2개 통과 |
| AI (Claude) | `Affine.backward`: 과제 문서의 식을 코드 이름으로 바꾸는 법, 식마다 shape 확인 | 문서의 식에서 이름만 바꿔 세 줄을 직접 씀 | 테스트 5개 + gradient check 통과 |
| AI (Claude) | `SGD.update`: docstring의 틀린 예시를 `-=`로 고치는 법, 딕셔너리와 for문 설명 | 처음에 갱신 줄과 for문 순서를 거꾸로 써서 고침 | 테스트 4개 통과(제자리 갱신 포함) |
| 과제 문서 8절 | `train()`의 네 줄을 그대로 옮김 | 문서 8절을 확인 | Smoke 테스트 6개 통과 |
| VS Code AI 자동완성 | `SoftmaxWithLoss.forward` 작성 중 코드 제안이 떴음 → 이후 이 폴더에서 비활성화 | - | `>>>` 확인과 테스트로 검증 |
| 교재 | 『밑바닥부터 시작하는 딥러닝 1』 1~3장, 4.1~4.2 | 직접 정독하고 예제를 필사·실행함 | 위 테스트들 |
| AI (Claude) | 이 REPORT의 측정값 정리와 2절·7절 설명 문장의 초안 | 각 질문에 먼저 내 말로 답함(2.1의 shape과 x 저장 이유, logits와 확률, ln(10), ReLU의 0 위치 등) | 문장의 숫자는 모두 내 코드로 직접 실행한 결과(테스트, baseline, Smoke, 초기 loss)와 대조함 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
  - gradient: 그 값을 아주 조금 늘렸을 때 loss가 몇 배로 늘어나는가. 파라미터 칸마다 구하므로 원래 배열과 shape이 같다. 부호와 반대 방향으로 옮기면 loss가 준다.
  - 연쇄법칙: 계산이 사슬처럼 이어져 있으면, 고리마다 배수를 구해 곱한다. 그래서 backward는 loss에서 시작해 거꾸로 가며, 각 층은 받은 dout에 자기 고리의 배수를 곱해 왼쪽 층에 dx로 넘긴다. 이 dx가 왼쪽 층의 dout이 된다.
  - Affine backward: 숫자 하나짜리 y = xw + b에서 dw = x·dout, db = dout, dx = w·dout이다. 행렬에서는 결과가 W, b, x와 shape이 같도록 dW = x.T @ dout, db = sum(dout, axis=0), dx = dout @ W.T가 된다.
  - Softmax+CE backward: L = -a_k + log Σe^(a_i)를 a_j로 미분하면 p_j - t_j가 된다.
  - 제자리 갱신: 파이썬의 대입은 같은 배열에 이름표를 하나 더 붙이는 것이라, 층과 params가 같은 배열을 공유한다. 새 배열을 대입하면 층은 예전 배열을 보고, `-=`로 내용을 바꿔야 층에도 반영된다.
  - forward의 shape 흐름: (B, 784) → (B, 128) → (B, 128) → logits (B, 10) → loss 숫자 1개
  - logits와 확률의 차이, 초기 loss가 ln(10) 근처인 이유
  - softmax의 max-shift와, 그것을 행마다 해야 하는 이유(axis=1, keepdims=True)
  - ReLU backward에서 gradient가 0이 되는 위치
  - dW, db, dx가 각각 W, b, x와 shape이 같아야 한다는 규칙
  - Forward → Loss → Backward → Update의 순서, 미니배치와 epoch(한 epoch에 469번 갱신)
- 아직 설명하기 어려운 개념 (과제 범위를 넘어 더 확인하고 싶은 질문):
  - 이번 과제는 손실 함수가 볼록이 아니라서 SGD가 최솟값에 도달한다는 보장이 없다. 그런데도 10 epoch 동안 loss가 매번 줄었다. 비볼록 문제에서 미니배치 SGD가 잘 내려가는 이유는 어디까지 이론으로 설명되는가?
  - 학습률 0.1, 배치 128은 문서가 정한 baseline이다. 학습률을 크게 하거나 배치를 줄이면 loss 곡선이 어떻게 달라지는가? (이번에는 baseline 1회만 실행했다.)
  - 훈련 loss 감소가 일반화를 보장하지는 않는다. 이번에는 시험 정확도(97.05%)만 쟀다. 훈련 정확도와 비교해 오버피팅 정도를 재면 얼마가 나오는가?
  - Softmax와 Cross Entropy를 묶으면 gradient가 `(확률 - 정답)`으로 단순해진다. 오차제곱합처럼 다른 손실 함수와 묶으면 gradient는 어떤 모양이 되는가?
- 다시 구현한다면 먼저 확인할 것:
  - 구현 전에 연쇄법칙(교재 5.2)과 각 계층의 역전파(5.5~5.6)를 먼저 정리한다.
  - 함수마다 작은 배열로 `>>>`에서 손계산과 비교한 뒤 코드에 옮긴다.
  - 테스트 이름을 문장으로 읽어 무엇을 검사하는지 먼저 파악한다.
  - 에러 메시지의 마지막 줄에 찍힌 단어부터 본다(오타 `exis`, `one_hot_lable`, `linestylem` 모두 거기서 찾았다).
