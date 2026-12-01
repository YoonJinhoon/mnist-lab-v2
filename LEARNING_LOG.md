# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1~3

### 오늘 직접 구현한 것

- Day 1: `Affine.forward`, `ReLU.forward`, `SoftmaxWithLoss.forward`
- Day 2: `SoftmaxWithLoss.backward`, `ReLU.backward`, `Affine.backward`
- Day 3: `SGD.update`, `train()`의 Forward → Loss → Backward → Update 연결
- 결과: `python tools/selfcheck.py --all` 36 passed, gradient check 통과

### 오늘 확인한 shape와 수식

- 입력/출력 shape: x (B, 784) → Affine 1 (B, 128) → ReLU (B, 128) → Affine 2 logits (B, 10) → loss 숫자 1개. backward는 dW1 (784, 128), db1 (128,), dW2 (128, 10), db2 (10,).
- 손으로 확인한 계산:
  - ReLU: x = `[[-2, 3], [0.5, -1]]` → mask `[[True, False], [False, True]]`, 출력 `[[0, 3], [0.5, 0]]`
  - 행별 max 빼기: `[[1, 3, 2], [5, 5, 0]]` → `[[-2, 0, -1], [0, 0, -5]]`
  - logits가 모두 같으면 확률 0.1씩 → loss = -log(0.1) = ln(10) ≈ 2.3026
  - ReLU backward: forward `[-1, 2, 0, 3]`, backward `[10, 10, 10, 10]` → `[0, 10, 0, 10]`
- 반드시 성립해야 하는 조건:
  - softmax 확률은 행마다 합이 1
  - dW, db, dx는 각각 W, b, x와 shape이 같다
  - SoftmaxWithLoss backward의 행 합은 0
  - SGD는 제자리(`-=`)에서 갱신한다

### 막힌 지점과 해결 과정

- 증상: `SoftmaxWithLoss.forward` 1단계에서 `axis=1, keepdims=True`가 무슨 뜻인지 몰라서 코드를 못 씀
- 내가 세운 가설: 행/열이 헷갈려 하는 것 같다. (axis=0과 1을 구분 못 함)
- 시도 1: `[[1, 3, 2], [5, 5, 0]]`라는 2×3 배열에 axis=1을 적용해서 max 값을 `[[3], [5]]`로 알아냈다.
- 시도 2: `[[1, 3, 2], [5, 5, 0]]`에서 `[[3], [5]]`를 빼서 `[[-2, 0, -1], [0, 0, -5]]`가 나왔다. 손으로 계산한 값과 같았다.
- 해결:
  - axis=1은 행마다 결과가 하나씩 나온다.
  - keepdims=True면 (2, 3)이 (2, 1)이 되어, 원래 배열에서 행마다 뺄 수 있다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | Day 1 용어(forward, Affine, logits 등)를 3장 `predict()` 코드와 짝지은 설명 | 테스트 통과 |
| AI (Claude) | `ReLU.forward`: `copy()`와 불리언 인덱싱 문법 예제 | 2×2 입력으로 mask와 출력을 손으로 예측 → ReLU Forward 테스트 3개 통과 |
| AI (Claude) | `SoftmaxWithLoss.forward`: `axis=1, keepdims=True`, `np.clip` 설명과 빈칸 뼈대 코드 | `>>>`에서 손계산과 비교(행별 최댓값 빼기, 행 합 = 1) → 테스트 6개 통과 |
| AI (Claude) | `SoftmaxWithLoss.backward`: 빈칸 뼈대 코드 | `>>>`에서 정답 칸만 1 줄어드는지 확인, 행 합 0 → 테스트 5개 통과 |
| AI (Claude) | `ReLU.backward`: forward 코드 패턴을 재사용하라는 빈칸 뼈대 | `[-1, 2, 0, 3]` 입력으로 0이 되는 자리 확인 → 테스트 2개 통과 |
| AI (Claude) | `Affine.backward`: 과제 문서의 식을 코드 이름으로 바꾸는 법, 식마다 shape 확인 | 테스트 5개 + gradient check 통과(허용 상대 오차 1e-6) |
| AI (Claude) | `SGD.update`: docstring의 틀린 예시를 `-=`로 고치는 법, 딕셔너리와 for문 설명 | 테스트 4개 통과(제자리 갱신 포함) |
| 과제 문서 8절 | `train()`의 네 줄을 그대로 옮김 | Smoke 테스트 6개 통과 |
| VS Code AI 자동완성 | `SoftmaxWithLoss.forward` 작성 중 코드 제안이 떴음 → 이후 이 폴더에서 비활성화 | 해당 코드는 `>>>` 확인과 테스트로 검증 |
| 교재 | 3장(신경망, softmax), 4.2(교차 엔트로피), 1.5.6(불리언 인덱싱) | 위 테스트들 |

### 코드 없이 답할 질문 3개

1. logits와 확률은 어떻게 다른가? → logits는 음수도 되고 합이 1이 아니어도 된다. 확률은 0~1이고 행마다 합이 1이다.
2. ReLU backward에서 gradient가 0이 되는 위치는? → forward 때 입력이 0 이하였던 자리
3. gradient check는 어떤 두 gradient를 비교하는가? → 식으로 구한 기울기(backward)와, 파라미터를 실제로 조금 움직여서 잰 기울기(수치 미분)
