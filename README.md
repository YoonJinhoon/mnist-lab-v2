# 🤖 MNIST-LAB 
## 🧠 신경망을 이용한 손글씨 숫자 인식 

> NumPy로 **2-Layer Fully Connected Neural Network**의 핵심 계산을 직접 구현하는 과제입니다.

```text
// 모델
입력 -> Affine 1층 -> ReLU -> Affine 2층 -> logits

// 손실 계산
logits와 정답 -> SoftmaxWithLoss -> 배치 평균 손실
```

- 지도학습은 **데이터에서 입력과 출력의 관계를 배워, 처음 보는 입력에도 예측할 수 있는 모델을 만드는 과정**입니다.
- 이번 과제에서는 MNIST 이미지의 **픽셀을 입력받아 숫자별 점수를 출력하는 함수**를 신경망으로 학습합니다.

## 🙏 모델이 맞혀야 하는 것

> **해당 이미지에 적혀있는 손글씨의 숫자는?**

- MNIST 이미지 한 장은 28x28 픽셀입니다. 각 이미지를 **길이 784의 벡터로 펼치고, 픽셀값을 255로 나눠 0~1 범위로 바꿉니다**.
- 모델은 픽셀 벡터를 받아서 **숫자 `0~9`에 대응하는 점수 10개를 출력합니다**. 점수가 **가장 높은 숫자**가 모델이 이미지를 보고 예측한 숫자입니다.
- 학습에서 바뀌는 값은 두 완전연결층의 **가중치 `W1`, `W2`와 편향 `b1`, `b2`**입니다. 모델은 학습 이미지와 정답을 반복해서 보고 **배치 손실을 줄이는 방향으로 가중치와 편향을 조정합니다**.

## 🔁 학습 루프

> *순전파 -> 손실 계산 -> 역전파 -> 가중치 갱신 -> 과정 반복*
### 🌊 1. 순전파

> `logits = model.forward(x_batch, train=True)      # Forward`

```text
// B는 현재 배치에 들어 있는 이미지 수입니다.
// MNIST 학습 코드 설정은 batch_size=128이며, 마지막 배치의 B는 96입니다.

x (B, 784)
  -> Affine 1층: x @ W1 + b1    (B, 128)
  -> ReLU: h                    (B, 128)
  -> Affine 2층: h @ W2 + b2    (B, 10) <- logits
```

- 첫 Affine 층은 입력 픽셀의 가중합에 편향을 더해 이미지마다 **ReLU에 들어갈 값 128개**를 계산합니다.
- 여기에 ReLU를 적용하면 **양수는 그대로 남고, 0 이하는 0이 됩니다**.
- 두 번째 Affine 층은 ReLU가 출력한 `h`를 받아 숫자 0~9에 대응하는 점수 10개인 **logits**를 계산합니다.

- **ReLU가 필요한 이유**는 두 Affine 층만 연달아 적용하면 `(x @ W1 + b1) @ W2 + b2`를 하나의 **Affine 변환** `x @ W + b`로 합칠 수 있기 때문입니다. ReLU를 사이에 두면 입력에 따라 어떤 은닉 뉴런의 출력이 0이 되는지가 달라져 더 복잡한 패턴을 표현할 수 있습니다.

### 💸 2. 손실 계산

> `loss = criterion.forward(logits, y_batch)        # Loss`

```text
logits (B, 10) + 정답 (B,)
  -> SoftmaxWithLoss.forward()
     -> Softmax: 이미지별 확률 (B, 10)
     -> Cross-Entropy: 정답 클래스 확률로 이미지별 손실 계산 (B,)
     -> 배치 평균 손실 (스칼라)
```

- **Softmax**는 이미지 한 장의 점수 10개인 logits를 합이 1인 확률 10개로 바꿉니다.
  - 코드에서는 **각 행의 모든 점수에서 그 행의 최댓값을 뺀 뒤** 지수 함수를 적용합니다. 가장 큰 지수 항이 `exp(0) = 1`이 되므로 오버플로우를 방지할 수 있습니다.
  - 한 행의 모든 점수에서 최댓값 `m`을 빼면 각 지수 항에 `exp(-m)`이 곱해집니다. 이 계수는 분자와 분모에서 약분되므로 Softmax 결과는 **그대로**입니다.

- **교차 엔트로피**는 이미지 한 장의 정답 클래스에 모델이 부여한 확률 `p`로 손실 `-ln(p)`을 계산합니다.
  - 예를 들어 정답이 `7`일 때, 숫자 `7`에 준 확률이 **0.10이면 손실은 2.3026**, **0.80이면 0.2231**입니다.
  - 점수 10개가 모두 같으면 각 숫자의 확률은 `1/10`이므로 손실은 `ln(10) ≈ 2.30`입니다.

- **배치 손실**은 이미지별 손실의 평균입니다. `SoftmaxWithLoss.forward()`는 이 스칼라 값 하나를 반환합니다.

### ⬅️ 3. 역전파

> `model.backward(criterion.backward())             # Backward`

```text
SoftmaxWithLoss.backward()
  -> dlogits = (확률 - 정답 one-hot) / B    (B, 10)
  -> Affine 2 backward                     (B, 128)
  -> ReLU backward                         (B, 128)
  -> Affine 1 backward                     (B, 784)
```

- **역전파**는 손실이 출력 점수에 얼마나 민감한지부터 계산합니다. 그 기울기를 **앞쪽 층으로 전달하면서 연쇄 법칙으로 각 가중치와 편향에 대한 손실의 기울기를 구합니다**.

- **출력 점수의 기울기**는 `SoftmaxWithLoss.backward()`에서 계산합니다. 
	- 확률 배열을 복사하고 각 이미지의 정답 클래스 위치에서 1을 뺀 뒤, 배치 평균 손실에 맞춰 `B`로 나눕니다. 
	- 예를 들어 정답이 `7`이고 그 확률이 0.80이면, 숫자 `7`의 로짓에 대한 기울기는 `-0.20 / B`입니다. 다른 로짓을 고정한 채 이 점수를 조금 올리면 손실이 줄어듭니다.

- **Affine 층**은 순전파 때 저장한 입력 `x`와 뒤쪽에서 받은 기울기 `dout`으로 다음 값을 계산합니다.
	- `dW = x.T @ dout`는 배치 전체의 기여를 합쳐 가중치별 기울기를 구합니다.
	- 모든 이미지가 같은 편향을 공유하므로 `db = np.sum(dout, axis=0)`으로 각 이미지의 기울기 기여분을 배치 축에서 합산합니다.
	- `dx = dout @ W.T`는 이 층의 입력에 대한 기울기를 구합니다. 두 번째 Affine 층의 `dx`는 ReLU로 전달합니다.

- **ReLU 층**은 순전파에서 **입력이 0 이하였던 위치의 기울기를 0, 양수였던 위치는 받은 기울기를 그대로 전달합니다**.

### 🐦‍🔥 4. 가중치 갱신

> `optimizer.update(model.params, model.grads)      # Update`

```
SGD.update()
	-> (parameter - learning_rate * grads) 수식으로 가중치와 편향 업데이트
```
- **역전파가 기울기를 계산하면, SGD가 그 기울기로 가중치와 편향을 바꿉니다.**
	- `model.backward()`가 모은 `model.grads`를 받아 `params[key] -= self.lr * grads[key]`로 파라미터를 갱신합니다. 
	- `self.lr`은 기울기의 반대 방향으로 얼마나 이동할지 정하는 학습률입니다.

- `train()`은 매 epoch에 학습 데이터를 섞고, 미니배치마다 순전파부터 가중치 갱신까지 반복합니다.

## 📜 학습 결과
![MNIST 학습 손실 곡선. 첫 epoch의 0.4561에서 마지막 epoch의 0.0903까지 감소합니다.](docs/mnist-training-loss.png)
- **실험 설정** 
	- 학습 이미지 개수:  60,000장
	- 테스트 이미지 개수:  10,000장
	- 은닉층 뉴런 개수: 128개
	- SGD 학습률: 0.1
	- 배치 크기: 128
	- 학습 데이터 전체 순회 횟수: 10 epoch
	- 시드 값: 0

- **테스트 정확도**
	- 동일한 테스트 이미지 10,000장에서 학습 전 **9.87%**, 학습 후 **97.05%** 를 기록했습니다. 첫 10장만 따로 비교하면 정답 수는 **1장 → 9장**으로 늘었습니다.

- **학습 손실** 
	- 각 epoch의 배치별 손실을 평균한 값은 첫 epoch의 **0.4561**에서 마지막 epoch의 **0.0903**으로 감소했습니다. 
	- 기록된 학습 시간은 약 **9.8초**입니다.

- **검증**
	- 역전파 결과를 수치 미분과 비교하는 **gradient check를 통과했습니다.**
	- 레이어, SGD, 인공 데이터 학습을 포함한 테스트 **36개**가 통과했습니다.
## 😮‍💨 구현 범위

| Day | 구현 대상                      | 파일                   | 핵심 개념                                  |
| --- | -------------------------- | -------------------- | -------------------------------------- |
| 1   | `Affine.forward`           | `src/layers.py`      | 행렬 곱과 bias broadcasting                |
| 1   | `ReLU.forward`             | `src/activations.py` | 비선형성, backward용 mask 저장                |
| 1   | `SoftmaxWithLoss.forward`  | `src/losses.py`      | logits, 안정적 softmax, 평균 CE loss        |
| 2   | `SoftmaxWithLoss.backward` | `src/losses.py`      | `(probability - one-hot) / batch_size` |
| 2   | `ReLU.backward`            | `src/activations.py` | mask를 이용한 gradient 차단                  |
| 2   | `Affine.backward`          | `src/layers.py`      | `dW`, `db`, `dx`와 chain rule           |
| 3   | `SGD.update`               | `src/optimizers.py`  | gradient 반대 방향의 제자리 갱신                 |
| 3   | `train()`의 네 단계 연결         | `src/training.py`    | Forward, Loss, Backward, Update        |

## ▶️ 실행 방법

### 로컬 (Windows/macOS)

Conda가 설치되어 있다면 Windows에서는 Anaconda Prompt 또는 `conda`를 사용할 수 있는 PowerShell을, macOS에서는 터미널을 엽니다. 저장소를 클론한 뒤 프로젝트 루트에서 아래 명령을 실행합니다.

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
python -m pip install -r requirements.txt
python download_mnist.py
python -m pytest tests/ -v
```

- Jupyter 또는 VS Code에서 `mnist_lab.ipynb`를 열고 Python 3.12의 `mnist-nn` 환경을 커널로 선택합니다. 구성된 Jupyter 환경이 없다면 `python -m pip install jupyterlab`을 실행하고 `python -m jupyterlab`으로 시작할 수 있습니다.
- 자료 로딩, gradient check, 인공 데이터 학습, MNIST baseline을 확인하려면 노트북의 셀을 위에서부터 실행합니다. GPU는 필요하지 않습니다.

### Colab

- 실행하려는 브랜치의 `mnist_lab.ipynb`를 Colab에서 열고 첫 설정 셀부터 실행합니다.
- 팀 저장소 URL과 실행할 브랜치 이름을 입력합니다. 브랜치 이름을 비워 두면 저장소 기본 브랜치를 사용합니다. 공개 저장소는 토큰 입력을 건너뜁니다.
