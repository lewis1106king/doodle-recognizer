# 낙서 인식기

**English.** A small convolutional network trained on 40 categories from Google's Quick, Draw! dataset and shipped as a 91KB INT8 ONNX model. The site runs entirely in the browser: draw with a mouse or a finger, watch the top five guesses update, play a 20-second prompt game, and inspect the 28×28 input plus the first-layer feature maps. On 16,000 held-out drawings the test accuracy is **85.9%** (top-5 **96.3%**).

직접 학습시킨 AI 낙서 인식기입니다. AI 개발 분야로 지원하려고 만든 개인 프로젝트이고, 데이터를 받아 모델을 학습시키는 일부터 그 모델을 브라우저에서 돌아가게 하는 일까지 한 흐름으로 묶었습니다.

**라이브:** [lewis1106king.github.io/doodle-recognizer](https://lewis1106king.github.io/doodle-recognizer/)

![낙서 인식기. 별을 그리면 상위 예측이 별로 100%가 되고, 아래에 28×28 입력과 첫 번째 층의 특징 지도가 보인다.](docs/hero.png)

![캔버스에 별을 그리는 동안 상위 예측과 특징 지도가 함께 바뀐다.](docs/demo.gif)

## 무엇을 만들었나

40가지 낙서를 읽는 작은 합성곱 신경망을 Quick, Draw! 비트맵으로 학습시키고, ONNX로 내보낸 뒤 ONNX Runtime Web으로 이 페이지 안에서 실행합니다. 그림은 서버로 나가지 않습니다.

- **자유롭게 그리기.** 포인터와 터치, 곡선으로 잇는 획, 되돌리기, 지우기. 그리는 동안 상위 5개 예측의 막대가 움직입니다.
- **20초 안에 그려라.** 무작위로 나온 제시어를 제한 시간 안에 그리면 점수가 오릅니다.
- **모델이 보는 그림.** 신경망에 실제로 들어가는 28×28 입력과, 첫 번째 합성곱 층이 반응한 16장의 특징 지도를 보여 줍니다.

## 모델 카드

| 항목 | 값 |
| --- | --- |
| 구조 | DoodleCNN. Conv 5×5(16) → Pool → Conv 3×3(32) → Pool → Conv 3×3(64) → Pool → Conv 3×3(96) → 전역 평균 풀링 → Linear |
| 파라미터 | 83,032 (약 8.3만) |
| 입력 | 1×28×28, 획은 큰 값, 배경은 0, 255로 나눔 |
| 학습 | 클래스당 2,000장, 8에폭, AdamW, 학습률 0.001, 레이블 스무딩 0.05 |
| 증강 | 확대·축소 0.88–1.12, 이동 ±3px, 약한 잡음. 학습에만 적용 |
| 검증 정확도 | 86.0% (가장 좋았던 8에폭) |
| 학습 정확도 | 86.8% (증강 없이 측정) |
| 테스트 정확도 | **85.9%** |
| 테스트 top-5 | **96.3%** |
| 배포 형식 | ONNX opset 17, 동적 INT8. fp32와 분류 일치 99.6%, 특징 지도 상관 0.9999 |
| 파일 크기 | 91,320바이트 |

클래스 40개: 비행기, 사과, 바나나, 자전거, 새, 책, 나비, 케이크, 자동차, 고양이, 시계, 구름, 왕관, 컵, 개, 도넛, 코끼리, 물고기, 꽃, 기타, 집, 아이스크림, 열쇠, 사다리, 번개, 달, 산, 버섯, 펭귄, 피자, 무지개, 가위, 웃는 얼굴, 뱀, 눈사람, 별, 딸기, 태양, 나무, 우산.

가장 잘 맞힌 쪽은 무지개 96.3%, 자전거 95.8%, 나비 95.8%입니다. 가장 어려운 쪽은 개 49.0%, 새 66.2%, 달 67.5%입니다. 테스트 집합에서 많이 헷갈린 쌍은 아래와 같습니다.

| 정답 | 예측 | 횟수 (각 400장 중) |
| --- | --- | --- |
| 개 | 코끼리 | 86 |
| 열쇠 | 기타 | 45 |
| 달 | 바나나 | 39 |
| 바나나 | 달 | 34 |
| 개 | 고양이 | 28 |
| 고양이 | 개 | 28 |

![테스트 혼동 행렬. 대각선이 진하고, 개와 달 행이 상대적으로 옅다.](training/artifacts/confusion_matrix.png)

![클래스마다 테스트 그림 한 장. 한글 라벨이 붙어 있다.](training/artifacts/sample_grid.png)

![확신이 높았지만 틀린 그림. 우산이 웃는 얼굴로, 달이 바나나로 읽힌 사례가 있다.](training/artifacts/mistakes.png)

학습에만 넣는 증강은 위치와 크기를 조금 흔듭니다. 아래는 원본과 증강된 배치입니다.

![위는 원본, 아래는 이동과 확대가 들어간 증강.](training/artifacts/augment_preview.png)

## 아키텍처

```mermaid
flowchart LR
  subgraph train [학습]
    QD["Quick, Draw!<br/>28×28 비트맵"] --> CNN[DoodleCNN]
    CNN --> ONNX["ONNX INT8<br/>91KB"]
  end
  subgraph site [브라우저]
    Pad[캔버스] --> Crop["바운딩 박스<br/>28×28"]
    Crop --> ORT[ONNX Runtime Web]
    ORT --> Bars[상위 5개]
    ORT --> Maps[1층 특징 지도]
  end
  ONNX --> ORT
```

```mermaid
flowchart TB
  In["입력 1×28×28"] --> C1["Conv 5×5, 16채널 + ReLU"]
  C1 --> P1[MaxPool]
  P1 --> C2["Conv 3×3, 32 + ReLU"]
  C2 --> P2[MaxPool]
  P2 --> C3["Conv 3×3, 64 + ReLU"]
  C3 --> P3[MaxPool]
  P3 --> C4["Conv 3×3, 96 + ReLU"]
  C4 --> Gap[전역 평균 풀링]
  Gap --> Drop["Dropout 0.1<br/>학습에만"]
  Drop --> Fc["Linear, 40클래스"]
  C1 -.-> Vis["브라우저에 보여주는 특징 지도"]
```

배포할 때는 배치 정규화를 합성곱 가중치에 합칩니다. 브라우저 모델은 Conv–ReLU–Pool과 마지막 Linear만 남습니다. 첫 번째 층의 출력은 로짓과 함께 나와서, 사이트가 특징 지도를 다시 계산하지 않아도 됩니다.

## 배운 점

- 28×28로 줄이면 디테일이 사라지고 윤곽만 남습니다. 개 재현율이 49%인 이유가 여기 있습니다. 테스트 그림 중 개로 그려진 것이 코끼리나 고양이로 읽히는 경우가 많았고, 직접 봐도 픽셀만으로는 구분이 어렵습니다.
- 달과 바나나는 둘 다 휘어진 한 획입니다. 서로 39번, 34번 바뀌었습니다. 클래스 이름을 늘리는 것보다, 어떤 모양이 실제로 다른지 고르는 일이 정확도에 더 큰 영향을 줍니다.
- 학습 정확도 86.8%와 테스트 85.9%가 거의 같습니다. 2,000장씩 외운 것이라기보다, 증강과 드롭아웃이 위치와 굵기 차이를 어느 정도 흡수한 결과에 가깝습니다.
- 체감 정확도는 층 수를 늘리기 전에 전처리에서 갈렸습니다. Quick, Draw! 비트맵은 배경이 0이고 획이 255이며 그림이 가운데에 있습니다. 캔버스 낙서도 같은 방식으로 잘라 28×28로 줄이자, 예시로 그린 별이 100%로 맞았습니다.
- 동적 INT8로 줄여도 분류가 fp32와 99.6% 같았습니다. 91KB면 페이지에 실어도 부담이 없고, 서버 없이 그리는 도중에 추론할 수 있습니다.

## 학습하는 법

원본 `.npy`는 용량이 커서 저장소에 넣지 않습니다. `download_data.py`는 파일 앞부분의 헤더와, 파일 전체에 흩어진 구간만 HTTP Range로 받아 클래스당 2,800장을 만듭니다. 받은 뒤 2,000 / 400 / 400으로 나눠 학습, 검증, 테스트에 씁니다. 로컬에 생기는 `training/data/`도 커밋하지 않습니다.

Colab에서 같은 스크립트를 돌리려면 [`training/doodle_recognizer.ipynb`](training/doodle_recognizer.ipynb)를 엽니다. GPU 런타임이면 더 빠르고, CPU여도 이 크기면 충분합니다. 이 저장소를 만든 환경(CPU 4스레드)에서는 데이터 추출부터 8에폭까지 약 3분이 걸렸습니다.

```bash
cd training
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python download_data.py
python train.py --epochs 8
python export_onnx.py
```

`export_onnx.py`는 배치 정규화를 접어 ONNX로 내보내고, 동적 INT8이 fp32와 충분히 같으면 그 파일을 `web/public/model.onnx`에 복사합니다. 지표는 `training/artifacts/metrics.json`과 `web/public/metrics.json`에 남습니다.

## 웹을 실행하는 법

```bash
cd web
npm install
npm run dev
```

개발 서버는 [http://127.0.0.1:5173/doodle-recognizer/](http://127.0.0.1:5173/doodle-recognizer/) 입니다. GitHub Pages도 같은 베이스 경로 `/doodle-recognizer/`를 사용합니다.

```bash
npm test          # Vitest
npm run test:e2e  # Playwright 스모크. Chromium 설치가 필요합니다.
npm run build
```

## 데이터

학습 그림은 [Google Quick, Draw!](https://quickdraw.withgoogle.com/data) 데이터셋의 numpy 비트맵입니다. 라이선스는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)입니다. 카테고리 파일 목록과 형식은 [googlecreativelab/quickdraw-dataset](https://github.com/googlecreativelab/quickdraw-dataset)에 있습니다. 이 프로젝트는 345개 중 놀이로 그리기 좋은 40개만 쓰고, 각 파일에서 구간을 나눠 일부를 뽑았습니다.

코드 라이선스는 MIT입니다. 데이터셋 라이선스와는 별개입니다.

## 프로젝트 구조

```text
training/          다운로드, 학습, 평가, ONNX 내보내기, Colab 노트북
training/artifacts 지표, 혼동 행렬, 체크포인트, 배포된 ONNX
web/               Vite + React + TypeScript + Tailwind
web/public/        model.onnx, labels.json, metrics.json
docs/              히어로 스크린샷과 데모 GIF
.github/workflows  테스트와 GitHub Pages 배포
```

## 기술

PyTorch, ONNX, ONNX Runtime / ONNX Runtime Web, Vite, React, TypeScript strict, Tailwind CSS v4, Vitest, Playwright, GitHub Actions, GitHub Pages. 글꼴은 Pretendard입니다.
