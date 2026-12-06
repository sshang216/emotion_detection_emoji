<div align="center">

<img src="assets/emojis/06.png" width="64" alt="Smiling face">
<img src="assets/emojis/11.png" width="64" alt="Angry face">
<img src="assets/emojis/30.png" width="64" alt="Surprised face">
<img src="assets/emojis/21.png" width="64" alt="Pensive face">
<img src="assets/emojis/14.png" width="64" alt="Raised eyebrow">

# Face to Emoji ✨

**Your expression, a little emoji.**

### Blendshape 기반 실시간 얼굴 표정 이모지 매칭 시스템

*Real-time Facial Expression-to-Emoji Matching with Blendshape Prototypes and User Response Distributions*

![Python](https://img.shields.io/badge/Python-3.12-7597C7?style=flat-square&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-9CCBB8?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-Vision-AEA0DA?style=flat-square&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-28D-F1BF83?style=flat-square&logo=numpy&logoColor=white)
![Model](https://img.shields.io/badge/Final_Model-M3C-F1A8B8?style=flat-square)

졸업프로젝트 · 컴퓨터공학 · 2026

[프로젝트 소개](#-about) · [이모지 목록](#-emoji-gallery) · [시스템 설계](#-how-it-works) · [실행 방법](#-getting-started) · [실험 결과](#-evaluation)

</div>

---

## About

얼굴 표정을 단순히 몇 가지 감정으로 분류하는 대신, 표정의 세부적인 움직임을 분석하여 **30가지 이모지 중 가장 유사한 이모지를 실시간으로 매칭**하는 프로젝트입니다.

MediaPipe Face Landmarker의 Blendshape 값을 28차원 특징 벡터로 재구성하고, 각 이모지의 Prototype과 RMS 거리를 계산합니다. 실제 사용자 10명의 이모지 선택 분포를 기반으로 Prototype을 최적화하고 실시간 환경의 표현 다양성을 검증했습니다.

> 같은 표정이라도 사람마다 선택하는 이모지는 다를 수 있습니다. 본 연구는 이러한 차이를 단일 정답으로 축소하지 않고 응답 분포로 반영합니다.

| ✨ 30 Emojis | 🧩 28 Features | 🗳️ 240 Responses | 🎥 6,426 Frames |
| :---: | :---: | :---: | :---: |
| 매칭 대상 | 재구성 특징 | 실제 사용자 응답 | 실시간 표정 수행 |

### Key Features

- **Real-time Matching** — 웹캠 입력에서 얼굴 표정 특징을 추출하여 이모지를 출력합니다.
- **Interpretable Prototypes** — 각 이모지의 표정 특징을 수치화한 벡터로 표현합니다.
- **Personal Calibration** — 개인의 중립 표정 차이를 보정하고 EMA로 프레임 간 변화를 평활화합니다.
- **Distribution-based Optimization** — 실제 피험자의 응답 분포를 활용하여 Prototype을 보정합니다.
- **Six-model Comparison** — 같은 입력 벡터에서 6개 모델을 동시에 비교하며 특징 및 거리 값을 CSV로 저장합니다.

## 🎨 Emoji Gallery

최종 모델의 클래스 순서는 아래와 같습니다. PNG 파일 번호는 `constants.py`의 `EMOJIS` 순서 및 Prototype 행 번호(1부터 시작)와 일치해야 합니다.

<div align="center">

|  |  |  |  |  |
| :---: | :---: | :---: | :---: | :---: |
| <img src="assets/emojis/01.png" width="52" alt="😀"><br><sub><b>01 · 😀</b><br>활짝 웃음</sub> | <img src="assets/emojis/02.png" width="52" alt="🤣"><br><sub><b>02 · 🤣</b><br>폭소</sub> | <img src="assets/emojis/03.png" width="52" alt="🤭"><br><sub><b>03 · 🤭</b><br>입 가리고 웃음</sub> | <img src="assets/emojis/04.png" width="52" alt="😆"><br><sub><b>04 · 😆</b><br>눈 감고 웃음</sub> | <img src="assets/emojis/05.png" width="52" alt="🙂"><br><sub><b>05 · 🙂</b><br>가벼운 미소</sub> |
| <img src="assets/emojis/06.png" width="52" alt="😊"><br><sub><b>06 · 😊</b><br>따뜻한 미소</sub> | <img src="assets/emojis/07.png" width="52" alt="😉"><br><sub><b>07 · 😉</b><br>윙크</sub> | <img src="assets/emojis/08.png" width="52" alt="😏"><br><sub><b>08 · 😏</b><br>능글맞은 미소</sub> | <img src="assets/emojis/09.png" width="52" alt="😣"><br><sub><b>09 · 😣</b><br>참는 표정</sub> | <img src="assets/emojis/10.png" width="52" alt="😤"><br><sub><b>10 · 😤</b><br>콧김</sub> |
| <img src="assets/emojis/11.png" width="52" alt="😡"><br><sub><b>11 · 😡</b><br>격한 분노</sub> | <img src="assets/emojis/12.png" width="52" alt="😖"><br><sub><b>12 · 😖</b><br>괴로운 표정</sub> | <img src="assets/emojis/13.png" width="52" alt="🤪"><br><sub><b>13 · 🤪</b><br>장난스러운 표정</sub> | <img src="assets/emojis/14.png" width="52" alt="🤨"><br><sub><b>14 · 🤨</b><br>눈썹 치켜뜸</sub> | <img src="assets/emojis/15.png" width="52" alt="😐"><br><sub><b>15 · 😐</b><br>무표정</sub> |
| <img src="assets/emojis/16.png" width="52" alt="😑"><br><sub><b>16 · 😑</b><br>눈 감은 무표정</sub> | <img src="assets/emojis/17.png" width="52" alt="😒"><br><sub><b>17 · 😒</b><br>못마땅함</sub> | <img src="assets/emojis/18.png" width="52" alt="🙄"><br><sub><b>18 · 🙄</b><br>눈 굴림</sub> | <img src="assets/emojis/19.png" width="52" alt="😬"><br><sub><b>19 · 😬</b><br>이를 악묾</sub> | <img src="assets/emojis/20.png" width="52" alt="😞"><br><sub><b>20 · 😞</b><br>실망</sub> |
| <img src="assets/emojis/21.png" width="52" alt="😔"><br><sub><b>21 · 😔</b><br>수심</sub> | <img src="assets/emojis/22.png" width="52" alt="🙁"><br><sub><b>22 · 🙁</b><br>시무룩함</sub> | <img src="assets/emojis/23.png" width="52" alt="🫤"><br><sub><b>23 · 🫤</b><br>난처함</sub> | <img src="assets/emojis/24.png" width="52" alt="🤢"><br><sub><b>24 · 🤢</b><br>메스꺼움</sub> | <img src="assets/emojis/25.png" width="52" alt="😢"><br><sub><b>25 · 😢</b><br>눈물</sub> |
| <img src="assets/emojis/26.png" width="52" alt="😭"><br><sub><b>26 · 😭</b><br>오열</sub> | <img src="assets/emojis/27.png" width="52" alt="😠"><br><sub><b>27 · 😠</b><br>화남</sub> | <img src="assets/emojis/28.png" width="52" alt="😨"><br><sub><b>28 · 😨</b><br>두려움</sub> | <img src="assets/emojis/29.png" width="52" alt="😱"><br><sub><b>29 · 😱</b><br>경악</sub> | <img src="assets/emojis/30.png" width="52" alt="😮"><br><sub><b>30 · 😮</b><br>입 벌린 놀람</sub> |

</div>

> 위 이름은 표정 설명을 위한 참고 명칭입니다. 실제 감정이나 의도를 확정하는 레이블이 아니며, 하나의 얼굴 표정에 여러 이모지가 대응할 수 있습니다.

## 🧠 How It Works

```mermaid
flowchart TD
    A["Webcam / JPG"] --> B["MediaPipe Face Landmarker · 52 Blendshapes"]
    B --> C["Feature Extraction · 28D"]
    C --> D["Neutral Calibration"]
    D --> E["EMA Smoothing · 실시간 입력"]
    E --> F["RMS Distance · 30 Prototypes"]
    F --> G["Nearest Emoji"]
    C -.-> H["정적 이미지 실험"]
    H --> I["실제 응답 분포 기반 Prototype 최적화"]
    I --> F
    classDef soft fill:#FDE8ED,stroke:#DC9BAC,color:#48363D
    classDef mint fill:#E1F3EB,stroke:#89BCA6,color:#29483C
    class A,G soft
    class C,F,I mint
```

### 01 · Feature extraction

52개의 Blendshape 정보를 양측 평균, 좌우 비대칭 및 개별 움직임 등을 포함하는 28차원 특징으로 재구성합니다.

| 특징 | 구성 |
| --- | --- |
| 미소 및 입꼬리 | smile, smile_asym, frown, frown_asym |
| 눈 | eye_wide, eye_wide_asym, eye_squint, blink, blink_asym |
| 눈썹 | brow_down, brow_inner_up, brow_outer_up, brow_asym |
| 볼 및 코 | cheek_squint, nose_sneer, cheek_puff |
| 입 및 턱 | mouth_press, mouth_dimple, dimple_asym, mouth_stretch, mouth_upper_up, mouth_pucker, mouth_funnel, jaw_open, mouth_close, mouth_shift |
| 시선 | gaze_up, gaze_side |

실제 벡터의 열 순서는 `constants.py` 및 `model_matrices/schema.json`을 기준으로 합니다.

### 02 · Neutral calibration & smoothing

초기 45프레임 동안 중립 표정을 수집하고 특징별 중앙값을 기준 벡터로 설정합니다. 현재 특징에서 기준값을 빼고 [0, 1] 범위로 제한한 뒤, 실시간 입력에 EMA(α = 0.30)를 적용합니다.

### 03 · Prototype classifier

각 이모지를 28차원 Prototype으로 정의합니다. 최종 Prototype 행렬의 크기는 **30 × 28**이며, 중립 이모지 😐의 벡터는 0으로 유지합니다.

$$
d_e(F)=\sqrt{\frac{1}{28}\sum_{j=1}^{28}(F_j-P_{e,j})^2}
$$

가장 작은 RMS 거리를 가지는 이모지를 출력합니다.

$$
\hat e=\operatorname{argmin}_e\ d_e(F)
$$

### 04 · User response distribution

사진별 실제 사용자 선택 빈도를 정규화한 분포를 $p_i$라고 할 때, 모델의 RMS 거리 제곱을 softmax로 변환한 분포 $q_i$와 비교합니다. M3는 평균 KL Divergence에 기존 Prototype과의 차이를 제한하는 정규화 항을 더해 최적화합니다. 분포 평가의 temperature는 0.01입니다.

$$
D_{\mathrm{KL}}(p_i\parallel q_i)=\sum_e p_{i,e}\log\frac{p_{i,e}}{q_{i,e}}
$$

실시간 출력 자체는 확률 샘플링이 아닌 최소 거리 기반 선택을 사용합니다.

## 🧸 Getting Started

### 1. Environment

- Python 3.12 (연구 실행 환경)
- MediaPipe 0.10.21 (MacBook에서 실험한 버전)
- OpenCV, NumPy
- 모델 재학습 및 분석 시 SciPy, pandas 추가 필요
- 웹캠 및 카메라 접근 권한

### 2. Installation

```bash
git clone -b emoji-list-revision-v1 https://github.com/sshang216/emotion_detection_emoji.git
cd emotion_detection_emoji

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install mediapipe==0.10.21
```

실험 및 분석 기능을 사용할 경우:

```bash
python -m pip install scipy pandas
```

최초 메인 실행 시 Face Landmarker 모델이 없다면 `models/face_landmarker.task`를 자동 다운로드합니다.

### 3. Run the final application

```bash
python main.py
```

1. 웹캠을 바라보고 무표정 상태로 초기 보정이 끝날 때까지 기다립니다.
2. 표정을 바꾸면 가장 가까운 Prototype의 이모지가 화면에 표시됩니다.
3. `q` 또는 `Esc`를 눌러 종료합니다.

최종 모델이 정상적으로 적용되었는지 확인하려면:

```bash
python -c "from prototypes import PROTOTYPE_VERSION, P; print(PROTOTYPE_VERSION, P.shape)"
```

예상 결과: `real-only-M3C-demo-final (30, 28)`

### 4. Compare six models

```bash
python m4_followup/compare_six/compare_live.py --camera 0
```

동일한 카메라 프레임에서 공통 특징 벡터를 추출하여 M0, M2, M3, M3C, M4, M4B를 동시에 비교합니다. 이 실행에는 Face Landmarker 모델 파일이 미리 준비되어 있어야 합니다.

| Key | Action | Key | Action |
| :---: | --- | :---: | --- |
| 0 | Neutral 😐 | 4 | Surprise 😮 |
| 1 | Happy 😊 | 5 | Suspicion 🤨 |
| 2 | Sad 😢 | 6 | Transition |
| 3 | Anger 😠 | R / Q | Recalibrate / Quit |

실험별 `frames.csv`, `summary.csv`, `emoji_frequency.csv`, 모델 행렬 및 실행 설정이 기록됩니다. 결과 폴더는 GitHub 업로드 대상에서 제외하는 것을 권장합니다.

## 🧪 Research

### Experiment design

| 데이터 | 규모 | 활용 목적 |
| --- | ---: | --- |
| 정적 얼굴 이미지 | 19명 × 8표정 = 152장 | 초기 Prototype 보정 및 출력 분포 진단 |
| 실제 사용자 설문 | 10명 × 24장 = 240응답 | 응답 분포 학습 및 검증 |
| 사진 인물 단위 LOSO | 3개 fold | 학습 인물과 검증 인물 분리 |
| 실시간 비교 실험 | 3회, 6,426 표정 프레임 | 동일 특징 벡터 기반 출력 비교 |

초기에는 단일 연구자의 라벨링 및 가상 응답으로 검증 절차를 탐색하였으나, 최종 실제 응답 기반 모델 학습에는 가상 응답을 사용하지 않았습니다.

### Model evolution

| Model | Prototype design |
| :---: | --- |
| M0 | 수동 설계 및 초기 이미지 기반 보정 Prototype |
| M1 | 실제 사용자 최빈 응답 기반 중심 벡터 |
| M2 | 실제 사용자 전체 응답 분포 기반 가중 중심 벡터 |
| M3 | 실제 응답 분포의 KL Divergence 최소화 |
| **M3C** 🌟 | M0 75% + M3 25% 혼합 |
| M4 | 기존 양수 계수 대비 ±25% 범위에서 KL 최적화 |
| M4B | M3 반영 최대 25%, 기존 벡터 크기 대비 변화량 최대 35% |

## 📊 Evaluation

### Static expression evaluation

실제 응답이 있는 24장에 대해 사진 인물 단위 LOSO(Leave-One-Subject-Out) 교차검증을 수행했습니다. 낮은 KL 값은 모델이 예측한 분포가 사용자 응답 분포와 더 가까움을 의미합니다.

| Model | KL ↓ | Top-1 ↑ | Human Top-3 ↑ |
| :---: | ---: | ---: | ---: |
| M0 | 1.5668 | 29.17% | 54.17% |
| M1 | 1.5800 | 25.00% | 50.00% |
| M2 | 1.5697 | 25.00% | 45.83% |
| M3 | **1.5269** | 33.33% | **62.50%** |
| **M3C** | **1.5348** | 29.17% | 50.00% |
| M4 | 1.5668 | 29.17% | 50.00% |
| M4B | 1.5527 | **37.50%** | 58.33% |

Top-1은 모델의 첫 번째 예측이 사용자 최빈 응답과 일치하는 비율(동률 허용)이며, Human Top-3은 모델의 첫 번째 예측이 실제 사용자 응답 상위 3개 범위에 포함되는 비율(양의 응답 및 동률 허용)입니다.

### Real-time expression evaluation

3회의 표정 수행 기록에서 중립 및 전환 구간을 제외한 6,426 프레임을 비교했습니다. M4/M4B의 앞선 두 기록 결과는 저장된 벡터 재실행으로 산출했습니다.

| Model | 그룹 일치율 ↑ | 표정 중 😐 출력 ↓ | 특정 5종 집중 ↓ |
| :---: | ---: | ---: | ---: |
| M0 | 28.68% | 16.71% | 24.73% |
| M2 | 30.22% | 15.25% | 22.38% |
| M3 | 23.93% | 53.97% | 77.17% |
| **M3C** | **32.31%** | 22.84% | 29.85% |
| M4 | 29.77% | **13.49%** | **20.95%** |
| M4B | 30.44% | 18.95% | 25.99% |

특정 5종은 😉 🤪 😤 😨 😐입니다. 그룹 일치율은 사후 설정한 이모지 그룹과 수행 표정의 일치 정도를 나타내는 기술적 참고 지표로, 설문 기반 정확도와 구분합니다. 연속 프레임은 독립적인 표본이 아닙니다.

### 🌟 Final demo model · M3C

> **M3C = 0.75 × M0 + 0.25 × M3**

M3는 정적 응답 분포를 가장 잘 재현했으나 실시간 환경에서 무표정 및 특정 이모지의 출력 집중 현상이 나타났습니다. M3C는 기존 Prototype을 보존하면서 실제 사용자 학습 결과를 일부 반영하여 실시간 그룹 일치율을 개선했습니다.

| KL Divergence | 실시간 그룹 일치율 | 표정 중 😐 출력 |
| :---: | :---: | :---: |
| 1.5348 | 32.31% | 22.84% |
| M0 대비 감소 | 비교 모델 중 최고 | M3 대비 31.13%p 감소 |

M3C는 현재 연구 조건에서 선정한 최종 **시연용** 모델이며, 모든 사용자에게 최적이라는 의미는 아닙니다.

## 📁 Project Structure

```text
emotion_detection_emoji/
├── main.py                    # 실행 진입점
├── app.py                     # 웹캠 및 이모지 시각화
├── classifier.py              # RMS 거리 기반 분류
├── constants.py               # 30개 클래스 및 특징 정의
├── feature_extractor.py       # 특징 추출, 중립 보정, EMA
├── prototypes.py              # 최종 M3C Prototype
├── dataset_batch_main.py      # 정적 이미지 일괄 분석
├── result_viewer.py           # 결과 시각화
├── survey_gui.py              # 설문 인터페이스
├── validation_main.py         # 초기 검증 코드
├── assets/
│   └── emojis/                # 01.png ~ 30.png
├── models/                    # Face Landmarker 모델
├── m4_followup/
│   ├── build_m4.py            # 보정 모델 생성
│   ├── analyze_live.py        # 실시간 벡터 분석
│   ├── compare_six/
│   │   ├── compare_live.py    # 6개 모델 동시 비교
│   │   └── model_matrices/    # 비교 행렬 및 스키마
│   └── results/               # 연구 결과 (공유 가능한 요약만)
├── requirements.txt
└── README.md
```

이전 실제 응답 학습 패키지 및 원본 연구 데이터가 별도로 보관되어 있다면, `m4_followup/README.md`의 재현 절차에 따라 모델을 다시 생성할 수 있습니다.

## 🌱 Limitations

- 얼굴의 움직임만으로 사용자의 실제 내면 감정이나 의도를 확정할 수 없습니다.
- 손으로 입을 가리는 🤭, 눈물을 흘리는 😢·😭, 혀를 내미는 🤪, 얼굴색이 변하는 🤢 등의 시각적 요소는 현재 특징에서 직접 측정하기 어렵습니다.
- 실제 응답 설문의 사진 수와 인물이 제한적이며, 기존 M0도 전체 152장 데이터의 초기 분석을 활용했습니다.
- 실시간 기록은 한 사람의 반복 수행이며 모델 보정 및 선정 과정에서 탐색적으로 사용했습니다. 독립 평가 또는 일반화 성능을 입증하지 않습니다.
- 원본 얼굴 이미지, 개인별 설문 응답, 영상 및 세부 프레임 벡터는 공개 저장소에 업로드하지 않는 것을 원칙으로 합니다. 이모지 PNG 및 외부 데이터는 각 원본의 이용 조건을 따릅니다.

## 🛠️ Tech Stack

| Component | Technology |
| --- | --- |
| Language | Python |
| Face tracking | MediaPipe Face Landmarker |
| Computer vision | OpenCV |
| Numerical computation | NumPy |
| Optimization | SciPy |
| Data analysis | pandas |
| Version control | Git / GitHub |

<div align="center">

---

**Face to Emoji** · Graduation Project 2026

🙂 ✦ 😮 ✦ 😊 ✦ 😠 ✦ 🤨

*Making expressions a little more expressive.*

</div>
