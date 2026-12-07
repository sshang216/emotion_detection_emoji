# 실제 응답 기반 모델 보정 및 실시간 비교 (2026-12-07)

## 구성
- `results/prototypes_real_M4.py`: 기존 양수 계수 ±25% 제한 KL 최적화.
- `results/prototypes_real_M4B.py`: M3 변화 방향을 보존하되 이모지별 벡터 이동량 제한.
- `results/all_oof_summary.csv`: 실제 응답 10명, 24장, 사진 인물 기준 3-fold LOSO 결과.
- `results/live_metrics.csv`: 지정한 표정 구간별 모델 결과, POOLED는 유효 기록 통합.
- `results/live_frequency.csv`: 이모지별 횟수 (0회 포함).
- `results/run_audit.csv`, `segments.csv`: 기록 건강상태 및 구간별 시작/끝.
- `results/static_152_diagnostic.csv`: 기존 JPG 벡터의 출력 분포 진단 (독립 검증 아님).
- `results/coefficient_changes.csv`: 840 계수의 변화.
- `compare_six/`: M0, M2, M3, M3C, M4, M4B 동시 비교 (원본 main 변경 없음).
- `build_m4.py`, `analyze_live.py`: 재현용 코드.

## Mac에서 실행
ZIP을 압축 해제해 `m4_followup` 폴더를 프로젝트 루트로 옮깁니다.
```bash
cd ~/Desktop/emoji_blendshape_project
source .venv/bin/activate
python m4_followup/compare_six/compare_live.py --camera 0
```
0 무표정, 1 행복, 2 슬픔, 3 화남, 4 놀람, 5 의심, 6 전환, R 중립 재보정, Q 종료.
표정 전환 때 6, 준비된 뒤 목표 번호를 누르면 구간 집계 오염을 줄일 수 있습니다.
무표정 상태로 초기 45프레임을 기다립니다. 기록은 `m4_followup/compare_six/results/run_*/`에 생성됩니다.
이미 저장한 CSV로 카메라 없이 재실행할 수 있습니다.
```bash
python m4_followup/compare_six/compare_live.py --replay "/실제/기록폴더/frames.csv"
```
기존 prototype 교체는 필수 아님. M4B만 시험적으로 main에 적용할 경우:
```bash
cp prototypes.py "prototypes.before_M4B.$(date +%Y%m%d_%H%M%S).py"
cp m4_followup/results/prototypes_real_M4B.py prototypes.py
python main.py
```
## 결과 재현
이전 실제 응답 연구 폴더 `real_study_package`가 프로젝트 루트에 있는 경우:
```bash
python m4_followup/build_m4.py --package real_study_package --out m4_followup/results
python m4_followup/analyze_live.py --runs "/실제/압축해제한_기록부모폴더"
```
분석 코드에는 scipy, pandas, numpy 필요. 카메라 비교에는 기존 프로젝트의 mediapipe, opencv 필요.
원본 ZIP의 얼굴 영상은 포함하지 않았고, 벡터 원본도 배포 패키지에 다시 포함하지 않았습니다.

## 해석
첫 run은 얼굴 검출 0으로 제외. 두 유효 run의 valid 10,479개 프레임 중 중립·전환 제외 4,836개를 주요 대상으로 사용.
첫 유효 run의 neutral 표시 구간은 139초로 길므로 정확한 중립 표정 성능 검증으로 쓰지 않습니다.
기록된 기존 모델 41,916개 예측(10,479×4)과 재계산 결과가 모두 일치했습니다.

표정군은 행복 😀🤣🤭😆🙂😊😉, 슬픔 😞😔🙁😢😭, 화남 😤😡😠, 놀람 😮😱😨, 의심 🤨😒🫤😏로 정의. 이 범주는 분석자가 사후 정의한 참고 분류로, 실제 피험자의 프레임별 정답이 아닙니다. 영상 없이 표정의 실제 수행 상태는 확인할 수 없으며, 정답으로 간주하지 않습니다. 같은 촬영의 연속 프레임은 독립 표본이 아닙니다.

M4의 OOF KL은 M0와 비슷하고 분노 결과는 떨어졌습니다. M4B는 실제 응답 최빈 일치율 37.5%와 예측 이모지 평균 투표 지지율 22.5%를 기록했으나, M3보다 KL이 높고 분노에서 M2보다 낮습니다.
따라서 M4B는 검토할 후보이며 최종 모델의 우월성이 증명된 것은 아닙니다. 실제 응답 분포 재현 목적에는 M3, 실시간 다양성 목적에는 M2, 슬픔 보완과 전체 표정군 기술적 일치의 절충에는 M3C가 각각 장점이 있습니다. M4B 비교는 사후 탐색이므로 독립 일반화 검증으로 주장하지 않습니다.
