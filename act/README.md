# ACT 실행 가속화 및 접촉력 평가

보고서 24–27쪽에서는 로봇에 명령을 보내는 주기, 같은 경로를 따라가는 속도, 새 관측으로 다음 동작을 결정하는 주기를 각각 바꿔 평가했다. 24쪽 그림 20에서 실행한 정책은 **SmolVLA**다.

[저장소 첫 화면](../README.md) · [28–30쪽 RoboCasa FA-SAL](../robocasa_fasal/README.md)

## PDF 24–30쪽 재실행

별도로 받은 `VLA-PDF-24-30-reproduction.zip`을 저장소 루트에 푼다. 아래 명령은 모두 그 위치에서 실행한다. 압축을 푼 직후 `sha256sum -c SHA256SUMS`로 파일을 대조할 수 있다.

### 24쪽 그림 20 · 명령 주기

RoboTwin의 50개 과제에서 초기조건 3개씩을 짝지었다. 아래 명령은 장면 해시를 확인하고 원자료에서 그림의 여섯 열을 CSV로 출력한다. 30 Hz와 15 Hz의 성공 횟수는 각각 **49/150**, **67/150**이다. [그림 20 집계 코드](robotwin/figure20.py)

```bash
python act/robotwin/figure20.py report_data/figure20
```

**정책은 `click_bell` 시드 2000에서 두 주파수로 다시 실행했다.** 매번 모델이 동작을 새로 계산했고, 원래 추론 도착 시점을 적용하자 15 Hz는 **658틱**, 30 Hz는 **541틱**에 성공했다. [정책 실행기](robotwin/paced/runner.py) · [시간축](robotwin/timebase.py) · [배속 방법](robotwin/methods.py)

<details>
<summary><strong>SmolVLA 실행 환경과 한 장면 재생 명령</strong></summary>

1. `report_data/figure20/base/`를 기준으로 RoboTwin을 `RoboTwin/`에 설치한다. 시뮬레이터와 정책은 각각 Python 3.10 환경을 사용한다. 패키지 버전은 `requirements-sim.lock.txt`, `requirements-policy.lock.txt`에 있고 소스 리비전은 `provenance.json`에 있다. [RoboTwin 리비전](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4)
2. 같은 폴더에 정책 환경 `.venv/`를 준비한다. 이 환경에서 `download_assets.py`를 실행하면 정책이 `models/smolvla_robotwin/`에 설치되고 로봇·물체 에셋도 내려받는다. 토크나이저는 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`이며 검증에 사용한 캐시 리비전은 `7b375e1`이다. [SmolVLA 체크포인트](https://huggingface.co/lerobot/smolvla_robotwin/tree/967623a0f38c7e1236c66b3893c830398d793ff7)
3. 시뮬레이터 환경을 활성화하고 저장소 루트에서 아래 명령을 실행한다. 예시는 물리 GPU 0을 UUID로 지정한다.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
python act/robotwin/paced/runner.py \
  --base report_data/figure20/base \
  --scenario-root report_data/figure20/scenes \
  --config report_data/figure20/configs/f15_k8.json \
  --timing-reference report_data/figure20/timing/click_bell/2000/15.json \
  --task click_bell --seed 2000 --output replay-bell-15
```

`--timing-reference`는 원래 추론 도착 시점을 재생하고 매번 새로 예측한 동작의 해시를 검사한다. 옵션을 생략하면 현재 시스템에서 측정한 추론 지연을 사용한다.

</details>

### 25–26쪽 · RIM 서랍과 핀 삽입

**핀 삽입은 72회 모두 재실행했다.** 파지 완료 상태 24개에서 500 Hz 제어열을 유지하고, MuJoCo의 물리 계산 간격을 0.25 ms로 설정했다. 실행에는 MuJoCo 3.11.0, NumPy, SciPy가 필요하다. [핀 준비와 안착 판정](rim/grasped_peg.py) · [접촉력 재실행](rim/grasped_peg_sensitivity.py)

| 삽입 배속 | 안착 성공 | 장면별 최대 접촉력의 중앙값 |
|---|---|---|
| 1배 | 24/24 | 0.00319 N |
| 4배 | 24/24 | 5.29453 N |
| 8배 | 24/24 | 11.74418 N |

```bash
python act/rim/grasped_peg_sensitivity.py --source "$PWD/report_data/peg_native" \
  --out "$PWD/replay-peg" --dt 0.00025 --workers 4
```

**서랍은 원래 입력이 더 필요하다.** 보고서의 시간 중앙값은 18.500초에서 12.941초로 줄었다. 12.941초로 맞춘 최대 합력 중앙값은 균일 배분 124.34 N, 구간별 배분 124.04 N이었다. 외력 조건 65개를 모두 통과한 후보는 0개였다. [시간 배분](rim/contact_advantage.py) · [힘 추출](rim/drawer_uniform_forces.py) · [같은 시간에서 비교](rim/drawer_matched_forces.py)

<details>
<summary>서랍 재실행에 필요한 원래 입력</summary>

- RIM 모듈 `lift_task.py`, `contact_tasks/collect.py`
- 24개 장면의 궤적 `drawer_runthrough_grid1/seed*_profile5/physical.npz`와 힘 기록 `drawer_uniform_forces1/seed*_profile5/forces.npz`
- 외력 검사에서 사용한 후보와 65개 외력 조건

</details>

### 27쪽 · 접촉 감지와 GR00T

| 실험 | 확인한 범위 | 코드 |
|---|---|---|
| 접촉 검출 | 관절 위치·속도·토크 신호 6개 중 2개로 보정하고 4개로 평가했다. **정밀도 90.3%, 재현율 99.4%**를 다시 계산했다. | [검출기](contact/detector.py) · [신호 평가](contact/analyze.py) |
| 안정 파지 후 가속 | 기준 B0와 가속 B3 모두 **3/4회 성공**했다. 공통 성공 장면의 시간 단축은 **34.3–39.3%**였다. 시도별 신호·결과와 물체 옮기기 목표열을 복구했고 서랍 목표열은 미확보다. | [B0–B5 실행](contact_timing/run_trial.py) |
| 서랍·전자레인지의 네 방식 비교 | 물리 틱마다 최대 힘을 다시 측정하려면 `robocasa_native_basic1/{OpenDrawer,TurnOnMicrowave}`의 원래 제어 목표열이 필요하다. | [목표 재생](rim/robocasa_retiming.py) · [힘 측정](rim/robocasa_contact.py) |
| GR00T N1.5 폐루프 | v9의 원기록은 **12/18회 성공, 제약 위반 장면 0개**다. 새 실행은 `NavigateKitchen` 시드 0의 초기 장면·관측 검사까지 통과했고 첫 예측 동작의 해시가 달라 중단됐다. | [폐루프 실행](closed_loop_v9/run_closed_loop.py) · [후보 평가](closed_loop_v9/chunk_planner.py) · [실행 길이 선택](closed_loop_v9/continuous_solver.py) |

접촉 검출기를 다시 평가하려면 첫 명령을 실행한다. 두 번째 명령은 저장된 B0·B3 시도별 기록과 GR00T 세 방법의 54개 평가 기록을 집계한다.

```bash
python act/contact/analyze.py report_data/contact
python evidence/pdf_results.py report_data
```

<details>
<summary>GR00T v9 장면·체크포인트와 재실행 조건</summary>

자료 묶음에는 18개 장면, 6개 보정값, 프로토콜, 첫 관측과 동작이 있다. 체크포인트 파일 5개(가중치 두 조각 포함)의 SHA-256은 `report_data/closed_loop_v9/gr00t_sha256.json`에 있다. 18개 원래 관측을 현재 환경에서 다시 추론했을 때 첫 동작에 차이가 있었다.

당시 소스 리비전은 RoboCasa `2ce1aec`, robosuite `5ce6643`, GR00T `9d7d7a9`다. `GROOT_CHECKPOINT`에는 아래 리비전 안의 `gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000` 경로를 지정한다. [GR00T 체크포인트](https://huggingface.co/robocasa/robocasa365_checkpoints/tree/c484448aba1a9b60a04c9b0ca117241518ea69f3)

</details>

### 28–30쪽 · RoboCasa FA-SAL

서랍 501개와 캐비닛 평가 86개의 초기 상태 해시를 모두 확인했다. 두 과제에서 한 장면씩 시뮬레이터로 재생해 성공 여부와 실행 시간도 대조했다. [모델 설정, 보고서 표와 한 장면 재생 명령](../robocasa_fasal/README.md)

## 단위 테스트와 명령 변환

저장소 루트에서 실행한다. 시간축 테스트는 Python 표준 라이브러리, 검출기 테스트는 NumPy, 핀 테스트는 NumPy·SciPy·MuJoCo를 사용한다.

```bash
python -m unittest discover -s act/robotwin -p test_timebase.py
python -m unittest discover -s act/contact -p test_detector.py
python -m unittest discover -s act/rim -p test_peg_insertion.py
```

저장한 ACT 관절 동작 배열 `[H, 14]`를 아래 명령으로 변환하면 물리 틱별 시각과 관절 목표를 담은 CSV를 얻는다. 예시는 30 Hz 시연을 1.5배로 진행하면서 15 Hz로 명령을 보낸다. [명령 변환 코드](robotwin/retime_chunk.py)

```bash
python act/robotwin/retime_chunk.py actions.npy --source-hz 30 --command-hz 15 --speed 1.5
```
