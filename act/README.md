# ACT 실행 가속화 및 Contact Force 평가

보고서 24–27쪽의 실험을 읽는 순서다. 주파수, 경로의 배속, 폐루프 재계획 주기는 따로 설정한다.

| 실험 | 입력 → 실행 → 평가 |
|---|---|
| 명령 주기 | RoboTwin에서 14차원 관절·그리퍼 목표를 물리 시각에 맞춰 선형 보간한다. 다음 명령까지 목표를 유지하고 재관측 시점에 다음 chunk를 요청한다. [시간축](robotwin/timebase.py) · [그림 20 실행기](robotwin/paced/runner.py) · [배속 방법](robotwin/methods.py) |
| RIM 서랍 | 목표 순서를 유지한 채 정수 물리 틱 예산을 구간에 배분한다. 같은 총 시간에서 손가락 접촉력을 세계 좌표계로 변환해 합력 피크를 비교한다. [시간 배분](rim/contact_advantage.py) · [접촉력 추출](rim/drawer_uniform_forces.py) · [동일 시간 비교](rim/drawer_matched_forces.py) |
| RIM 핀 삽입 | 같은 초기 파지·이송 상태에서 자유 물체인 핀의 삽입 배속만 바꾼다. 구멍 벽과 핀의 접촉력을 읽고 안착 여부를 별도로 판정한다. [실행·평가](rim/grasped_peg.py) |
| RoboCasa 서랍·전자레인지 | 같은 native 목표열을 다른 시간 배분으로 재생하고 물리 틱마다 접촉력을 측정한다. [목표 재생](rim/robocasa_retiming.py) · [힘 측정](rim/robocasa_contact.py) |
| 접촉 감지 후 가속 | 관절 위치·속도·토크에서 추정한 wrench에 저역통과·히스테리시스를 적용한다. MuJoCo 접촉력은 검출 정확도 평가에 쓴다. B3가 안정 파지 신호에 따라 속도를 바꾼다. [검출](contact/detector.py) · [평가](contact/analyze.py) · [B0–B5 실행](contact_timing/run_trial.py) |
| GR00T N1.5 v9 | 새 관측으로 얻은 현재 chunk에서 후보 실행 시간을 시뮬레이션하고 마찰 조건별 제약을 확인한다. [전체 루프](closed_loop_v9/run_closed_loop.py) · [후보 평가](closed_loop_v9/chunk_planner.py) · [길이 선택](closed_loop_v9/continuous_solver.py) |

## 짧게 실행하기

저장소 루트에서 실행한다. 첫 명령은 표준 라이브러리, 두 번째와 세 번째는 NumPy와 MuJoCo가 설치된 환경을 쓴다.

```bash
python -m unittest discover -s act/robotwin -p test_timebase.py
python -m unittest discover -s act/contact -p test_detector.py
python -m unittest discover -s act/rim -p test_peg_insertion.py
```

저장한 ACT 관절 chunk가 있다면 NumPy 배열 `[H, 14]`에서 제어기에 전달할 목표열을 만들 수 있다. 아래 예에서 시연 시간축은 30 Hz, 명령 전송은 15 Hz, 목표 경로의 진행 속도는 1.5배다. 출력은 물리 틱·시각·관절 목표 CSV다.

```bash
python act/robotwin/retime_chunk.py actions.npy --source-hz 30 --command-hz 15 --speed 1.5
```

## PDF 24–30쪽 재실행

소스 저장소와 별도로 받은 `VLA-PDF-24-30-reproduction.zip`을 저장소 루트에 푼다. `sha256sum -c SHA256SUMS`로 묶음의 무결성을 검사할 수 있다. 아래 명령은 저장소 루트 기준이다.

### 24쪽 그림 20 · 명령 주기

원본은 RoboTwin 50개 과제에서 3개씩 선택한 동일 초기조건과 SmolVLA 정책을 썼다. 각 시도의 장면 해시를 검사하고 그림의 여섯 열을 시도별 원자료에서 다시 계산한다. 현재 조건의 성공은 30 Hz에서 49/150, 15 Hz에서 67/150이다.

```bash
python act/robotwin/figure20.py report_data/figure20
```

정책까지 다시 실행하려면 `report_data/figure20/base/`에 원래 버전의 RoboTwin과 에셋을 `RoboTwin/`으로 설치하고, 정책 환경을 `.venv/`, 모델을 `models/smolvla_robotwin/`에 준비한다. 두 환경 모두 Python 3.10을 사용한다. 토크나이저는 HuggingFaceTB/SmolVLM2-500M-Video-Instruct(검증 환경 캐시 리비전 7b375e1)이다. 두 Python 환경의 패키지 버전과 저장소 리비전은 같은 폴더의 `requirements-{policy,sim}.lock.txt` 및 `provenance.json`에 있다. RoboTwin을 준비한 뒤 정책 환경의 Python으로 같은 폴더에 있는 `download_assets.py`를 실행하면 고정된 리비전의 정책과 로봇·물체 에셋을 받을 수 있다. 시뮬레이터 Python에서 아래 명령을 실행한다. CUDA에는 할당한 물리 GPU 하나의 UUID를 지정한다. [SmolVLA 체크포인트](https://huggingface.co/lerobot/smolvla_robotwin/tree/967623a0f38c7e1236c66b3893c830398d793ff7) · [RoboTwin 리비전](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4)

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
python act/robotwin/paced/runner.py --base report_data/figure20/base \
  --scenario-root report_data/figure20/scenes --config report_data/figure20/configs/f15_k8.json \
  --timing-reference report_data/figure20/timing/click_bell/2000/15.json \
  --task click_bell --seed 2000 --output replay-bell-15
```

`--timing-reference`는 각 추론의 **도착 시점**을 원래 기록에 맞춘다. 동작은 매번 정책이 새로 계산하며 실행기는 모든 동작 해시를 대조한다. 옵션을 빼면 현재 시스템에서 측정한 추론 지연을 적용한다. `click_bell`의 시드 2000은 원래 도착 시점으로 다시 실행해 15 Hz에서 658틱, 30 Hz에서 541틱에 성공했다. 전체 150쌍은 원자료로 재집계했고 새 정책 실행으로 대조한 범위는 이 한 쌍이다.

### 25–26쪽 · RIM 서랍과 핀 삽입

핀은 MuJoCo 3.11.0, NumPy, SciPy를 사용한다. 묶음에 파지 완료 시점의 24개 장면, Panda 메시, 500 Hz 제어열 72개, 기준 결과가 있다. 아래 명령은 각 명령을 유지한 채 0.25 ms 간격으로 물리를 다시 계산한다. 1·4·8배 순서로 각각 24/24회 성공했고 장면별 최대 합력의 중앙값은 0.00319, 5.29453, 11.74418 N이었다.

```bash
python act/rim/grasped_peg_sensitivity.py --source "$PWD/report_data/peg_native" \
  --out "$PWD/replay-peg" --dt 0.00025 --workers 4
```

서랍의 24개 장면을 재생하려면 원래 RIM 프로젝트의 `lift_task.py`, `contact_tasks/collect.py`와 캐시의 `drawer_runthrough_grid1/seed*_profile5/physical.npz`, `drawer_uniform_forces1/seed*_profile5/forces.npz`가 필요하다. 65개 외력 검사는 당시 후보와 외력 조건도 필요하다. 서랍 시간 중앙값 18.500→12.941초, 같은 시간의 최대 합력 중앙값 124.34·124.04 N, 65개 조건 모두를 통과한 후보 0개는 보고서 기록으로 남아 있고 새 물리 실행은 미검증이다.

### 27쪽 · 접촉 감지와 GR00T

```bash
python act/contact/analyze.py report_data/contact
python evidence/pdf_results.py report_data
```

첫 명령은 원래 신호 6개 중 2개로 검출기를 보정하고 4개에서 정밀도 90.3%, 재현율 99.4%를 다시 계산한다. 두 번째 명령은 B0·B3의 시도별 기록과 GR00T 세 방법의 54개 평가 기록을 집계한다.

- 서랍·전자레인지 네 방식 비교에는 `robocasa_native_basic1/{OpenDrawer,TurnOnMicrowave}`의 원래 제어 목표열이 필요하다. B0·B3 비교는 별개로, 두 방식 모두 3/4회 성공했고 공통 성공의 시간 단축률은 34.3–39.3%였다. B0·B3의 신호·결과와 물체 옮기기 목표열을 복구했고 서랍 목표열은 미확보다.
- GR00T v9의 18개 장면, 6개 보정값, 프로토콜, 첫 관측과 동작을 묶음에 담았다. 가중치 두 조각을 포함한 체크포인트 파일 5개의 SHA-256은 `report_data/closed_loop_v9/gr00t_sha256.json`에 있다. `GROOT_CHECKPOINT`에는 아래 리비전의 `gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000` 디렉터리를 지정한다. 당시 소스 리비전은 RoboCasa `2ce1aec`, robosuite `5ce6643`, GR00T `9d7d7a9`이다. [GR00T 체크포인트](https://huggingface.co/robocasa/robocasa365_checkpoints/tree/c484448aba1a9b60a04c9b0ca117241518ea69f3)
- v9의 원기록 집계는 12/18회 성공, 공통 제약을 위반한 장면 0개다. 현재 환경에서 18개 원래 관측을 다시 추론하자 첫 동작이 달라졌다. `NavigateKitchen` 시드 0의 폐루프 실행은 초기 장면·관측 검사를 통과했지만 첫 동작 해시 검사에서 중단됐다.

### 28–30쪽 · RoboCasa FA-SAL

묶음에는 서랍 시연 501개(튜닝 238, 검증 263), 캐비닛 시연 106개(학습용 20, 평가 86), GP 입력과 라벨, 고정 설정과 SAIL-ASM·RoboPace를 포함한 장면별 비교 결과가 들어 있다. 501+86개 초기 상태의 해시를 전부 대조했다. 아래 두 예시는 각각 서랍 검증의 첫 장면과 캐비닛 평가의 첫 장면이며 둘 다 시뮬레이터로 재실행했다. 지표는 실패를 포함한 시도당 평균 시뮬레이션 시간이다. [RoboCasa 환경 및 모델 설명](../robocasa_fasal/README.md)

```bash
python -m robocasa_fasal.replay_report drawer report_data/demos/drawer --index 0
python -m robocasa_fasal.replay_report cabinet report_data/demos/cabinet --index 0
python evidence/pdf_results.py report_data
```
