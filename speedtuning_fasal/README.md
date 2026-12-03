# SpeedTuning과 FA-SAL의 구간별 배속 비교

같은 초기 장면에서 SpeedTuning 단독과 구간별 배속 정책을 비교한다. 페그 삽입과 큐브 인계는 스크립트가 만든 기본 동작에 Rainbow 속도 정책을 적용한다. 선반 인출과 두 큐브 쌓기는 과제별로 속도 정책을 학습한다. 발표의 평가는 시뮬레이터가 제공하는 물체 위치와 접촉 상태를 사용했다.

[발표 결과 요약](../README.md#12월-2일-발표) · [양팔 페그 삽입](#양팔-페그-삽입) · [양팔 큐브 인계](#양팔-큐브-인계) · [선반 인출과 두 큐브 쌓기](#선반-인출과-두-큐브-쌓기)

## 발표 표 다시 계산하기

별도로 받은 `VLA-SpeedTuning-FA-SAL-models-and-evaluation.zip`을 저장소 루트에 푼다. **네 과제의 결과만 확인하려면 첫 명령 하나면 된다.** 다음 두 명령은 큐브 인계의 블록별 CSV와 페그의 물성별 보고서를 만든다. 페그 보고서 계산에는 NumPy가 필요하다.

```bash
python evidence/summarize_speed_policy_results.py
python speedtuning_fasal/bimanual_cube_handoff/score_retained_handoffs.py speedtuning_fasal/bimanual_cube_handoff/paired > cube_blocks.csv
python speedtuning_fasal/bimanual_peg_insertion/report_peg_insertion_results.py speedtuning_fasal/bimanual_peg_insertion > peg_report.md
```

페그·선반·쌓기의 성공당 시간은 **실패를 포함한 총 시뮬레이션 시간 ÷ 성공 수**다. 큐브 인계에서 분모는 안전 위반 없이 마지막 5틱(0.10초)까지 왼손이 큐브를 지지한 성공 수다. 페그 보고서는 같은 장면끼리 짝지어 시간 단축률의 95% 구간도 계산한다. [총괄 집계](../evidence/summarize_speed_policy_results.py) · [큐브 인계 판정](bimanual_cube_handoff/score_retained_handoffs.py) · [페그 보고서](bimanual_peg_insertion/report_peg_insertion_results.py)

<details>
<summary>기존 VLA-20261202-models-and-evaluation-v2.zip을 사용하는 경우</summary>

이전 ZIP도 같은 가중치와 평가 기록을 담고 있다. 저장소 루트에서 다음 명령으로 과제별 경로에 자료를 배치한다. 총괄 집계 스크립트는 예전 `evidence/meeting/` 배치도 읽는다.

```bash
previous=$(mktemp -d)
unzip -q VLA-20261202-models-and-evaluation-v2.zip -d "$previous"
cp -a "$previous/meeting/peg_insertion/." speedtuning_fasal/bimanual_peg_insertion/
cp -a "$previous/meeting/cube_handoff/." speedtuning_fasal/bimanual_cube_handoff/
cp -a "$previous/shelf_retrieval/." speedtuning_fasal/shelf_retrieval_and_cube_stacking/
mkdir -p evidence/speedtuning_fasal
cp -a "$previous/evidence/meeting/." evidence/speedtuning_fasal/
cp -a "$previous/evidence/report" evidence/
cp -a "$previous/robocasa_fasal/." robocasa_fasal/
```

</details>

## SpeedTuning 환경 준비

페그와 큐브 인계의 학습·정책 평가에는 Python 3.10과 아래 SpeedTuning 리비전을 사용한다. 명령은 저장소 루트에서 실행한다.

```bash
export SPEEDTUNING="$PWD/.runtime/SpeedTuning"
git clone https://github.com/DaivdYuan/SpeedTuning.git "$SPEEDTUNING"
git -C "$SPEEDTUNING" checkout b4a4cfcf65502d8b5133dc0899d036bf940a0b7b
python -m pip install -e "$SPEEDTUNING[rl]" 'scipy<1.16'
export PYTHONPATH="$PWD:$SPEEDTUNING"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## 양팔 페그 삽입

그리퍼를 닫는 구간에서 감속하고, 들어 올린 뒤에는 GP가 허용하는 범위에서 운반 속도를 높인다. 다음 두 명령은 같은 기본 물성 장면에서 단독 정책과 결합 정책을 평가한다. 기존 장면 기록이 있으면 실행기가 재사용한다. 새로 시뮬레이션하려면 새 체크아웃의 `speedtuning_fasal/bimanual_peg_insertion/`에 자료 묶음의 `insertion.pt`, 세 GP 파일과 `frozen.json`만 복사한 뒤 실행한다. [속도 상한 선택](bimanual_peg_insertion/evaluate_peg_speed_policies.py) · [위반 평가](bimanual_peg_insertion/safety_audit.py)

```bash
python speedtuning_fasal/bimanual_peg_insertion/evaluate_peg_speed_policies.py baseline test 1 nominal --workers 1
python speedtuning_fasal/bimanual_peg_insertion/evaluate_peg_speed_policies.py speedtuning_fasal/bimanual_peg_insertion/frozen.json test 1 nominal --workers 1
```

- **발표 평가량**은 각 정책에서 기본·변경 물성당 2,400개 장면이다. 위 명령의 `1 nominal`을 `2400 nominal ood`로 바꾸면 된다. 변경 물성은 질량·관성 1.5배, 마찰 0.5배다.
- **모델 경로**는 기본적으로 `speedtuning_fasal/bimanual_peg_insertion/`이다. 다른 위치의 Rainbow 파일은 `PEG_CHECKPOINT`로, `first_lift_guard.json`·`wide_model/deployment.json`·`transport_model.json`이 들어 있는 폴더는 `PEG_MODEL_DIR`로 지정한다.

<details>
<summary>Rainbow와 세 GP를 처음부터 학습하는 순서</summary>

새 소스 체크아웃에서 실행한다. 첫 GP는 초기·보정 장면을 수집한 뒤 네 차례 능동 수집을 수행하고 마지막 보정 장면으로 안전 하한을 정한다. 이어서 확장 배속과 운반 구간의 GP를 학습한다. 발표에서 선택한 배속 계획은 자료 묶음의 `frozen.json`이다. [첫 들기 학습](bimanual_peg_insertion/train_first_lift.py) · [확장 배속 학습](bimanual_peg_insertion/train_wide.py) · [운반 GP](bimanual_peg_insertion/fit_transport.py)

```bash
python speedtuning_fasal/train_rainbow_speed_policy.py peg "$SPEEDTUNING"
python speedtuning_fasal/bimanual_peg_insertion/train_first_lift.py --fit-only
python speedtuning_fasal/bimanual_peg_insertion/train_wide.py
python speedtuning_fasal/bimanual_peg_insertion/fit_transport.py
```

</details>

## 양팔 큐브 인계

속도 프로그램마다 인계의 종료 상태를 예측하고, 속도 우선·저위험 설정에 맞는 프로그램을 고른다. 아래 예시는 보관한 모델로 학습 시드 57101의 첫 블록(128장면)을 평가한다. 실행 결과는 `speedtuning_fasal/bimanual_cube_handoff/paired/`의 해당 블록 CSV에 기록된다. 원기록과 나란히 비교하려면 새 체크아웃에 자료 묶음의 `speedtuning_fasal/bimanual_cube_handoff/models/`와 `training/`을 복사해 실행한다. 다른 위치에 보관한 Rainbow 학습 폴더는 `CUBE_TRAINING_DIR`로 지정한다. [인계 동작](bimanual_cube_handoff/simulate_cube_handoff.py) · [학습과 평가](bimanual_cube_handoff/train_and_evaluate_handoff_policies.py)

```bash
python speedtuning_fasal/bimanual_cube_handoff/train_and_evaluate_handoff_policies.py eval pick_and_place 57101 20000 nominal 0 --workers 2
```

발표에서는 **학습 시드 5개(57101–57105) × 시드당 43블록(0–42)**을 집계했다. 각 정책은 20,000번의 배속 결정까지 학습한 체크포인트를 쓴다. 자료 묶음에는 기본 물성의 후속 블록 43–44도 들어 있다. 위의 발표 표 집계 명령은 처음 43블록을 사용한다.

<details>
<summary>큐브 인계용 Rainbow와 경로 선택기·GP 학습</summary>

새 소스 체크아웃에서 학습 시드 하나로 실행하는 예시다. 학습 후 위의 평가 명령을 사용한다.

```bash
python speedtuning_fasal/train_rainbow_speed_policy.py cube "$SPEEDTUNING" --seed 57101
python speedtuning_fasal/bimanual_cube_handoff/train_and_evaluate_handoff_policies.py fit pick_and_place 57101 20000 --workers 2
```

</details>

## 선반 인출과 두 큐브 쌓기

| 과제 | 환경 | 발표 설정 |
|---|---|---|
| 선반 인출 | RIM의 FFW 팔·손과 캔 XML, MuJoCo 3.11 | 최종 고정 규칙의 네 구간 속도는 순서대로 0.40, 0.08, 0.40, 0.40 m/s다. [선반 장면](shelf_retrieval_and_cube_stacking/shelf_scene.py) · [최종 비교](shelf_retrieval_and_cube_stacking/shelf_reference_refinement.py) |
| 두 큐브 쌓기 | robosuite의 Panda Stack, 제어 주기 20 Hz | 시드당 800번의 학습 결정 후 96개 장면에서 평가한다. [쌓기 동작](shelf_retrieval_and_cube_stacking/stack_physics.py) · [운반 속도 비교](shelf_retrieval_and_cube_stacking/speed_refinement.py) |

선반 환경에는 CPU용 PyTorch와 수치·물리 라이브러리가 필요하다. `RIM_ASSETS`에는 `robot/ffw_sh5`와 `object/grasp_objects/can`을 포함하는 에셋 경로를, `STACK_PYTHON`에는 robosuite 환경의 Python 경로를 지정한다. Rainbow 코드는 앞에서 받은 SpeedTuning 체크아웃에서 읽는다. [라이브러리 버전](shelf_retrieval_and_cube_stacking/requirements.txt) · [RIM](https://github.com/sjchoi86/rim_v6)

```bash
export PYTHONPATH="$PWD:$SPEEDTUNING"
export RIM_ASSETS=/path/to/rim_v6/assets
export STACK_PYTHON=/path/to/robosuite-env/bin/python

# 시드별 초기 정책 학습과 평가
for seed in 31 47 73; do
  python speedtuning_fasal/shelf_retrieval_and_cube_stacking/compare_shelf_speed_policies.py "$seed" "speedtuning_fasal/shelf_retrieval_and_cube_stacking/results/speedtuning_20261202/seed_$seed"
done

# 쌓기 기준 정책 학습과 거절 장면 재평가
python speedtuning_fasal/shelf_retrieval_and_cube_stacking/train_stack_reference.py
python speedtuning_fasal/shelf_retrieval_and_cube_stacking/run_rejection_retest.py

# 운반 속도 세분화와 선반 파지 직전 감속 조건 재평가
python speedtuning_fasal/shelf_retrieval_and_cube_stacking/speed_refinement.py
python speedtuning_fasal/shelf_retrieval_and_cube_stacking/shelf_reference_refinement.py
```
