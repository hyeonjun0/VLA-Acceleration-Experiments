# 12월 2일 발표 실험 재현

네 과제 모두 같은 초기 장면에서 SpeedTuning과 구간별 배속 정책을 짝지어 비교했다. 페그와 큐브 인계는 스크립트가 생성하는 기본 작업 동작에 Rainbow 속도 정책을 적용했다. 선반·쌓기는 과제별로 속도 정책을 새로 학습했다. 평가에는 시뮬레이터의 물체 위치·접촉 상태가 들어간다. 실물 센서 기반 추정기 성능은 이번 발표의 측정 범위 밖이다.

## 양팔 페그 삽입과 큐브 인계

Python 3.10 환경에서 발표 당시 SpeedTuning 코드를 설치한다. 아래 명령은 저장소 루트에서 실행한다. `SPEEDTUNING`은 외부 라이브러리를 받을 경로다.

```bash
export SPEEDTUNING="$PWD/.runtime/SpeedTuning"
git clone https://github.com/DaivdYuan/SpeedTuning.git "$SPEEDTUNING"
git -C "$SPEEDTUNING" checkout b4a4cfcf65502d8b5133dc0899d036bf940a0b7b
python -m pip install -e "$SPEEDTUNING[rl]" 'scipy<1.16'
export PYTHONPATH="$PWD:$SPEEDTUNING"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

**페그.** 초기 자세별 속도 계획을 고른 후 그리퍼를 닫는 구간에서 감속하고, 들어 올린 뒤에는 GP가 허용하는 범위에서 운반 속도를 높인다. 단독 평가에는 Rainbow 체크포인트가 필요하다. 첫 명령으로 학습하거나 기존 파일의 경로를 `PEG_CHECKPOINT`로 지정한 뒤 단독 평가를 실행한다.

```bash
python meeting/train_rainbow.py peg "$SPEEDTUNING"
python meeting/peg_insertion/run.py baseline test 1 nominal --workers 1
```

결합 정책에는 첫 들기 시점, 확장 배속, 운반 구간을 평가하는 GP와 검증 단계에서 선택한 배속 계획이 추가로 필요하다. 같은 Rainbow 가중치로 세 GP를 다시 학습하는 순서는 다음과 같다. 기본 출력 위치는 `meeting/peg_insertion/`이다. 첫 스크립트는 초기·보정 장면을 수집하고 네 차례 능동 수집 후 마지막 보정 장면으로 안전 하한을 정한다.

```bash
python meeting/peg_insertion/train_first_lift.py --fit-only
python meeting/peg_insertion/train_wide.py
python meeting/peg_insertion/fit_transport.py
```

기존 모델을 쓸 때는 `first_lift_guard.json`, `wide_model/deployment.json`, `transport_model.json`이 들어 있는 디렉터리를 `PEG_MODEL_DIR`로 지정한다. 발표 당시 선택한 `frozen.json`은 별도 입력이다.

```bash
python meeting/peg_insertion/run.py /data/peg_plans/frozen.json test 1 nominal --workers 1
```

발표와 같은 평가량은 단독·결합 명령의 `1 nominal`을 `2400 nominal ood`로 바꾼다. OOD는 질량·관성 1.5배, 마찰 0.5배다. [감속 구간과 속도 상한](peg_insertion/run.py) · [GP 수집과 보정](peg_insertion/train_wide.py) · [위반 평가](peg_insertion/safety_audit.py)

**큐브 인계.** 속도 프로그램별 종료 상태를 예측하고, 속도 우선·저위험 설정에서 서로 다른 프로그램을 선택한다. 학습한 Rainbow 정책을 사용해 `fit` 단계에서 경로 선택기와 GP를 만든다. 기존 Rainbow 학습 폴더는 `CUBE_TRAINING_DIR`로 지정할 수 있다. 아래 예는 학습 시드 하나와 평가 장면 128개를 사용한다.

```bash
python meeting/train_rainbow.py cube "$SPEEDTUNING" --seed 57101
python meeting/cube_handoff/worker.py fit pick_and_place 57101 20000 --workers 2
python meeting/cube_handoff/worker.py eval pick_and_place 57101 20000 nominal 0 --workers 2
```

발표 결과는 학습 시드 57101–57105 각각에서 20,000결정 체크포인트로 블록 0–42를 평가한 값이다. 인계 성공, 낙하·지지 상실, 마지막 5틱의 왼손 지지를 별도로 기록한다. `score_retained.py`는 무위반 성공과 종료 유지의 교집합을 센다. 45블록으로 확대한 후속 집계는 별도 결과로 읽는다. [학습·평가](cube_handoff/worker.py) · [블록별 집계 코드](cube_handoff/score_retained.py)

## 선반 인출과 두 큐브 쌓기

선반은 RIM의 FFW 팔·손과 캔 XML을 조합하고, 쌓기는 robosuite의 Panda Stack을 20 Hz로 제어한다. 선반용 Python 환경에는 [수치·물리 의존성](../shelf_retrieval/requirements.txt)과 CPU용 PyTorch가 필요하다. 위 SpeedTuning 체크아웃은 `PYTHONPATH`에 추가해 Rainbow 코드만 읽는다. 이 환경의 MuJoCo는 3.11이다. 쌓기 물리 프로세스에는 robosuite가 설치된 별도 인터프리터를 `STACK_PYTHON`으로 지정할 수 있다. `RIM_ASSETS`는 `robot/ffw_sh5`와 `object/grasp_objects/can`을 포함하는 assets 디렉터리다. [RIM](https://github.com/sjchoi86/rim_v6) · [선반 장면](../shelf_retrieval/scene.py) · [쌓기 장면](../shelf_retrieval/stack_physics.py)

```bash
export PYTHONPATH="$PWD:$SPEEDTUNING"
export RIM_ASSETS=/path/to/rim_v6/assets
export STACK_PYTHON=/path/to/robosuite-env/bin/python
for seed in 31 47 73; do
  python shelf_retrieval/speed_comparison.py "$seed" "shelf_retrieval/results/speedtuning_20261202/seed_$seed"
done
python shelf_retrieval/train_stack_reference.py
python shelf_retrieval/run_rejection_retest.py
python shelf_retrieval/speed_refinement.py
python shelf_retrieval/shelf_reference_refinement.py
```

위 순서는 초기 학습 → 거절 장면 재수집 → 운반·파지 속도 세분화 → 선반의 파지 직전 감속 기준 추가 수집이다. 쌓기 비교는 발표에 쓰인 고정 설정(시드마다 학습 800결정과 평가 96장면)을 사용한다. 선반의 마지막 비교에서 고정 규칙의 네 구간 속도는 0.40, 0.08, 0.40, 0.40 m/s다. [초기 평가](../shelf_retrieval/speed_comparison.py) · [파지·운반 속도 세분화](../shelf_retrieval/speed_refinement.py) · [선반 최종 비교](../shelf_retrieval/shelf_reference_refinement.py)
