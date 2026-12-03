# 사람 시연에서 한 명령을 가속하는 FA-SAL

보고서 28–30쪽에서 로봇은 사람이 시연한 경로를 재생한다. 그리퍼와 물체의 거리·거리 변화, 파지 여부, 경로 진행도에서 다음 상태와 최종 놓기 성공을 두 GP로 예측한다. 파지·인출 구간에서 1.00–1.25배 후보 11개를 검사한다. 후속 명령을 1배로 가정한 3단계 검사에서 안전 하한을 통과한 후보 중 정보이득이 가장 큰 배속을 실행한다. 장면당 가속 명령은 최대 한 번이다. 기본 물리 제어 주기는 50 ms, 배속 명령의 목표 간격은 60 ms다.

| 읽는 순서 | 구현 |
|---|---|
| 상태와 성공 기준 | [접근·파지·운반·놓기 구분](phase_safety.py), [놓기 성공과 시연 끝점까지의 수평 거리 5 cm 검사](drawer_carry_placement.py) |
| 학습과 선택 | [GP 학습, 안전 하한, 정보이득](drawer_mark_grasp_gp.py), [가속 후 1배 복귀](drawer_mark_phase_attribution.py) |
| 보고서 설정 | [튜닝·설정 고정·검증](drawer_mark_grasp_tradeoff.py) |
| 캐비닛과 운반 대조군 | [서랍 GP 전이와 캐비닛 GP 재학습](cabinet_mark_grasp_pilot.py), [SAIL-ASM 재생·RoboPace 거리 규칙](drawer_carry_baselines.py), [배속 상한별 평가](cabinet_mark_baselines.py) |

## 한 장면 재생

RoboCasa와 robosuite, MuJoCo, NumPy, SciPy, PyArrow가 설치된 환경에서 저장소 루트 기준으로 실행한다. 평가에 사용한 소스 리비전은 RoboCasa `7bfc60c9d26c02506d4265cbe0e86b35e6e25d42`, robosuite `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`이다. 두 시뮬레이터의 모델과 장면 assets, 해당 태스크의 원본 LeRobot 시연이 필요하다. [RoboCasa](https://github.com/robocasa/robocasa) · [robosuite](https://github.com/ARISE-Initiative/robosuite)

```bash
python -m robocasa_fasal.replay_report drawer /data/drawer_target/lerobot --artifacts /data/gp_inputs --split validation --index 0
python -m robocasa_fasal.replay_report cabinet /data/PickPlaceCabinetToCounter --artifacts /data/gp_inputs --index 0
```

데이터 경로에는 `meta/`, `extras/episode_*/states.npz`, 장면 XML과 `data/`의 Parquet 파일이 있어야 한다. 코드는 저장한 초기 상태의 SHA-256을 대조한 뒤 같은 장면에서 1배와 FA-SAL을 각각 실행한다. `--artifacts`에는 장면 분할과 초기 상태 해시를 담은 `cases.json`, GP 설정 `setting.json`, 모델별 전이·안전 GP의 입력과 라벨을 담은 NPZ가 필요하다. 각 배열 이름은 [모델 로더](replay_report.py)에서 확인할 수 있다. 출력의 `first_fast`는 첫 가속 틱·프레임·배속이고, `mark_success`는 놓기가 끝났을 때 5 cm 조건까지 만족한 성공이다.
