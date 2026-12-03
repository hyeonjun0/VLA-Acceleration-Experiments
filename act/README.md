# ACT 실행 가속화 및 Contact Force 평가

보고서 24–27쪽의 실험을 읽는 순서다. 주파수, 경로의 배속, 폐루프 재계획 주기는 따로 설정한다.

| 실험 | 입력 → 실행 → 평가 |
|---|---|
| 명령 주기 | RoboTwin에서 14차원 관절·그리퍼 목표를 물리 시각에 맞춰 선형 보간한다. 다음 명령까지 목표를 유지하고 재관측 시점에 다음 chunk를 요청한다. [시간축](robotwin/timebase.py) · [롤아웃](robotwin/suite.py) · [배속 방법](robotwin/methods.py) |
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

## 전체 재생에 필요한 입력

- RoboTwin 주파수 비교에는 외부 정책 체크포인트와 실행 계획이 필요하다. 보관된 후속 실행기는 SmolVLA를 사용한다. 보고서 그림 20의 150쌍을 특정하는 원본 명단은 확인하지 못했다.
- RIM은 `RIM_ROOT` 아래의 `projects/2026_gr00t_droid` 소스와 `cache/projects/2026_gr00t_droid`의 장면 XML, 초기 상태, 참조 경로를 읽는다. 서랍 실행에는 그 프로젝트의 `lift_task.py`와 `contact_tasks/collect.py`도 필요하다.
- RoboCasa B0–B5 재생은 원래 목표열과 과제별 보정값을 사용한다. GR00T v9는 RoboCasa365와 robosuite, GR00T 체크포인트, 과제별 초기 장면, 보정값 및 평가 프로토콜을 읽는다. 각 경로와 옵션은 위 표의 실행 파일에서 확인할 수 있다.
