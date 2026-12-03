# VLA 실행 가속 실험 코드

산학 최종보고서 24–30쪽과 12월 2일 발표에서 사용한 속도 제어·접촉 평가 구현이다. 같은 경로라도 접근·파지·운반 중 어디에서 감속하는지에 따라 성공률과 실행 시간이 달라지는지를 비교한다. [최종보고서 PDF](%E1%84%89%E1%85%A1%E1%86%AB%E1%84%92%E1%85%A1%E1%86%A8%E1%84%8E%E1%85%AC%E1%84%8C%E1%85%A9%E1%86%BC%E1%84%87%E1%85%A9%E1%84%80%E1%85%A9%E1%84%89%E1%85%A5_%E1%84%80%E1%85%A9%E1%84%85%E1%85%A7%E1%84%83%E1%85%A2_1125%20%283%29.pdf)

| 발표 항목 | 읽을 코드 | 비교하는 내용 |
|---|---|---|
| 보고서 24쪽 · 명령 주기 | [그림 20 집계](act/robotwin/figure20.py) · [SmolVLA 실행기](act/robotwin/paced/runner.py) | 재관측 주기, 목표 전송 주기, 경로 배속을 구분한다. |
| 25–26쪽 · RIM 서랍·핀 | [동일 시간 서랍 비교](act/rim/drawer_matched_forces.py) · [핀 접촉력 0.25 ms 재생](act/rim/grasped_peg_sensitivity.py) | 같은 목표 경로에서 시간 배분을 바꾸고 접촉 합력과 작업 성공을 측정한다. |
| 27쪽 · 접촉 후 가속 | [접촉 검출](act/contact/detector.py) · [파지 후 가속](act/contact_timing/run_trial.py) · [GR00T 재계획](act/closed_loop_v9/chunk_planner.py) | 관절 신호로 접촉을 감지하고 배속 또는 다음 실행 시간을 고른다. |
| 28–30쪽 · RoboCasa FA-SAL | [전이·안전 GP](robocasa_fasal/drawer_mark_grasp_gp.py) · [같은 장면에서 두 정책 재생](robocasa_fasal/replay_report.py) | 파지·인출 중 최대 한 명령을 가속하고 최종 놓기 위치와 시간을 비교한다. |
| 12/02 · 양팔 페그 삽입 | [속도 상한 선택](meeting/peg_insertion/run.py) · [접촉 상태와 안전 평가](robocasa_fasal/speedtuning_9h_insertion.py) | 소켓 접촉 후 감속과 그리퍼를 닫을 때 감속하는 조건을 비교한다. |
| 12/02 · 양팔 큐브 인계 | [인계 실행](meeting/cube_handoff/cube.py) · [속도 계획 학습](meeting/cube_handoff/worker.py) · [종료 유지 집계](meeting/cube_handoff/score_retained.py) | 안전 위반 없이 마지막 0.10초까지 왼손이 큐브를 유지한 인계당 시간을 계산한다. |
| 12/02 · 선반 인출 | [구간별 속도 비교](shelf_retrieval/speed_comparison.py) · [파지 직전 감속 기준 재학습](shelf_retrieval/shelf_reference_refinement.py) | 고정 감속 규칙과 학습된 속도 계획을 같은 장면에서 비교한다. |
| 12/02 · 두 큐브 쌓기 | [물리 실행](shelf_retrieval/stack_physics.py) · [운반 속도 세분화](shelf_retrieval/speed_refinement.py) | 운반·놓기 속도를 바꿔 성공과 위반을 측정한다. |

## 실행과 해석

데이터 없이 시간축 로직부터 확인하려면 저장소 루트에서 다음 명령을 실행한다.

```bash
python -m unittest discover -s act/robotwin -p test_timebase.py
```

보고서의 시연 재생에서는 모든 시도의 평균 시뮬레이션 시간을 쓴다. 12월 발표에서 **성공당 시간**은 실패를 포함한 총 시뮬레이션 시간을 성공 수로 나눈 값이다. 전체 롤아웃에 필요한 시뮬레이터, 외부 가중치, 로컬 입력 파일은 실험별 안내에 적었다.

- [ACT 실행 가속과 접촉력 평가](act/README.md)
- [서랍·캐비닛 FA-SAL 시연 재생](robocasa_fasal/README.md)
- [12월 2일 발표 네 과제의 학습·평가 순서](meeting/README.md)

## 발표 수치 재현에 필요한 파일

공개 저장소는 실험 코드와 실행 안내를 제공한다. 발표 수치를 원래 설정으로 검증하려면 다음 자료를 함께 준비해야 한다.

| 확인하려는 내용 | 추가 입력 |
|---|---|
| 12월 2일 발표 표 재집계 | 페그의 물성별 장면 CSV, 큐브의 블록별 CSV, 선반·쌓기의 평가 요약 JSON. 아래 총괄 집계에는 RoboCasa의 CSV와 고정 설정도 사용한다. |
| 같은 초기 상태에서 정책 재실행 | 발표 당시의 Rainbow 가중치, 보정된 GP, 고정 배속 계획, 시드와 동일한 시뮬레이터 환경 |
| ACT 및 접촉력 재평가 | 그림 20의 150개 초기조건과 15·30 Hz 실행 시점, 핀 삽입 72회의 제어열, 접촉 검출 신호, FA-SAL 시연은 별도 자료 묶음에 있다. RIM 서랍과 일부 RoboCasa 실험의 남은 입력은 [쪽별 재실행 안내](act/README.md#pdf-2430쪽-재실행)에 적었다. |

보관한 결과로 발표 표를 다시 계산하는 예시다. `--evidence-dir` 아래에는 `report/`와 `meeting/`이 있어야 한다. 큐브 명령은 시도별 로그에서 5개 학습 시드의 처음 43개 블록을 다시 집계한다. 페그 보고서는 짝지은 장면에서 성공당 시간 단축률의 95% 구간을 다시 계산한다.

```bash
python evidence/summarize.py --evidence-dir /data/evidence --setting /data/gp_inputs/setting.json
python meeting/cube_handoff/score_retained.py /data/cube/paired > cube_blocks.csv
python meeting/peg_insertion/report.py /data/peg_run > peg_report.md
```
