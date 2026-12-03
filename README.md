# VLA 실행 가속 실험

로봇이 물체에 접근하고, 잡고, 옮기는 동안 **언제 속도를 높여도 되는가?** 산학 최종보고서에서는 명령 주기와 배속이 성공률·접촉력에 미치는 영향을 측정했다. 12월 2일 발표에서는 같은 초기 장면에서 SpeedTuning 단독과 FA-SAL 결합 정책을 비교했다.

[산학 최종보고서 PDF][report] · [보고서 쪽별 재실행 안내](act/README.md#pdf-2430쪽-재실행) · [SpeedTuning·FA-SAL 배속 비교](speedtuning_fasal/README.md)

## 최종보고서 24–30쪽

| 쪽 | 실험 | 확인한 결과와 범위 |
|---|---|---|
| 24 | [RoboTwin 명령 주기 · 그림 20](act/robotwin/figure20.py) | SmolVLA의 성공 횟수는 30 Hz에서 **49/150**, 15 Hz에서 **67/150**. 150쌍을 원기록에서 집계했고 한 쌍은 두 주파수에서 정책까지 재실행했다. |
| 25–26 | [RIM 서랍 열기](act/rim/drawer_matched_forces.py) · [핀 삽입](act/rim/grasped_peg_sensitivity.py) | 핀은 1·4·8배속에서 각각 **24/24회** 성공했다. 72회 모두 물리 시뮬레이션으로 확인했다. 서랍은 원래 궤적과 외력 조건이 더 필요하다. |
| 27 | [접촉 검출](act/contact/analyze.py) · [GR00T 폐루프 제어](act/closed_loop_v9/run_closed_loop.py) | 원래 신호로 검출 정밀도 **90.3%**, 재현율 **99.4%**를 확인했다. GR00T v9는 원기록에서 **12/18회 성공·위반 0회**였고, 새 실행은 첫 동작 해시에서 차이가 났다. |
| 28–30 | [RoboCasa 서랍·캐비닛 FA-SAL](robocasa_fasal/README.md) | 서랍은 고정 1배속 **465/501**, FA-SAL **467/501**. 별도 검증에서는 둘 다 **243/263**이다. 캐비닛은 둘 다 **85/86**이다. |

## 12월 2일 발표

| 과제 | SpeedTuning과 비교한 결과 | 코드 |
|---|---|---|
| 양팔 페그 삽입 | FA-SAL 결합 시 성공당 시간이 기본 물성에서 **27.4%**, 변경 물성에서 **32.0%** 줄었다. | [감속 구간 선택](speedtuning_fasal/bimanual_peg_insertion/evaluate_peg_speed_policies.py) · [안전 평가](speedtuning_fasal/bimanual_peg_insertion/peg_contact_dynamics.py) |
| 양팔 큐브 인계 | 안전 위반 없이 마지막 0.10초까지 왼손이 큐브를 지지한 인계 1건당 시간이 **22.89초 → 5.13초**로 줄었다. | [배속 정책](speedtuning_fasal/bimanual_cube_handoff/train_and_evaluate_handoff_policies.py) · [인계 집계](speedtuning_fasal/bimanual_cube_handoff/score_retained_handoffs.py) |
| 선반 인출 | 속도 우선 설정에서 성공당 시간은 **25.6%** 단축됐고 성공은 **280/288 → 277/288회**였다. 파지 직전만 감속한 고정 규칙은 **288/288회** 성공했고 성공당 시간도 가장 짧았다. | [배속 비교](speedtuning_fasal/shelf_retrieval_and_cube_stacking/compare_shelf_speed_policies.py) · [파지 직전 감속](speedtuning_fasal/shelf_retrieval_and_cube_stacking/shelf_reference_refinement.py) |
| 두 큐브 쌓기 | 저위험 설정은 **288/288회** 안전 위반 없이 성공했다. 성공당 시간은 **5.641초 → 5.003초**로 줄었다. | [쌓기 동작](speedtuning_fasal/shelf_retrieval_and_cube_stacking/stack_physics.py) · [운반 속도 선택](speedtuning_fasal/shelf_retrieval_and_cube_stacking/speed_refinement.py) |

보고서 30쪽의 **시도당 시간**과 12월 발표의 **성공당 시간**은 모두 실패에 쓴 시간을 포함한다. 전자는 총 시도 수로, 후자는 성공 수로 나눈다. 큐브 인계에서는 종료 유지와 안전 조건을 모두 만족한 인계 수가 분모다.

## 직접 실행하기

### 명령 주기 테스트

저장소 루트에서 실행한다. Python 표준 라이브러리만 있으면 된다.

```bash
python -m unittest discover -s act/robotwin -p test_timebase.py
```

### 표 다시 계산하기

아래 ZIP은 별도로 보관한 실험 자료다. 확인하려는 자료를 저장소 루트에 풀고 같은 위치에서 명령을 실행한다. 표 집계에는 GPU나 시뮬레이터가 필요하지 않다.

| 자료 묶음 | 실행 명령 | 출력 |
|---|---|---|
| `VLA-PDF-24-30-reproduction.zip` | `python act/robotwin/figure20.py report_data/figure20` | 그림 20의 과제별 성공 횟수 |
| 같은 PDF 자료 묶음 | `python evidence/pdf_results.py report_data` | 핀 접촉력, 접촉 후 가속, GR00T, 서랍·캐비닛 표 |
| `VLA-SpeedTuning-FA-SAL-models-and-evaluation.zip` | `python evidence/summarize_speed_policy_results.py` | 12월 발표 네 과제의 성공·시간 지표와 RoboCasa 놓기 결과 |

[report]: %E1%84%89%E1%85%A1%E1%86%AB%E1%84%92%E1%85%A1%E1%86%A8%E1%84%8E%E1%85%AC%E1%84%8C%E1%85%A9%E1%86%BC%E1%84%87%E1%85%A9%E1%84%80%E1%85%A9%E1%84%89%E1%85%A5_%E1%84%80%E1%85%A9%E1%84%85%E1%85%A7%E1%84%83%E1%85%A2_1125%20%283%29.pdf
