# VLA 실행 가속 실험

로봇이 물체에 접근하고, 잡고, 옮기는 동안 **언제 속도를 높여도 되는가?** 산학 최종보고서에서는 명령 주기와 배속이 성공률·접촉력에 미치는 영향을 측정했다. 12월 2일 발표에서는 같은 초기 장면에서 SpeedTuning 단독과 FA-SAL 결합 정책을 비교했다.

[실험 복원 현황](#실험-복원-현황) · [보고서 쪽별 재실행 안내](act/README.md#pdf-2430쪽-재실행) · [SpeedTuning·FA-SAL 배속 비교](speedtuning_fasal/README.md)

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

## 실험 복원 현황

2026년 12월 3일 기준으로 산학 최종보고서와 노션 `2026-12-02-수-회의`를 공개 코드 및 아래 두 자료 ZIP과 대조했다. 이 저장소의 수록 대상은 보고서 24–30쪽의 가속·접촉력 실험과 12월 2일의 네 조작 과제다.

### 보고서에 있지만 이 저장소에 수록하지 않은 실험

| 출처 | 실험 | 재실행에 더 필요한 자료 |
|---|---|---|
| 8–13쪽 | 공정 FA-SAL의 레일 압력 제어·NGSIM 차량 추종·NCC 합성 공정, 예측 단계 수와 안전 여유 비교 | 별도 공정 연구의 데이터 생성·전처리 코드, 실험 설정과 반복별 평가 기록 |
| 14–20쪽 | LOAM 확장 연구의 LADI 관측·행동 설계와 BOR 학습 예산 배분. FinRL 두 시장과 HumanoidBench 여섯 과제 비교 | 후보별 관측·행동 함수, 학습 체크포인트·평가 곡선, 예산 배분 실행기 |
| 21–22쪽 | PushT 실패 궤적의 작업 진행도와 가치 추정 비교(그림 18) | 당시의 가치 모델·학습 코드와 그림에 사용한 궤적의 시점별 겹침 비율·가치 예측값 |
| 21·23쪽 | 실물 상자 쌓기의 Real-to-Sim 구동 지연 보정, 성공·실패 궤적 재생, 시연 수별 정책 비교 | 실물 성공 100개·실패 50개씩 두 집단의 궤적, 지연 보정 설정, 시연 수별 학습 자료·정책. 12월 발표의 두 큐브 쌓기는 시뮬레이션에서 배속을 비교한 별도 실험이다. |

### 수록한 실험에서 원래 실행을 끝까지 확인하지 못한 부분

| 출처와 실험 | 확인한 범위 | 남은 자료 또는 차이 |
|---|---|---|
| 보고서 25–26쪽 · RIM 서랍 | 보고서에 24장면의 시간·힘 비교와 65개 외력 조건 검사 결과가 있다. | 원래 서랍 궤적·힘 기록, RIM 수집 모듈, 외력별 후보 설정을 확보해야 같은 장면에서 다시 측정할 수 있다. 같은 쪽의 **핀 삽입은 72회 모두 재실행**했다. |
| 보고서 27쪽 · 서랍·전자레인지 네 방식 비교 / 안정 파지 후 가속(B0·B3) | 네 방식의 평가 코드가 있다. B0·B3는 두 방식 모두 3/4회 성공한 원기록과 물체 옮기기 목표열을 확인했다. | 네 방식 비교에는 서랍·전자레인지의 원래 제어 목표열이, B0·B3 비교에는 서랍 목표열이 빠져 있다. 접촉 검출기의 정밀도·재현율은 원신호로 다시 계산했다. |
| 보고서 27쪽 · GR00T 폐루프 | 선형·v7·v9 각 18회의 원기록을 재집계했다. v9의 18개 장면과 체크포인트 파일 5개의 해시도 확인했다. | v7 전용 실행기는 수록하지 않았다. v9의 `NavigateKitchen` 시드 0은 초기 관측까지 일치했지만 첫 예측 동작의 해시가 달라 중단됐다. 당시와 같은 추론 출력을 내는 조건은 미확인이다. |
| 노션 · 페그 안전 모델의 초기 400쌍 비교 | 기존 모델(362 대 363회 성공), 기존 낙하 기준에서 중단한 모델(0/400), 최초 들기 기준으로 재학습한 모델(359 대 262회 성공)의 로컬 결과를 확인했다. | 공개 자료 묶음은 최종 정책과 선택된 평가 기록을 중심으로 구성했다. 세 초기 비교의 당시 모델·평가 입력 전체는 묶음에 들어 있지 않다. |
| 노션 · 페그 배속 계획 선택과 상한 비교 | 개발 80장면의 감속 비교(55 대 76회 성공), 최종 배속 계획, 검증 후보 20개의 요약, 상한 비교 600장면·추가 평가 1,400장면과 실패 재생의 결과가 남아 있다. | 추가 개발 240장면과 검증 400쌍의 후보별 기록, 선택·재실행 설정(`validation_*.json`, `range_attribution.json`, `approach3_followup.json`)은 로컬에서 확인했으나 배포 묶음에서 빠졌다. [선택 코드](speedtuning_fasal/bimanual_peg_insertion/select_peg_speed_policy.py) · [실패 재생 코드](speedtuning_fasal/bimanual_peg_insertion/replay_failures.py) |
| 노션 · 큐브 인계의 95% 신뢰구간 | 학습 시드 5개의 시도별 기록과 `paired_intervals.json`의 구간 추정값을 보관했다. | 위치 1,024개와 학습 시드를 1,600회 재표집한 원래 분석 스크립트는 로컬에만 있다. 공개 인계 집계기는 블록별 횟수와 시간을 계산한다. [인계 집계 코드](speedtuning_fasal/bimanual_cube_handoff/score_retained_handoffs.py) |

**전체 재실행과 표 재집계의 범위.** 24쪽 그림 20은 150쌍을 재집계하고 한 쌍을 두 주파수에서 다시 실행했다. 30쪽은 서랍 501개·캐비닛 86개의 표를 재집계하고 과제별 한 장면을 재생했다. 노션 네 과제의 최종 지표도 다시 계산했다. 페그와 큐브 인계는 각각 한 장면에서 정책을 다시 실행해 원기록과 대조했고, 네 과제 전체의 재학습·전 장면 재평가는 미검증이다. 실물 관측으로 상태를 추정하고 다음 수집 장면을 고르는 반복 실험은 12월 2일 피드백에서 제안한 후속 과제다.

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
