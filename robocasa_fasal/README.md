# RoboCasa FA-SAL · 파지·인출 중 한 명령 가속

보고서 28–30쪽의 질문은 **사람이 시연한 경로에서 파지·인출 중 명령 하나를 가속해도 물체를 같은 위치에 놓을 수 있는가**이다. 놓기를 마친 물체의 중심이 시연 최종 위치에서 수평 거리 5 cm 이내이면 성공이다. 평균 실행 시간에는 실패 장면도 포함한다.

[저장소 첫 화면](../README.md) · [보고서 쪽별 재실행 안내](../act/README.md#pdf-2430쪽-재실행)

## 보고서 30쪽 결과

FA-SAL 열은 서랍에서 고른 GP 설정을 두 과제에 적용한 결과다. 괄호 안은 시도당 평균 시뮬레이션 시간이다.

| 평가 장면 | 고정 1배속 | FA-SAL |
|---|---|---|
| 서랍 전체 · 튜닝 238개 포함 | 465/501 (14.77495초) | 467/501 (14.77156초) |
| 서랍 별도 검증 | 243/263 (14.77414초) | 243/263 (14.77452초) |
| 캐비닛 평가 | 85/86 (8.73837초) | 85/86 (8.73837초) |

서랍은 별도 검증에서 성공 횟수가 같고 평균 시간 차이는 0.00038초다. 캐비닛 시연 106개 중 20개는 캐비닛 GP 학습에, 86개는 평가에 사용했다. SAIL-ASM·RoboPace까지 포함한 표는 PDF 자료 묶음을 저장소 루트에 풀고 다음 명령으로 집계한다. [회차별 집계 코드](../evidence/pdf_results.py)

```bash
python evidence/pdf_results.py report_data
```

## 한 장면 재생

1. **시연과 GP를 준비한다.** `VLA-PDF-24-30-reproduction.zip`을 저장소 루트에 푼다. `report_data/demos/`에는 원본 시연이, `robocasa_fasal/frozen/`에는 장면 목록·고정 설정·GP 학습 배열이 있다.
2. **시뮬레이터를 설치한다.** RoboCasa와 robosuite의 장면·로봇 에셋, MuJoCo, NumPy, SciPy, PyArrow가 필요하다. 보고서에 사용한 버전은 RoboCasa `7bfc60c`, robosuite `5ce6643`이다. [RoboCasa 리비전](https://github.com/robocasa/robocasa/tree/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42) · [robosuite 리비전](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c)
3. **같은 장면에서 두 정책을 재생한다.** 저장소 루트에서 아래 명령을 실행한다. `--index 0`은 각각 서랍 검증과 캐비닛 평가의 첫 장면이다. 실행기는 초기 상태의 SHA-256을 검사하고 같은 장면에서 고정 1배속과 GP 정책을 차례로 실행한다.

```bash
python -m robocasa_fasal.replay_report drawer report_data/demos/drawer --split validation --index 0
python -m robocasa_fasal.replay_report cabinet report_data/demos/cabinet --split evaluation --index 0
```

출력에서 `mark_success`는 5 cm 놓기 성공 여부, `seconds`는 시뮬레이션 시간, `first_fast`는 첫 가속 틱·프레임·배속이다. 두 예시는 실제 재생에서 원기록의 성공 여부와 시간에 일치했다. [재생 코드와 출력 형식](replay_report.py)

<details>
<summary>데이터와 모델을 다른 경로에 둔 경우</summary>

명령의 데이터 인자에 LeRobot 디렉터리를, `--artifacts`에 GP 디렉터리를 지정한다. 전자에는 `meta/`, `data/`의 Parquet, `extras/episode_*/states.npz`와 장면 XML이 필요하다. 후자에는 `cases.json`, `setting.json`, 전이·안전 GP의 입력과 라벨을 담은 NPZ가 필요하다.

</details>

## 배속을 고르는 방법

| 단계 | 계산하는 내용 | 구현 |
|---|---|---|
| 상태 관측 | 접근·파지·운반·놓기를 구분하고 손과 물체 사이 거리, 거리 변화, 파지 여부, 경로 진행도를 읽는다. | [단계 판정](phase_safety.py) · [놓기 성공 판정](drawer_carry_placement.py) |
| 후보 평가 | 1.00–1.25배 후보 11개에 대해 전이 GP는 다음 상태를, 안전 GP는 이후 1배속으로 마쳤을 때 놓기 성공을 예측한다. | [GP 학습과 정보이득](drawer_mark_grasp_gp.py) |
| 선택과 실행 | 후속 명령을 1배로 둔 3단계 검사에서 안전 하한을 통과한 후보 중 정보이득이 가장 큰 배속을 쓴다. 파지·인출 중 최대 한 명령을 가속한다. | [설정 선택·검증](drawer_mark_grasp_tradeoff.py) · [1배속 복귀](drawer_mark_phase_attribution.py) |

물리 제어 주기는 50 ms, 배속 명령의 목표 간격은 60 ms다. 캐비닛에서는 서랍 GP를 그대로 적용한 경우와 캐비닛 시연으로 다시 학습한 경우를 비교했다. [캐비닛 GP 재학습](cabinet_mark_grasp_pilot.py) · [서랍 운반 대조군](drawer_carry_baselines.py) · [캐비닛 배속 상한별 평가](cabinet_mark_baselines.py)
