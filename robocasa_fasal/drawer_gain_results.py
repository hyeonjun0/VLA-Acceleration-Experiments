"""Write the Korean result tables for the paired drawer experiment."""

from .drawer_paired_gain import OUT


NAMES = dict(
    fixed_1="고정 1배속",
    tracking_g="추적 g",
    success_g="기존 성공 여부 g",
    success_g_max="기존 성공확률 최대화",
    absolute_ridge="속도별 절대 성패 회귀",
    paired="속도별 성패 차이",
    paired_distance="성패 차이 + 거리 스케일 조정",
    paired_path="성패 차이 + 거리 스케일 조정 + 경로",
)
NAMES["fixed_1.25"] = "고정 1.25배속"


def write_report(summary, events):
    lines = [
        "# 속도 변경으로 되찾은 서랍 작업 성공",
        "",
        "접근을 시작할 때 1.00·1.05·1.10·1.25배 중 하나를 골라 그리퍼를 닫기 직전까지 유지했다. "
        "운반은 1.25배다. 한 장면의 네 속도는 같은 물리 상태에서 시작하며, 공식 작업 성공을 1, 실패를 0으로 기록했다.",
        "",
        "되찾은 성공은 1배속 실패 후 정책이 고른 속도로 성공한 경우다. 잃은 성공은 1배속 성공 후 정책이 고른 속도로 실패한 경우다. "
        "성공 1건당 시간은 실패를 포함한 전체 시뮬레이션 시간을 성공 건수로 나눈 값이다.",
        "",
        "## 가속으로 회복할 수 있었던 장면",
        "",
        "| 데이터 | 장면 | 1배속 성공 | 가속으로 회복 가능 | 네 속도 중 최상의 결과 |",
        "|---|---:|---:|---:|---:|",
    ]
    splits = dict(
        fit="기존 학습", extra_train="추가 학습", repeat_test="반복 평가", new_test="별도 평가"
    )
    for r in events:
        if r["speed"] == 1:
            n, ok, possible = r["scenes"], r["successes"], r["recoverable_any"]
            lines.append(
                f"| {splits[r['split']]} | {n} | {ok} | {possible} | {ok + possible}/{n} |"
            )
    lines += [
        "",
        "기존 학습 43장면과 반복 평가 20장면은 이전 접근 전체 실험과 같다. 추가 학습용 20장면은 이전 파지·충돌 실험의 보정 장면이고, "
        "별도 평가 20장면은 나머지 시연이다. 이번 접근 전체 실험의 학습·검증·평가 역할은 새 결과 수집 전에 지정했다. "
        "각 추가 장면에서 1배속 성공 여부와 관계없이 네 속도를 실행했다.",
        "",
        "## 기존 43장면에서 한 장면씩 제외한 검증",
        "",
        "매번 42장면으로 학습해 빠진 한 장면에서 속도를 선택했다. 거리 정규화와 전이 모델 학습에서도 해당 장면을 제외했다. "
        "회복 가능 장면 수는 네 속도 중 하나라도 1배속 실패를 성공으로 바꾼 고유 장면 수다.",
        "",
    ]

    def table(rows):
        lines.extend(
            [
                "| 정책 | 성공 | 성공률 | 되찾음 | 잃음 | 가속 선택 | 성공 1건당 시간 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            duration = (
                "산출 불가"
                if r["seconds_per_success"] is None
                else f"{r['seconds_per_success']:.2f}초"
            )
            lines.append(
                f"| {NAMES[r['policy']]} | {r['successes']}/{r['trials']} | {r['success_pct']:.1f}% "
                f"| {r['rescues']} | {r['losses']} | {r['accelerated']} | {duration} |"
            )

    table([r for r in summary if r["evaluation"] == "loo"])
    for evaluation, title in [
        ("new_test", "별도 평가 20장면"),
        ("repeat_test", "반복 평가 20장면"),
    ]:
        lines.extend(["", "## " + title, ""])
        for regime, n in [("pooled43", 43), ("pooled63", 63)]:
            lines.extend([f"### 학습 {n}장면", ""])
            table([r for r in summary if r["regime"] == regime and r["evaluation"] == evaluation])
            lines.append("")
    lines += [
        "## 기존 시드별 예산 재현",
        "",
        "시드 10개에서 각각 초기 8장면에 4장면 또는 8장면을 추가했다. 각 평가 세트 안에서 모든 시드는 동일한 20장면의 분기 결과를 공유한다.",
        "",
        "| 평가 | 추가 학습 | 정책 | 성공 | 되찾음 | 잃음 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for r in summary:
        if r["regime"].startswith("seed") and r["policy"] in (
            "tracking_g",
            "success_g",
            "paired",
            "paired_path",
        ):
            lines.append(
                f"| {splits[r['evaluation']]} | {r['regime'][-1]} | {NAMES[r['policy']]} | "
                f"{r['successes']}/{r['trials']} | {r['rescues']} | {r['losses']} |"
            )
    lines += [
        "",
        "## 학습과 판정",
        "",
        "기존 성공 여부 g는 성공 확률이 1배속 이상인 후보 중 가장 빠른 속도를 고른다. "
        "동일한 로지스틱 예측에서 성공 확률만 최대화하는 비교도 포함했다. 성패 차이 모델은 각 가속 후보에 대해 "
        "Y(후보) − Y(1배속)을 선형 릿지 회귀로 학습하고 1배속의 이득은 0으로 둔다. 가장 큰 추정 이득을 선택하고 "
        "동률이면 예정된 구간 시간이 짧은 후보를 고른다. 속도별 절대 성패 회귀는 같은 릿지 회귀 구조에서 목표만 Y(후보)로 둔 비교군이다.",
        "",
        "거리 조정은 그리퍼 좌표계의 상대 위치 3성분과 거리의 학습 평균·표준편차를 사용한다. "
        "경로 입력은 미리 주어진 시연에서 닫기 직전 20프레임 동안 물체–그리퍼 상대 경로의 이동거리 합과 "
        "연속 이동 방향 사이 평균 각도다. 시뮬레이션을 실행한 후의 관측값은 선택에 쓰지 않는다. "
        "시드별 비교에서는 이전 전이·추적 모델을 그대로 사용했다. 43·63장면 비교는 기존 43장면의 1배속 궤적으로 전이·추적 모델을 한 번 적합해 공유한다. "
        "추가 20장면은 성공 예측 모델에만 추가된다. 정규화, 릿지 강도 및 선택 기준을 별도 평가에 맞춰 조정하지 않았다.",
        "",
        "집계 CSV의 95% 구간은 1배속 대비 짝지은 성공률 차이에 대해 평가 장면을 재표집한 탐색적 구간이다. "
        "시드별 실험에서는 시드와 장면을 함께 재표집했다. 장면을 하나씩 제외하는 검증에서는 구간을 생략했다.",
        "",
        "[정책별 집계](summary.csv) · [장면별 선택과 회복·손실](choices.csv) · "
        "[속도별 예측과 실제 성패 차이](predictions.csv) · [속도별 사례 수](events.csv) · [실험 설계](design.json)",
    ]
    path = OUT / "RESULTS.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
