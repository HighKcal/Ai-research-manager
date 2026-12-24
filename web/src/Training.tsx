import { useState } from "react";
import type { TrainingResult } from "./types";
import { Title } from "./ui";

const number = (value: number) =>
  value.toLocaleString("ko-KR", { maximumSignificantDigits: 7 });

export function Training({
  result: r,
  simulated,
}: {
  result: TrainingResult;
  simulated: boolean;
}) {
  const [cursor, focus] = useState(r.steps);
  const values = [r.initial, ...r.history];
  const max = Math.max(...values, 0.000001);
  const x = (i: number) => 6 + (348 * i) / r.steps;
  const y = (v: number) => 109 - (100 * v) / max;
  const step = Math.min(cursor, r.steps);
  const points = values.map((v, i) => x(i) + "," + y(v)).join(" ");
  return (
    <section className="panel training-chart">
      <Title
        title="검증 손실"
        detail={
          (simulated ? "모의 장치 · " : "") +
          "PyTorch " +
          r.torch +
          " · " +
          r.backend.toUpperCase() +
          " · 검증 표본 32개"
        }
      />
      <div className="spread">
        <strong role="status">
          {step}단계 · {number(values[step])} MSE
        </strong>
        <small>
          시작 {number(r.initial)} → 최종 {number(r.loss)}
        </small>
      </div>
      <div className="plot">
        <div className="axis" aria-hidden="true">
          <span>{number(max)}</span>
          <span>{number(max / 2)}</span>
          <span>0</span>
        </div>
        <div className="series">
          <svg
            preserveAspectRatio="none"
            onClick={(e) => {
              const box = e.currentTarget.getBoundingClientRect();
              const position =
                (((e.clientX - box.left) / box.width) * 360 - 6) / 348;
              focus(
                Math.min(r.steps, Math.max(0, Math.round(position * r.steps))),
              );
            }}
            viewBox="0 0 360 118"
            role="img"
            aria-label={
              "학습 단계별 평균제곱오차가 " +
              number(r.initial) +
              "에서 " +
              number(r.loss) +
              "로 바뀌었습니다."
            }
          >
            {[9, 34, 59, 84, 109].map((offset) => (
              <line
                key={offset}
                x1={6}
                x2={354}
                y1={offset}
                y2={offset}
                stroke="#dfebe9"
                strokeDasharray="3,3"
              />
            ))}
            <polygon points={"6,109 " + points + " 354,109"} fill="#2b9e8517" />
            <polyline
              points={points}
              stroke="#117960"
              strokeWidth="2"
              strokeLinejoin="round"
              fill="none"
            />
            <line
              x1={x(step)}
              x2={x(step)}
              y1={9}
              y2={109}
              stroke="#376e63"
              strokeDasharray="3,3"
            />
          </svg>
          <span
            aria-hidden="true"
            style={{
              left: (x(step) / 360) * 100 + "%",
              top: (y(values[step]) / 118) * 100 + "%",
            }}
          />
        </div>
        <input
          aria-label="손실 조회 단계"
          aria-valuetext={step + "단계, " + number(values[step]) + " MSE"}
          type="range"
          min={0}
          max={r.steps}
          value={step}
          onChange={(e) => focus(Number(e.target.value))}
        />
        <div className="spread">
          <small>초기값</small>
          <small>{r.steps}단계</small>
        </div>
      </div>
      <details>
        <summary>단계별 측정값 보기</summary>
        <div
          className="table-wrap"
          tabIndex={0}
          role="region"
          aria-label="측정값 표"
        >
          <table>
            <thead>
              <tr>
                <th>단계</th>
                <th>평균제곱오차 (MSE)</th>
              </tr>
            </thead>
            <tbody>
              {values.map((value, i) => (
                <tr key={i} aria-current={step === i ? "step" : undefined}>
                  <th scope="row">{i}</th>
                  <td>{value}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <details>
        <summary>가중치 갱신과 체크포인트 대조</summary>
        <dl>
          <dt>갱신 전</dt>
          <dd>{r.before.map(number).join(", ")}</dd>
          <dt>갱신 후</dt>
          <dd>{r.after.map(number).join(", ")}</dd>
          <dt>마지막 기울기 크기</dt>
          <dd>{number(r.gradient)}</dd>
          {r.peak_bytes !== null && (
            <>
              <dt>텐서 할당 최대</dt>
              <dd>{r.peak_bytes.toLocaleString()} B</dd>
            </>
          )}
        </dl>
        <p>저장한 가중치로 다시 계산한 검증 손실을 지표 파일과 대조했습니다.</p>
      </details>
    </section>
  );
}
