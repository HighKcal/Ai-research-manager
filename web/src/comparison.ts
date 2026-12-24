import { useEffect, useState } from "react";
import type { Comparison, Evaluation, Run, Workspace } from "./types";
import { Fault, currentRead } from "./network";
import { reasons } from "./conditions";

const additionalReasons: Record<string, string> = {
  user_cancelled: "사용자가 취소함",
  incomplete: "결과 수집 미완료",
  overflow: "차이가 표시 범위를 벗어났습니다.",
  wrong_evaluation: "등록된 평가 기준과 다릅니다.",
  metrics_missing: "지표 파일이 없습니다.",
  output_replaced: "결과 파일이 교체됐습니다.",
  wrong_run: "다른 실행의 결과입니다.",
  required_output_missing: "필수 결과물이 없습니다.",
};
export function reasonText(code: string) {
  if (/^exit_\d+$/.test(code)) return "종료 코드 " + code.slice(5);
  if (/^signal_\d+$/.test(code)) return "종료 신호 " + code.slice(7);
  return reasons[code] ?? additionalReasons[code] ?? "사유 확인 필요";
}
export const source = (value?: string) =>
  value === "measured"
    ? "실측"
    : value === "simulated"
      ? "모의"
      : "출처 미확인";
export function metricName(e: Evaluation) {
  if (e.split === "validation" && (e.metric === "loss" || e.metric === "mse"))
    return "검증 손실";
  return e.metric;
}

// Preserve every significant digit supplied by the API, including tiny nonzero values.
export function reading(value: number) {
  const s = String(value);
  if (!s.includes(".") || s.includes("e")) return s.replace(/^-/, "−");
  return s.replace(/^-/, "−").padEnd(s.indexOf(".") + 3, "0");
}

export function comparisonPath(base: Run, target: Run, history = false) {
  return (
    "/compare?" +
    new URLSearchParams({
      project_id: target.project_id,
      history: String(history),
      baseline_id: base.run_id,
      target_id: target.run_id,
      metric: base.evaluation.metric,
    })
  );
}

export function matchesPair(c: Comparison, base: Run, target: Run) {
  return (
    c.base.project_id === target.project_id &&
    c.target.project_id === target.project_id &&
    base.project_id === target.project_id &&
    c.base.run_id === base.run_id &&
    c.target.run_id === target.run_id &&
    c.base.state === base.state &&
    c.target.state === target.state &&
    c.base.version === base.version &&
    c.target.version === target.version
  );
}

export function comparisonReason(c: Comparison) {
  const names: Record<string, string> = {
    source: "출처",
    unit: "단위",
    denominator: "분모",
    aggregation: "집계",
    interval: "구간",
    dataset: "데이터",
    split: "분할",
    metric: "지표",
    definition: "정의",
    direction: "개선 방향",
  };
  return [
    c.reason && reasonText(c.reason),
    ...c.incompatible.map((x) => names[x] ?? x),
  ]
    .filter(Boolean)
    .join(" · ");
}

export type Pair = { base: Run; target: Run };
export type Readings = Map<string, Comparison | null>;
// Only request the pairs currently shown. A preview failure must never block the list.
// An old generation, different versions or late replies cannot supply a verdict.
export function useComparisons(w: Workspace, pairs: Pair[]) {
  const { snap, readExtra } = w;
  const history = !!w.route.history;
  const [results, update] = useState<{
    generation: string;
    values: Readings;
  }>();
  // Completed pairs keep their verdict through unrelated poll events. Run versions
  // and the generation are checked again on every render, before showing any value.
  const visible: Readings = new Map();
  if (results?.generation === snap.generation) {
    for (const { base, target } of pairs) {
      const c = results.values.get(target.run_id);
      if (c === null || (c && matchesPair(c, base, target)))
        visible.set(target.run_id, c);
    }
  }
  useEffect(() => {
    if (!pairs.length) return;
    const ctrl = new AbortController();
    let next = 0;
    const values: Readings = new Map(visible);
    async function read() {
      while (!ctrl.signal.aborted && next < pairs.length) {
        const { base, target } = pairs[next++];
        if (values.get(target.run_id)) continue;
        let result: Comparison | null = null;
        try {
          const c = await readExtra<Comparison>(
            comparisonPath(base, target, history),
            ctrl.signal,
          );
          if (
            currentRead(c, snap, snap.as_of_seq) &&
            matchesPair(c, base, target)
          )
            result = c;
        } catch (error) {
          if (error instanceof Fault && error.status === 401) {
            ctrl.abort();
            return;
          }
          /* The full comparison remains available on the run page. */
        }
        if (ctrl.signal.aborted || document.hidden) return;
        values.set(target.run_id, result);
        update({ generation: snap.generation, values: new Map(values) });
      }
    }
    void read();
    void read();
    return () => ctrl.abort();
  }, [snap, pairs, history, readExtra]);
  return visible;
}
