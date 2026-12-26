import { it, expect } from "vitest";
import {
  reading,
  reasonText,
  metricName,
  source,
  comparisonReason,
  matchesPair,
  comparisonPath,
} from "../src/comparison";
import type { Comparison, Run } from "../src/types";

const base = {
  run_id: "A",
  project_id: "P",
  version: 1,
  evaluation: { metric: "loss", split: "validation" },
} as Run;
const target = { ...base, run_id: "B", version: 2 };
const pair = { base, target } as Comparison;

it("distinguishes missing launch evidence from a failed or busy device", () => {
  expect(reasonText("launch_unconfirmed")).toContain("시작 기록");
  expect(reasonText("child_unconfirmed")).toContain("프로세스");
  expect(reasonText("unbound_service")).toContain("감독 서비스");
  expect(reasonText("creation_uncertain")).toContain("생성");
  expect(reasonText("lost_directory")).toContain("폴더");
  expect(reasonText("future_reason")).toBe("사유 확인 필요");
});

it("keeps precision, signed values and the measured zero distinct", () => {
  expect(reading(0.4)).toBe("0.40");
  expect(reading(0)).toBe("0");
  expect(reading(-0.0349)).toBe("−0.0349");
  expect(reading(0.00000001)).toBe("1e-8");
  expect(metricName(base.evaluation)).toBe("검증 손실");
  expect(metricName({ ...base.evaluation, split: "test" })).toBe("loss");
  expect(source("measured")).toBe("실측");
  expect(source("simulated")).toBe("모의");
  expect(source()).toBe("출처 미확인");
});

it("accepts only the selected project, ordered pair and versions", () => {
  expect(matchesPair(pair, base, target)).toBe(true);
  expect(matchesPair(pair, target, base)).toBe(false);
  expect(matchesPair(pair, base, { ...target, version: 3 })).toBe(false);
  expect(matchesPair(pair, base, { ...target, state: "running" })).toBe(false);
  expect(matchesPair(pair, { ...base, version: 4 }, target)).toBe(false);
  expect(matchesPair(pair, { ...base, project_id: "Q" }, target)).toBe(false);
  const query = new URLSearchParams(
    comparisonPath(base, target, true).split("?")[1],
  );
  expect(Object.fromEntries(query)).toEqual({
    project_id: "P",
    baseline_id: "A",
    target_id: "B",
    metric: "loss",
    history: "true",
  });
});

it("names the incompatible evaluation fields reported by the server", () => {
  expect(
    comparisonReason({
      ...pair,
      reason: "different_evaluation",
      incompatible: ["source", "denominator", "dataset"],
    }),
  ).toContain("출처 · 분모 · 데이터");
  expect(
    comparisonReason({ ...pair, reason: "partial", incompatible: [] }),
  ).toContain("부분값");
});
