import { expect, test } from "vitest";
import {
  choicePayload,
  grade,
  activeChoice,
  permittedPairs,
  commonChoices,
  calibrationRates,
  type BatchReview,
  type Preview,
  type Pair,
} from "../src/gpu";
import type { Selection } from "../src/gpu";
import type { Condition } from "../src/types";

const original = {
  seed: "18446744073709551615",
  parameters: { mb: 4, ga: 4, tag: " keep " },
} as unknown as Condition;
const changed = {
  ...original,
  parameters: { ...original.parameters, mb: 2, ga: 8 },
};
const picked = {
  version: 4,
  profile_id: "p",
  original_condition: original,
  preview_hash: "h",
  selected_candidate_id: "x",
  policy: { mode: "recommend" },
} as Selection;
test("GPU choices follow a selected row only, never a cloned or edited condition", () => {
  const rows = [original, changed, { ...changed }];
  const selected = new Map([[changed, picked]]);
  expect(choicePayload(rows, selected)).toEqual({
    gpu_choices: [
      {
        position: 2,
        profile_id: "p",
        original_condition: original,
        preview_hash: "h",
        selected_candidate_id: "x",
        policy: { mode: "recommend" },
      },
    ],
  });
  expect(choicePayload([original, { ...changed }], selected)).toEqual({});
  expect(activeChoice(picked, 5, ["p"])).toBe(false);
  expect(activeChoice(picked, 4, [])).toBe(false);
  expect(activeChoice(picked, 4, ["p"])).toBe(true);
});
test("GPU grades are server decisions and only explicitly permitted pairs are used", () => {
  expect(grade("qualified")).toContain("제한");
  expect(grade("incompatible")).toBe("비교 불가");
  expect(grade(undefined)).toBe("");
  expect(
    permittedPairs(
      [
        [1, 16],
        [2, 8],
        [4, 4],
      ],
      ["2×8", "4×8"],
    ),
  ).toEqual([[2, 8]]);
});

test("fixed reproduction and manual selection clear all previous probe permissions", async () => {
  const { planPolicy, initialBudget, canDraft, isProbe } =
    await import("../src/gpu");
  const common = {
    allow: ["micro_accum_pair"] as "micro_accum_pair"[],
    pairs: [[1, 16] as [number, number]],
    headroom_mib: 768,
    independent: ["lr"],
  };
  const limits = { ...initialBudget, probes: "3", unmeasured: true };
  const automatic = planPolicy("auto", common, limits);
  expect(automatic).toMatchObject({
    max_probes: 3,
    probe_timeout_s: 120,
    probe_total_s: 300,
    allow_unmeasured_probe: true,
    max_extra_runs: 0,
    valid_for_s: 28800,
  });
  expect(planPolicy("auto", common, initialBudget)).toMatchObject({
    max_probes: 0,
    allow_unmeasured_probe: false,
  });
  expect(planPolicy("reproduce", common, limits)).toEqual({
    ...common,
    mode: "reproduce",
    pairs: [],
    allow: [],
    valid_for_s: 28800,
  });
  expect(planPolicy("recommend", common, limits)).toEqual({
    ...common,
    mode: "recommend",
  });
  expect(
    planPolicy("auto", common, { ...limits, probes: "3.1" }),
  ).toBeUndefined();
  expect(
    planPolicy("auto", common, { ...limits, total: "10" }),
  ).toBeUndefined();
  expect(
    planPolicy("auto", common, { ...limits, valid: "604801" }),
  ).toBeUndefined();
  expect(canDraft({ ...original, baseline: 1, depends_on: null })).toBe(false);
  expect(canDraft({ ...original, baseline: null, depends_on: null })).toBe(
    true,
  );
  expect(
    isProbe({
      gpu_attempt: { purpose: "probe", ordinal: 1, gpu_plan_id: "g" },
    }),
  ).toBe(true);
  expect(isProbe({})).toBe(false);
});

test("the last passed probe counts immediately, even if no train is issued", async () => {
  const { maxProbed } = await import("../src/gpu");
  const attempt = (m: number, verdict: string | null) =>
    ({
      purpose: "probe",
      verdict,
      selection: { pair: [m, 16 / m] },
    }) as import("../src/gpu").Attempt;
  expect(maxProbed([])).toBeNull();
  expect(maxProbed([attempt(1, "passed"), attempt(2, "passed")])).toBe(2);
  expect(
    maxProbed([attempt(1, "passed"), attempt(2, null), attempt(4, "failed")]),
  ).toBe(1);
});

test("draft baseline must be a terminal non-probe", async () => {
  const { canDraft } = await import("../src/gpu");
  const r = { ...original, baseline: "run", depends_on: null };
  expect(canDraft(r, [{ run_id: "run", state: "running" }])).toBe(false);
  expect(
    canDraft(r, [
      {
        run_id: "run",
        state: "succeeded",
        gpu_attempt: { purpose: "probe", ordinal: 1, gpu_plan_id: "p" },
      },
    ]),
  ).toBe(false);
  expect(canDraft(r, [{ run_id: "run", state: "succeeded" }])).toBe(true);
});

test("a fresh start requires an explicit choice and two allowed pairs", async () => {
  const { initialBudget, planPolicy } = await import("../src/gpu");
  const base = {
    allow: ["micro_accum_pair"] as "micro_accum_pair"[],
    pairs: [
      [4, 4],
      [2, 8],
    ] as [number, number][],
    headroom_mib: 768,
    independent: ["lr"],
  };
  const opted = { ...initialBudget, restart: true };
  expect(planPolicy("auto", base, initialBudget)).toMatchObject({
    reuse: "none",
    max_extra_runs: 0,
  });
  expect(planPolicy("auto", base, opted)).toMatchObject({
    reuse: "from_start",
    max_extra_runs: 1,
  });
  expect(
    planPolicy("auto", { ...base, pairs: [[2, 8]] }, opted),
  ).toBeUndefined();
  for (const mode of ["recommend", "reproduce"] as const) {
    expect(planPolicy(mode, base, opted)).not.toHaveProperty("reuse");
    expect(planPolicy(mode, base, opted)).not.toHaveProperty("max_extra_runs");
  }
});

test("a checkpoint allowance is explicit, single-use and incompatible with from_start", async () => {
  const { initialBudget, planPolicy } = await import("../src/gpu");
  const base = {
    allow: ["micro_accum_pair"] as "micro_accum_pair"[],
    pairs: [
      [4, 4],
      [2, 8],
    ] as [number, number][],
    headroom_mib: 768,
    independent: ["lr"],
  };
  const chosen = { ...initialBudget, checkpoint: true };
  expect(planPolicy("auto", base, initialBudget)?.reuse).toBe("none");
  expect(planPolicy("auto", base, chosen)).toMatchObject({
    reuse: "checkpoint",
    max_extra_runs: 1,
  });
  expect(
    planPolicy("auto", base, { ...chosen, restart: true }),
  ).toBeUndefined();
  for (const mode of ["recommend", "reproduce"] as const) {
    expect(planPolicy(mode, base, chosen)).not.toHaveProperty("reuse");
  }
});

test("a boundary command needs opt-in and a compatible automatic plan", async () => {
  const { initialBudget, planPolicy } = await import("../src/gpu");
  const base = {
    allow: ["micro_accum_pair"] as "micro_accum_pair"[],
    pairs: [
      [4, 4],
      [2, 8],
    ] as [number, number][],
    headroom_mib: 768,
    independent: [],
  };
  expect(initialBudget.online).toBe("off");
  const opts = {
    ...initialBudget,
    probes: "2",
    online: "shrink_next" as const,
  };
  expect(planPolicy("auto", base, initialBudget)).not.toHaveProperty(
    "online_change",
  );
  expect(planPolicy("auto", base, opts)).toMatchObject({
    online_change: true,
    reuse: "none",
    max_extra_runs: 0,
  });
  expect(
    planPolicy("auto", base, { ...opts, online: "save_and_exit" }),
  ).toMatchObject({
    online_change: true,
    reuse: "checkpoint",
    max_extra_runs: 1,
  });
  for (const conflict of [
    { checkpoint: true },
    { restart: true },
    { probes: "0" },
  ]) {
    expect(planPolicy("auto", base, { ...opts, ...conflict })).toBeUndefined();
  }
  for (const change of [{ pairs: base.pairs.slice(1) }, { headroom_mib: 0 }]) {
    expect(planPolicy("auto", { ...base, ...change }, opts)).toBeUndefined();
  }
  for (const mode of ["reproduce", "recommend"] as const) {
    expect(planPolicy(mode, base, opts)).not.toHaveProperty("online_change");
  }
});

test("an opt-in reference is bound to a verified result on the current preview", async () => {
  const { adviceLink } = await import("../src/gpu");
  const hash = "c".repeat(64);
  const data = {
    state: "verified",
    project_id: "p",
    result_hash: hash,
    input_hash: "i",
    summary: { preview_hash: "view", revision_id: "rev" },
    result: { revision_id: "rev", input_hash: "i" },
  };
  const view = {
    preview_hash: "view",
    requested: { revision_id: "rev" },
    policy: { mode: "recommend", advice: "agent" },
    advisory: data,
  } as unknown as import("../src/gpu").Preview;
  expect(adviceLink(view)).toEqual({});
  expect(adviceLink(view, hash)).toEqual({ advice_hash: hash });
  expect(adviceLink(view, "a".repeat(64))).toEqual({});
  expect(adviceLink({ ...view, preview_hash: "other" }, hash)).toEqual({});
  expect(
    adviceLink({ ...view, policy: { ...view.policy, advice: "off" } }, hash),
  ).toEqual({});
  for (const changed of [
    { state: "unknown" },
    { input_hash: "stale" },
    { result: undefined },
    { summary: { preview_hash: "view", revision_id: "stale" } },
  ]) {
    expect(
      adviceLink(
        {
          ...view,
          advisory: { ...data, ...changed },
        } as unknown as import("../src/gpu").Preview,
        hash,
      ),
    ).toEqual({});
  }
  expect(
    choicePayload(
      [changed],
      new Map([[changed, { ...picked, ...adviceLink(view, hash) }]]),
    ),
  ).toMatchObject({ gpu_choices: [{ advice_hash: hash }] });
});

test("shared recommendations intersect only fresh, explicitly allowed GPU pairs and preserve CPU rows", () => {
  const a: Condition = { ...original, device: "gpu", revision_id: "r1" };
  const b: Condition = { ...a, seed: "42" };
  const cpu: Condition = { ...a, device: "cpu" };
  const rows = [a, cpu, b];
  const now = { as_of_seq: 6, generation: "g", server_time: 100 };
  const review = (row: Condition, id: string, pairs: Pair[]): BatchReview => ({
    profile_id: id,
    view: {
      ...now,
      profile_hash: id + "h",
      project_version: 4,
      level: "L1",
      preview_hash: "preview" + id,
      policy: {
        mode: "recommend",
        pairs,
        allow: ["micro_accum_pair"],
        independent: [],
        headroom_mib: 768,
      },
      requested: row,
      locked: ["seed"],
      argv: [],
      warnings: [],
      observed_at: 100,
      budget: {
        free_b: 6000,
        minimum_b: 0,
        headroom_b: 768,
        limit_b: null,
        capacity_b: 5232,
        source: "simulated",
        availability: "available",
      },
      host: { ram_b: null, disk_b: null, ancestors_checked: false },
      static: { source: "estimated", locations: [] },
      recommended_id: id + "2",
      candidates: pairs.map(([mb, ga]) => ({
        pair: [mb, ga],
        eligible: true,
        candidate_id: id + mb,
        condition: { ...row, parameters: { ...row.parameters, mb, ga } },
        differences: {},
        reason: "estimate_only",
        memory: { state_b: 4, floor_b: 4, logits_b: null, activation_b: null },
        prediction: {
          ids: [],
          observation_ids: [],
          observed_lower_b: null,
          upper_b: null,
          reusable: false,
          throughput: null,
          range: null,
        },
      })),
    },
  });
  const first = review(a, "a", [
    [1, 16],
    [2, 8],
    [4, 4],
  ]);
  const second = {
    ...review(b, "b", [
      [4, 4],
      [2, 8],
    ]),
    advice_hash: "b".repeat(64),
  };
  second.view.policy.advice = "agent";
  second.view.requested = b;
  second.view.advisory = {
    state: "verified",
    input_hash: "input",
    result_hash: second.advice_hash,
    summary: {
      preview_hash: second.view.preview_hash,
      revision_id: b.revision_id,
    },
    result: { input_hash: "input", revision_id: b.revision_id },
  } as Preview["advisory"];
  second.view.candidates[0].eligible = false;
  const views = new Map([
    [a, first],
    [b, second],
  ]);
  const options = commonChoices(rows, views, now, 4)!;
  expect(options.map((x) => x.pair)).toEqual([[2, 8]]);
  expect(options[0].unanimous).toBe(true);
  expect(options[0].rows[1]).toBe(cpu);
  expect(options[0].rows.map((r) => r.seed)).toEqual([
    a.seed,
    cpu.seed,
    b.seed,
  ]);
  const { gpu_choices } = choicePayload(options[0].rows, options[0].selected);
  expect(gpu_choices).toMatchObject([
    {
      position: 1,
      profile_id: "a",
      selected_candidate_id: "a2",
      original_condition: a,
    },
    {
      position: 3,
      profile_id: "b",
      selected_candidate_id: "b2",
      original_condition: b,
      advice_hash: "b".repeat(64),
    },
  ]);
  expect(gpu_choices![0]).not.toHaveProperty("advice_hash");
  expect(a.parameters.mb).toBe(4);
  expect(commonChoices([a, b], views, now, 5)).toBeUndefined();
  expect(commonChoices([a, { ...b }], views, now, 4)).toBeUndefined();
  expect(
    commonChoices(rows, views, { ...now, as_of_seq: 7 }, 4),
  ).toBeUndefined();
  expect(
    commonChoices(rows, views, { ...now, generation: "other" }, 4),
  ).toBeUndefined();
  // A newer preview can arrive before the regular workspace poll.
  second.view.as_of_seq = 7;
  expect(commonChoices(rows, views, now, 4)).toBeUndefined();
  expect(commonChoices([b, cpu, a], views, now, 4)).toBeUndefined();
  first.view.as_of_seq = 7;
  expect(commonChoices(rows, views, now, 4)).toHaveLength(1);
  second.view.policy.pairs = [[4, 4]];
  expect(commonChoices(rows, views, now, 4)).toEqual([]);
  second.view.policy.mode = "auto";
  expect(commonChoices(rows, views, now, 4)).toBeUndefined();
});

test("separate comparable predictions and all training starts, including no comparison", () => {
  const history = {
    run_ids: ["good", "high", "oom", "missing"],
    comparisons: 2,
    underestimates: 1,
    confirmed_oom: 1,
  };
  expect(calibrationRates(history)).toEqual([
    "과소 예측 1/2건 (50%)",
    "CUDA 메모리 부족 확인 1/4건 (25%)",
  ]);
  expect(
    calibrationRates({ ...history, comparisons: 0, underestimates: 0 })[0],
  ).toBe("비교할 예측 상단 없음");
  expect(calibrationRates({ ...history, underestimates: 0 })[0]).toBe(
    "과소 예측 0/2건 (0%)",
  );
  expect(calibrationRates({ ...history, comparisons: 3 })[0]).toBe(
    "과소 예측 1/3건 (33.3%)",
  );
});
