import { expect, test } from "vitest";
import { choicePayload, grade, activeChoice, permittedPairs } from "../src/gpu";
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
