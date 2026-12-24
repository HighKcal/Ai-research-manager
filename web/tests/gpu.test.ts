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
