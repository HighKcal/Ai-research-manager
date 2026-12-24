import { it, expect } from "vitest";
import {
  changedRange,
  completeFiles,
  currentTarget,
  sameReview,
  splitPath,
} from "../src/inspection";
import type { Review, Workspace } from "../src/types";

it("keeps the full path and isolates the different tail in either order", () => {
  const prefix = "/work/" + "공통/".repeat(21) + "실험_";
  const paths = [prefix + "🟡.py", prefix + "🟢.py", "/work/other"];
  for (const list of [paths, [...paths].reverse()]) {
    for (const path of paths) {
      const [left, right] = splitPath(path, list);
      expect(left + right).toBe(path);
      if (path.startsWith(prefix)) expect(left).toBe(prefix);
      expect(right).not.toBe("");
    }
  }
});

it("preserves line breaks, additions, deletions and empty files in both views", () => {
  for (const [a, b] of [
    ["", "한 줄\n"],
    ["x\n", ""],
    ["x\n\n", "x\n y\n\n"],
    ["앞\n이전\n끝\n", "앞\n이후\n끝\n"],
    ["1", "1\n"],
  ]) {
    const parts = changedRange(a, b);
    expect(parts.before.join("")).toBe(a);
    expect(parts.after.join("")).toBe(b);
    expect(parts.before[1]).not.toBe(parts.after[1]);
  }
});

it("keeps identical lines out of separate edits and preserves a large proposal", () => {
  const before = "seed: 17\neval_steps: 100\nsplit: validation\n".repeat(150);
  const after = before.replaceAll("100", "50");
  const change = changedRange(before, after);
  expect(change.rangeOnly).toBe(false);
  for (const side of ["before", "after"] as const) {
    expect(change[side].join("")).toBe(side === "before" ? before : after);
    expect(change[side].filter((_, i) => i % 2).join("")).toBe(
      (side === "before" ? "eval_steps: 100\n" : "eval_steps: 50\n").repeat(
        150,
      ),
    );
  }
  const shifted = changedRange("a\nb\nc\nd\n", "b\nx\nc\nd\ny\n");
  expect(shifted.before.filter((_, i) => i % 2).join("")).toBe("a\n");
  expect(shifted.after.filter((_, i) => i % 2).join("")).toBe("x\ny\n");
  const large = changedRange(before.repeat(10), after.repeat(10));
  expect(large.rangeOnly).toBe(true);
  expect(large.before.join("")).toBe(before.repeat(10));
  expect(large.after.join("")).toBe(after.repeat(10));
});

const file = {
  path: "/work/a.py",
  name: "a.py",
  before: "0\n",
  after: "1\n",
  before_hash: "old",
  after_hash: "new",
};
const review = {
  kind: "file",
  version: 2,
  can_accept: 1,
  epoch: "one",
  target_hash: "digest",
  control_version: 1,
  target: {
    scope: "once",
    account: "simulation",
    policy: "simulation-read-only-v1",
    cwd: "/work",
    files: [file],
    changes: [{ kind: { type: "update" }, path: "a.py" }],
  },
} as Review;

it("allows only complete one-time file proposals", () => {
  expect(completeFiles(review)).toBeTruthy();
  for (const update of [
    { scope: "session" },
    { blocked: "unsafe" },
    { files: [] },
    { changes: [] },
    { files: [{ ...file, path: "/work/b.py" }] },
    { files: [{ ...file, after_hash: "" }] },
  ]) {
    expect(
      completeFiles({ ...review, target: { ...review.target, ...update } }),
    ).toBeFalsy();
  }
  for (const kind of ["command", "permissions", "network", "question"]) {
    expect(completeFiles({ ...review, kind })).toBeFalsy();
  }
  expect(completeFiles({ ...review, can_accept: 0 })).toBeFalsy();
});

it("does not carry a decision across replaced requests, control versions or scope", () => {
  expect(sameReview(review, { ...review, server_time: 42 })).toBe(true);
  for (const change of [
    { target_hash: "other" },
    { control_version: 2 },
    { version: 3 },
    { epoch: "two" },
    {
      target: { ...review.target, files: [{ ...file, after: "different\n" }] },
    },
  ]) {
    expect(sameReview(review, { ...review, ...change })).toBe(false);
  }
});

it("requires a live project and matching work copy even for an unscoped inbox link", () => {
  const ids = {
    project_id: "P",
    conversation_id: "C",
    task_id: "T",
    item_id: "I",
  };
  const target = {
    ...review.target,
    ...ids,
    scope_hash: "scope",
    epoch: "one",
    thread_id: "thread",
    turn_id: "turn",
  };
  const request = {
    ...review,
    ...ids,
    target,
    request_id: "R",
    expires_at: 999,
  };
  const w = {
    route: { page: "inbox", id: "R" },
    snap: {
      projects: [{ project_id: "P", state: "active", scope_hash: "scope" }],
      conversations: [{ ...target, state: "active" }],
      tasks: [
        { ...ids, turn_id: "turn", control_version: 1, state: "running" },
      ],
    },
  } as unknown as Workspace;
  expect(currentTarget(w, request)).toBe(true);
  expect(
    currentTarget(w, { ...request, target: { ...target, cwd: "/another" } }),
  ).toBe(false);
  expect(
    currentTarget(w, { ...request, target: { ...target, turn_id: "" } }),
  ).toBe(false);
  w.snap.projects[0].scope_hash = "changed";
  expect(currentTarget(w, request)).toBe(false);
  w.snap.projects = [];
  expect(currentTarget(w, request)).toBe(false);
});
