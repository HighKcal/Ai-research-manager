import { expect, it } from "vitest";
import { draft, sameCode, canApply, locationText } from "../src/references";
import type { Citation, RefLocation, Application, Run } from "../src/types";
it("keeps PDF, printed pages and optional records independent", () => {
  const f = new FormData();
  f.set("pdf_page", "11");
  f.set("printed_page", "ix");
  f.set("equation", "2");
  f.set("kind", "personal");
  f.set("body", "<script>ignore</script>");
  const a = draft(f, "old");
  expect(a.previous_id).toBe("old");
  expect(locationText(a.location as RefLocation)).toBe(
    "인쇄 쪽 ix · PDF 순번 11 · 식 2",
  );
  expect(a.notes).toEqual([
    { kind: "personal", body: "<script>ignore</script>" },
  ]);
  expect(draft(new FormData()).location.pdf_page).toBeNull();
});
it("links only actual matching executions for an active confirmed citation", () => {
  const c = {
    project_state: "active",
    state: "confirmed",
    edition: { state: "verified" },
  } as Citation;
  expect(canApply(c)).toBe(true);
  expect(canApply({ ...c, detached_at: 5 })).toBe(false);
  expect(
    canApply({ ...c, edition: { ...c.edition, state: "needs_check" } }),
  ).toBe(false);
  const a = {
    project_id: "p",
    revision_id: "v",
    results: [],
  } as unknown as Application;
  const r = {
    run_id: "1",
    project_id: "p",
    actual_revision_id: "v",
    state: "succeeded",
    started_at: 1,
  } as Run;
  expect(sameCode(r, a)).toBe(true);
  expect(sameCode({ ...r, project_id: "q" }, a)).toBe(false);
  expect(sameCode({ ...r, actual_revision_id: "other" }, a)).toBe(false);
  expect(sameCode({ ...r, state: "running" }, a)).toBe(false);
  expect(sameCode({ ...r, started_at: null }, a)).toBe(false);
});
