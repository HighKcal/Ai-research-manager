import type {
  Application,
  Citation,
  NoteKind,
  RefLocation,
  Run,
} from "./types";

export const origins: Record<NoteKind, string> = {
  personal: "개인 메모",
  author: "저자 주장",
  ai_summary: "외부 AI 요약",
  ai_translation: "외부 AI 번역",
  reproduction: "직접 재현",
};
export const positions = {
  section: "절",
  printed_page: "인쇄 쪽",
  pdf_page: "PDF 순번",
  equation: "식",
  table: "표",
  figure: "그림",
} as const;
export function locationText(l: RefLocation) {
  return (
    (Object.keys(positions) as (keyof RefLocation)[])
      .filter((k) => !!l[k])
      .map((k) => positions[k] + " " + l[k])
      .join(" · ") || "위치 미입력"
  );
}
export function canApply(c: Citation) {
  return (
    !c.detached_at &&
    c.project_state === "active" &&
    c.state === "confirmed" &&
    c.edition.state === "verified"
  );
}
export function sameCode(r: Run, a: Application) {
  return (
    r.gpu_attempt?.purpose !== "probe" &&
    r.project_id === a.project_id &&
    r.actual_revision_id === a.revision_id &&
    !!r.started_at &&
    ["succeeded", "failed", "interrupted"].includes(r.state) &&
    !a.results.some((m) => m.run_id === r.run_id)
  );
}
export const value = (f: FormData, key: string) =>
  String(f.get(key) ?? "").trim();
export function note(f: FormData) {
  return { body: value(f, "body"), kind: value(f, "kind") };
}
export function draft(f: FormData, previous_id?: string) {
  const pdf = value(f, "pdf_page");
  return {
    previous_id,
    location: {
      ...Object.fromEntries(
        Object.keys(positions).map((k) => [k, value(f, k)]),
      ),
      pdf_page: pdf ? Number(pdf) : null,
    },
    content: value(f, "content"),
    reason: value(f, "reason"),
    notes: value(f, "body") ? [note(f)] : [],
  };
}
