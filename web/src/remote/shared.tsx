import { useEffect, useState, type ReactNode } from "react";
import { ArrowLeft, ArrowRight, ChevronRight } from "lucide-react";
import { short, time } from "../ui";
import type { RefLocation } from "../types";
import type { Place, Revision, Work } from "./work";

export type Context = { work: Work; at: Place };
export function Row({
  children,
  open,
  label,
}: {
  children: ReactNode;
  open: () => void;
  label?: string;
}) {
  return (
    <button
      type="button"
      className="phone-row"
      aria-label={label}
      onClick={open}
    >
      <span>{children}</span>
      <ChevronRight aria-hidden="true" />
    </button>
  );
}
export function Pages({
  work,
  at,
  next,
}: {
  work: Work;
  at: Place;
  next: number | null;
}) {
  if (!at.offset && next == null) return null;
  return (
    <div className="spread">
      {!!at.offset && (
        <button
          onClick={() =>
            work.go({ ...at, offset: Math.max(0, (at.offset ?? 0) - 12) })
          }
        >
          <ArrowLeft /> 이전
        </button>
      )}
      {next != null && (
        <button onClick={() => work.go({ ...at, offset: next })}>
          다음 <ArrowRight />
        </button>
      )}
    </div>
  );
}
export function Facts({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="phone-facts">
      {rows.map(([title, content]) => (
        <div key={title}>
          <dt>{title}</dt>
          <dd>{content ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}
export function useRemaining(work: Work, until: number) {
  const [stamp, setStamp] = useState(() => work.clock);
  useEffect(() => {
    const id = setInterval(() => setStamp(work.clock), 1000);
    return () => clearInterval(id);
  }, [work]);
  return Math.max(0, Math.ceil((until - stamp) / 1000));
}
export function RevisionField({ rows }: { rows: Revision[] }) {
  return (
    <label>
      코드 버전
      <select name="revision" required>
        {rows.map((r) => (
          <option key={r.revision_id} value={r.revision_id}>
            {short(r.commit_id ?? r.revision_id)} · {time(r.created_at)}
          </option>
        ))}
      </select>
    </label>
  );
}
export function locationText(l: RefLocation) {
  return (
    [
      l.section,
      l.printed_page && l.printed_page + "쪽",
      l.pdf_page && "PDF " + l.pdf_page + "쪽",
      l.equation && "식 " + l.equation,
      l.table && "표 " + l.table,
      l.figure && "그림 " + l.figure,
    ]
      .filter(Boolean)
      .join(" · ") || "위치 미기재"
  );
}
export function field(form: HTMLFormElement, key: string) {
  return String(new FormData(form).get(key) ?? "").trim();
}
