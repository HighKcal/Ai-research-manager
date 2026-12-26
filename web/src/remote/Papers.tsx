import { NotebookPen } from "lucide-react";
import { Badge, ID, short, time } from "../ui";
import { Facts, field, Pages, Row, locationText, type Context } from "./shared";
import type { CodeLink, Page, Project, ReferenceView } from "./work";
import type { NoteKind } from "../types";

const credit: Record<NoteKind, string> = {
  author: "저자의 주장",
  personal: "개인 메모",
  ai_summary: "AI 요약",
  ai_translation: "AI 번역",
  reproduction: "직접 재현",
};

export function CitationPanel({
  work,
  at,
  row: r,
  project: p,
}: Context & { row: ReferenceView; project: Project }) {
  return (
    <>
      <div>
        <small>프로젝트 인용 · {p.name}</small>
        <h1>{r.title}</h1>
        <p>{r.authors}</p>
      </div>
      <Facts
        rows={[
          ["논문", r.identifier || <ID value={r.paper_id} />],
          [
            "판본",
            <>
              {r.label || r.stage || short(r.edition_id)}{" "}
              <Badge state={r.edition_state} />
            </>,
          ],
          ["인용 위치", locationText(r.location)],
          ["상태", <Badge state={r.state} />],
        ]}
      />
      <div>
        <h2>채택한 내용</h2>
        <p className="phone-text">{r.content}</p>
      </div>
      <div>
        <h2>채택 이유</h2>
        <p className="phone-text">{r.reason}</p>
      </div>
      <section className="panel">
        <h2>반영한 코드와 실행</h2>
        {!r.code.rows.length && <small>표시할 연결이 없습니다.</small>}
        {r.code.rows.map((item) => (
          <div key={item.application_id + item.run_id} className="stack">
            <Row
              open={() =>
                work.go({
                  page: "code",
                  pid: at.pid,
                  id: item.revision_id,
                  history: at.history,
                })
              }
            >
              <code>{item.path}</code>
              <small>
                {item.symbol} · {short(item.commit_id ?? item.revision_id)}
              </small>
            </Row>
            {item.run_id && (
              <button
                onClick={() =>
                  work.go({
                    page: "run",
                    pid: at.pid,
                    id: item.run_id,
                    history: at.history,
                  })
                }
              >
                실행 {short(item.run_id)} 열기
              </button>
            )}
            {item.observation && <p>{item.observation}</p>}
            {item.limitations && <small>한계 · {item.limitations}</small>}
          </div>
        ))}
      </section>
      <section className="panel">
        <h2>인용 메모</h2>
        {p.permissions.notes && (
          <form
            className="stack"
            key={r.version}
            onSubmit={(e) => {
              e.preventDefault();
              const body = field(e.currentTarget, "note");
              if (body)
                work.write("citation.note", {
                  version: r.version,
                  project_id: p.project_id,
                  citation_id: r.citation_id,
                  note: { kind: "personal", body },
                });
            }}
          >
            <label>
              개인 메모
              <textarea
                name="note"
                autoComplete="off"
                required
                maxLength={8000}
                rows={3}
              />
            </label>
            <button className="primary">
              <NotebookPen />이 프로젝트에 메모 저장
            </button>
          </form>
        )}
        {!r.notes.rows.length && <small>저장된 메모가 없습니다.</small>}
        {r.notes.rows.map((n) => (
          <div key={n.note_id}>
            <small>
              {credit[n.kind]} · {time(n.created_at)}
            </small>
            <p className="phone-text">{n.body}</p>
          </div>
        ))}
      </section>
      <Pages work={work} at={at} next={r.notes.next ?? r.code.next} />
    </>
  );
}

export function CodePanel({
  work,
  at,
  code,
}: Context & { code: Page<CodeLink> }) {
  return (
    <>
      <div>
        <h1>코드의 논문 근거</h1>
        <ID name="코드 버전" value={at.id!} />
      </div>
      {!code.rows.length && <p>이 버전에 연결한 인용이 없습니다.</p>}
      {code.rows.map((c) => (
        <Row
          key={c.application_id}
          open={() =>
            work.go({
              page: "citation",
              pid: at.pid,
              id: c.citation_id,
              history: at.history,
            })
          }
        >
          <code>{c.path}</code> {c.symbol}
          <br />
          <strong>{c.title}</strong>
          <small>{locationText(c.location)}</small>
        </Row>
      ))}
      <Pages work={work} at={at} next={code.next} />
    </>
  );
}
