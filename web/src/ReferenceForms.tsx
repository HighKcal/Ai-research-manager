import { useEffect, useState, type FormEvent } from "react";
import { Check, FileCheck, Link2, Plus } from "lucide-react";
import type {
  Application,
  Citation,
  DetailedEdition,
  Edition,
  PaperDetail,
  Workspace,
  RefLocation,
} from "./types";
import { origins, positions, value, sameCode, draft, note } from "./references";
import { short, time } from "./ui";

function form(action: (data: FormData) => void) {
  return (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    action(new FormData(e.currentTarget));
  };
}
function NoteFields({ optional = false }: { optional?: boolean }) {
  return (
    <>
      <label>
        메모 출처
        <select name="kind">
          {Object.entries(origins).map(([k, x]) => (
            <option key={k} value={k}>
              {x}
            </option>
          ))}
        </select>
      </label>
      <label>
        메모 내용
        <textarea
          name="body"
          required={!optional}
          maxLength={8000}
          placeholder="자료에 적힌 지시는 실행되지 않습니다."
        />
      </label>
    </>
  );
}
function EditionFields({ e }: { e?: Edition }) {
  return (
    <>
      <div className="fields">
        <label>
          판본 표기
          <input
            name="label"
            maxLength={256}
            placeholder="arXiv:2501.00001v1 또는 DOI"
            defaultValue={e?.label}
            required={!!e}
            readOnly={!!e?.label}
          />
        </label>
        <label>
          출판 단계
          <input
            name="stage"
            maxLength={100}
            placeholder="DOI 입력 시 필수"
            defaultValue={e?.stage}
            readOnly={!!e?.stage}
          />
        </label>
      </div>
      <label>
        출처
        <input
          name="source"
          maxLength={1200}
          defaultValue={e?.source}
          required={!!e}
          readOnly={!!e?.source}
          placeholder="읽은 자료의 출처 또는 주소"
        />
      </label>
    </>
  );
}
function editionInfo(f: FormData) {
  return {
    label: value(f, "label"),
    stage: value(f, "stage"),
    source: value(f, "source"),
  };
}
function CitationFields({
  previous: c,
  quick = false,
}: {
  previous?: Citation;
  quick?: boolean;
}) {
  const content = (
    <label>
      채택 내용
      <textarea
        name="content"
        rows={2}
        defaultValue={c?.content}
        maxLength={4000}
        placeholder="확정 전에 보완할 수 있습니다"
      />
    </label>
  );
  return (
    <>
      <div className="positions">
        {(Object.keys(positions) as (keyof RefLocation)[]).map((k) => (
          <label key={k}>
            {positions[k]}
            <input
              name={k}
              inputMode={k === "pdf_page" ? "numeric" : undefined}
              type={k === "pdf_page" ? "number" : "text"}
              min={1}
              max={1000000}
              maxLength={
                k === "section" ? 300 : k === "printed_page" ? 64 : 128
              }
              defaultValue={c?.location[k] ?? ""}
            />
          </label>
        ))}
      </div>
      <div className="fields rationale">
        <label>
          채택 이유
          <textarea
            name="reason"
            rows={2}
            defaultValue={c?.reason}
            maxLength={4000}
            placeholder="이 프로젝트에서 참고하는 이유"
          />
        </label>
        {(!quick || c) && content}
      </div>
      {quick ? (
        <details>
          <summary>{c ? "메모 함께 저장" : "채택 내용과 메모 추가"}</summary>
          {!c && content}
          <NoteFields optional />
        </details>
      ) : (
        <NoteFields optional />
      )}
    </>
  );
}
export function PaperForm({ w }: { w: Workspace }) {
  const p = w.snap.project;
  const [link, setLink] = useState(p?.state === "active");
  const [title, setTitle] = useState("");
  const [identifier, setIdentifier] = useState("");
  const candidates = w.snap.papers.filter(
    (x) =>
      x.title.toLowerCase() === title.trim().toLowerCase() ||
      (identifier.trim() &&
        x.identifier.toLowerCase() === identifier.trim().toLowerCase()),
  );
  const [version] = useState(w.snap.papers_version);
  const [pv] = useState(p?.version);
  return (
    <form
      className="panel"
      onSubmit={form(async (f) => {
        const first = link && p;
        const r = await w.write("/papers", version, {
          title,
          authors: value(f, "authors"),
          identifier,
          edition: {
            ...editionInfo(f),
            notes: !first && value(f, "body") ? [note(f)] : [],
          },
          initial: first
            ? {
                project_id: p.project_id,
                project_version: pv,
                citation: draft(f),
              }
            : undefined,
        });
        if (r) w.go({ ...w.route, id: r.paper_id });
      })}
    >
      <h2>논문과 판본 등록</h2>
      <label>
        논문 제목
        <input
          required
          maxLength={500}
          value={title}
          onChange={(e) => setTitle(e.target.value)}
        />
      </label>
      <div className="fields">
        <label>
          저자
          <input name="authors" maxLength={2000} />
        </label>
        <label>
          원래 식별자
          <input
            value={identifier}
            onChange={(e) => setIdentifier(e.target.value)}
            maxLength={300}
          />
        </label>
      </div>
      {candidates.length > 0 && (
        <div className="alert">
          같은 제목이나 식별자가 있습니다. 기존 논문에 판본을 추가하거나 별도로
          저장하세요.
          {candidates.map((x) => (
            <button
              type="button"
              key={x.paper_id}
              onClick={() => w.go({ ...w.route, id: x.paper_id })}
            >
              {x.title} · {short(x.paper_id)}
            </button>
          ))}
        </div>
      )}
      <EditionFields />
      {p?.state === "active" && (
        <label>
          <input
            type="checkbox"
            checked={link}
            onChange={(e) => setLink(e.target.checked)}
          />
          {p.name}에 인용도 함께 임시 저장
        </label>
      )}
      {link && p ? <CitationFields /> : <NoteFields optional />}
      <button type="submit" className="primary">
        <Plus />
        임시 저장
      </button>
    </form>
  );
}
export function MoreEdition({
  w,
  paper: p,
}: {
  w: Workspace;
  paper: PaperDetail;
}) {
  return (
    <details className="add-edition">
      <summary>새 판본 추가</summary>
      <form
        className="stack"
        onSubmit={form(
          (f) =>
            void w.write("/papers/" + p.paper_id + "/editions", p.version, {
              edition: editionInfo(f),
            }),
        )}
      >
        <EditionFields />
        <button type="submit">별도 판본으로 저장</button>
      </form>
    </details>
  );
}
export function AddNote({ w, row }: { w: Workspace; row: Edition | Citation }) {
  const path =
    "citation_id" in row
      ? "/citations/" + row.citation_id
      : "/editions/" + row.edition_id;
  return (
    <details>
      <summary>{"citation_id" in row ? "인용" : "판본"} 메모 추가</summary>
      <form
        className="stack"
        onSubmit={form(
          (f) => void w.write(path + "/notes", row.version, { note: note(f) }),
        )}
      >
        <NoteFields />
        <button type="submit">메모 저장</button>
      </form>
    </details>
  );
}
export function VerifyEdition({ w, e }: { w: Workspace; e: DetailedEdition }) {
  const [path, setPath] = useState(e.original || "");
  const [hash, setHash] = useState("");
  const [error, report] = useState("");
  const [reading, setReading] = useState(false);
  const check = async () => {
    setReading(true);
    setHash("");
    report("");
    try {
      const data = await w.readExtra<{ sha256: string }>(
        "/original?path=" + encodeURIComponent(path.trim()),
      );
      setHash(data.sha256);
    } catch (err) {
      report((err as Error).message);
    } finally {
      setReading(false);
    }
  };
  return (
    <details>
      <summary>
        <FileCheck /> 원문 대조와 판본 확인
      </summary>
      <form
        className="stack"
        onSubmit={form(
          (f) =>
            void w.write("/editions/" + e.edition_id + "/verify", e.version, {
              ...editionInfo(f),
              checked_on: value(f, "checked_on"),
              scope: value(f, "scope"),
              original: path.trim() || null,
              sha256: hash || null,
            }),
        )}
      >
        <p>
          직접 읽은 범위만 입력하세요. 식별 근거가 달라졌다면 새 판본을
          추가하세요.
        </p>
        <EditionFields e={e} />
        <div className="fields">
          <label>
            확인일
            <input
              type="date"
              name="checked_on"
              required
              max={new Date(w.snap.server_time).toISOString().slice(0, 10)}
              defaultValue={new Date(w.snap.server_time)
                .toISOString()
                .slice(0, 10)}
            />
          </label>
          <label>
            확인한 범위
            <input
              name="scope"
              required
              defaultValue={e.scope}
              maxLength={1000}
            />
          </label>
        </div>
        <label>
          원문 상대경로
          <input
            placeholder="선택 사항 · 자료 폴더의 papers 기준"
            readOnly={!!e.original || reading}
            value={path}
            onChange={(ev) => {
              setHash("");
              setPath(ev.target.value);
            }}
          />
        </label>
        {path.trim() && (
          <button type="button" disabled={reading} onClick={() => void check()}>
            원문 해시 조회
          </button>
        )}
        {error && <div role="alert">{error}</div>}
        {hash && <div className="mono">SHA-256 · {hash}</div>}
        {hash && e.sha256 && hash !== e.sha256 && (
          <div className="alert">
            이전에 확인한 원문과 다릅니다. 다시 대조하면 재확인 필요로 남습니다.
          </div>
        )}
        <label>
          <input type="checkbox" required />
          출처와 판본, 위 범위를 직접 대조했습니다.
        </label>
        <button
          className="primary"
          disabled={(!!path.trim() && !hash) || reading}
          type="submit"
        >
          <Check />
          판본 확인 기록
        </button>
      </form>
    </details>
  );
}
export function NewCitation({
  w,
  edition: e,
  previous,
}: {
  w: Workspace;
  edition: Edition;
  previous?: Citation;
}) {
  const p = w.snap.project!;
  const [dirty, setDirty] = useState(false);
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  return (
    <details className="quick-citation">
      <summary>{previous ? "수정 인용 추가" : p.name + "에 인용 추가"}</summary>
      <form
        className="stack"
        data-unsaved-citation={dirty}
        onInput={(event) => {
          setDirty(
            Array.from(event.currentTarget.elements).some((field) =>
              field instanceof HTMLSelectElement
                ? field.selectedIndex !== 0
                : (field instanceof HTMLInputElement ||
                    field instanceof HTMLTextAreaElement) &&
                  field.value !== field.defaultValue,
            ),
          );
        }}
        onSubmit={form(
          (f) =>
            void w.write(
              "/projects/" + p.project_id + "/citations",
              p.version,
              {
                edition_id: e.edition_id,
                edition_version: e.version,
                citation: draft(f, previous?.citation_id),
              },
            ),
        )}
      >
        <small>
          <strong>
            {p.name} · {e.label || "판본 미지정"}
          </strong>
        </small>
        <small role="status">
          {dirty
            ? "저장 전 이동하면 입력한 내용이 사라집니다."
            : previous
              ? "이전 인용은 유지하고 새 ID로 저장합니다."
              : "위치와 이유만 먼저 저장할 수 있습니다."}
        </small>
        <CitationFields previous={previous} quick />
        <button type="submit" className="primary">
          인용 임시 저장
        </button>
      </form>
    </details>
  );
}
export function ApplyForm({ w, c }: { w: Workspace; c: Citation }) {
  const revisions = w.snap.revisions ?? [];
  const [id, select] = useState("");
  const r = revisions.find((r) => r.revision_id === id);
  if (!revisions.length) return <p>먼저 PC에서 코드 버전을 등록하세요.</p>;
  return (
    <details>
      <summary>코드에 적용</summary>
      <form
        className="stack"
        onSubmit={form(
          (f) =>
            void w.write(
              "/citations/" + c.citation_id + "/applications",
              c.version,
              {
                edition_version: c.edition.version,
                revision_id: id,
                path: value(f, "path"),
                symbol: value(f, "symbol"),
              },
            ),
        )}
      >
        <label>
          적용한 코드 버전
          <select value={id} required onChange={(e) => select(e.target.value)}>
            <option value="">버전을 선택하세요</option>
            {revisions.map((v) => (
              <option key={v.revision_id} value={v.revision_id}>
                {short(v.revision_id)} · {time(v.created_at)} ·{" "}
                {short(v.content_hash)}
              </option>
            ))}
          </select>
        </label>
        {r && (
          <>
            <details>
              <summary>커밋과 입력 해시</summary>
              <code>
                {r.manifest.commit || "커밋 없음"} · {r.content_hash}
              </code>
            </details>
            <label>
              코드 경로
              <select key={r.revision_id} required name="path">
                {Object.keys(r.manifest.files)
                  .filter((k) => k.startsWith("code/"))
                  .map((k) => (
                    <option key={k} value={k.slice(5)}>
                      {k.slice(5)}
                    </option>
                  ))}
              </select>
            </label>
            <label>
              심볼 또는 범위
              <input name="symbol" maxLength={300} />
            </label>
            <button type="submit">
              <Link2 />
              적용 기록
            </button>
          </>
        )}
      </form>
    </details>
  );
}
export function LinkRun({
  w,
  c,
  a,
}: {
  w: Workspace;
  c: Citation;
  a: Application;
}) {
  const options = w.snap.batches
    .flatMap((b) => b.runs)
    .filter((r) => sameCode(r, a));
  const [key, set] = useState("");
  const r = options.find((x) => x.run_id === key);
  if (!options.length)
    return <small>이 버전으로 실행한 미연결 결과가 없습니다.</small>;
  return (
    <details>
      <summary>실행 결과 연결</summary>
      <form
        className="stack"
        onSubmit={form((f) => {
          if (r)
            void w.write(
              "/applications/" + a.application_id + "/runs",
              a.version,
              {
                edition_version: c.edition.version,
                run_id: r.run_id,
                run_version: r.version,
                observation: value(f, "observation"),
                limitations: value(f, "limitations"),
              },
            );
        })}
      >
        <label>
          완료된 실행
          <select value={key} onChange={(e) => set(e.target.value)} required>
            <option value="">실행을 선택하세요</option>
            {options.map((x) => (
              <option value={x.run_id} key={x.run_id}>
                {x.name} · {short(x.run_id)} · {time(x.started_at)}
              </option>
            ))}
          </select>
        </label>
        {r && (
          <small>
            {r.evaluation.metric} · {r.metrics?.value ?? "결측"} ·{" "}
            {r.evaluation.source === "measured" ? "실측" : "모의"}
          </small>
        )}
        <label>
          관측 결과
          <textarea name="observation" required maxLength={4000} />
        </label>
        <label>
          해석의 한계
          <textarea name="limitations" required maxLength={4000} />
        </label>
        <button type="submit">
          <Link2 />
          결과 저장
        </button>
      </form>
    </details>
  );
}
