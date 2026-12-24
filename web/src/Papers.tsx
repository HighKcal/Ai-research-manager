import { metricName, reading, source } from "./comparison";
import { useState } from "react";
import {
  ArrowUpRight,
  BookOpen,
  BookMarked,
  ChevronRight,
  FileCode2,
  Plus,
  Unlink2,
} from "lucide-react";
import {
  AddNote,
  ApplyForm,
  LinkRun,
  MoreEdition,
  NewCitation,
  PaperForm,
  VerifyEdition,
} from "./ReferenceForms";
import type { Citation, DetailedEdition, Note, Workspace } from "./types";
import { canApply, locationText, origins } from "./references";
import { Back, Badge, Empty, ID, short, time, Title } from "./ui";

function Notes({ rows }: { rows: Note[] }) {
  return rows.map((n) => (
    <div key={n.note_id} className="paper-note">
      <small>
        {origins[n.kind]} · {time(n.created_at)}
      </small>
      <p>{n.body}</p>
    </div>
  ));
}

function Applied({
  w,
  c,
  manage = false,
}: {
  w: Workspace;
  c: Citation;
  manage?: boolean;
}) {
  const history = !!(
    c.detached_at ||
    c.project_state === "archived" ||
    w.route.history
  );
  return c.applications.map((a) => (
    <div className="application stack" key={a.application_id}>
      <div className="spread">
        <button
          className="plain mono"
          id={"application-" + a.application_id}
          data-destination={"citation-" + c.citation_id}
          onClick={() =>
            w.go({
              page: "code",
              project: c.project_id,
              id: a.revision_id,
              history,
            })
          }
        >
          <FileCode2 />
          {a.path}
          {a.symbol && " · " + a.symbol}
          <ArrowUpRight />
        </button>
        <ID name="적용" value={a.application_id} />
      </div>
      <small className="mono">
        버전 {short(a.revision_id)} ·{" "}
        {a.manifest.commit ? "커밋 " + short(a.manifest.commit) : "커밋 없음"} ·
        변경 {Object.keys(a.manifest.changes).length}개
      </small>
      <details>
        <summary>커밋과 입력 해시, 변경 내용</summary>
        {a.manifest.commit && <p className="mono">{a.manifest.commit}</p>}
        <p className="mono">{a.content_hash}</p>
        {Object.entries(a.manifest.changes).map(([file, v]) => (
          <div key={file}>
            <strong>{file}</strong>
            {Object.entries(v).map(([k, text]) => (
              <pre key={k}>
                {k}
                {"\n"}
                {text}
              </pre>
            ))}
          </div>
        ))}
      </details>
      {a.results.map(({ run: r, ...result }) => (
        <div className="outcome" key={result.result_id}>
          <button
            className="plain"
            id={"result-" + result.result_id}
            onClick={() =>
              w.go({
                page: "experiments",
                project: c.project_id,
                id: r.run_id,
                history,
              })
            }
          >
            실행 {short(r.run_id)} · {r.name}
            <ChevronRight />
          </button>
          <p>
            <Badge state={r.state} /> {metricName(r.evaluation)}{" "}
            {r.metrics
              ? reading(r.metrics.value) + " " + r.evaluation.unit
              : "결측"}{" "}
            {r.partial ? "부분값" : ""} · {source(r.evaluation.source)}
          </p>
          <dl>
            <dt>관측</dt>
            <dd>{result.observation}</dd>
            <dt>한계</dt>
            <dd>{result.limitations}</dd>
          </dl>
        </div>
      ))}
      {manage && canApply(c) && <LinkRun w={w} a={a} c={c} />}
    </div>
  ));
}
function Usage({
  w,
  c,
  embedded = false,
}: {
  w: Workspace;
  c: Citation;
  embedded?: boolean;
}) {
  const mine = w.snap.project?.project_id === c.project_id;
  const active = c.project_state === "active" && !c.detached_at;
  const editable = mine && active && !embedded;
  const e = c.edition;
  const missing = [
    e.state !== "verified" && "PC 판본 확인",
    !Object.values(c.location).some(Boolean) && "인용 위치",
    !c.content && "채택 내용",
    !c.reason && "채택 이유",
  ].filter(Boolean);
  const history = !!(w.route.history || !active);
  return (
    <div className="usage stack" id={"citation-" + c.citation_id} tabIndex={-1}>
      <div className="spread">
        <div className="actions">
          <strong>{c.project_name}</strong>
          <Badge state={c.detached_at ? "detached" : c.state} />
          {c.project_state === "archived" && <Badge state="archived" />}
        </div>
        <ID name="인용" value={c.citation_id} />
      </div>
      {(embedded || !mine) && (
        <button
          className="plain"
          id={"go-paper-" + c.citation_id}
          data-destination={"citation-" + c.citation_id}
          onClick={() =>
            w.go({
              page: "papers",
              project: c.project_id,
              id: c.paper.paper_id,
              history,
            })
          }
        >
          <BookOpen />
          {embedded ? c.paper.title : "이 프로젝트에서 열기"}
          <ArrowUpRight />
        </button>
      )}
      {embedded && (
        <small>
          {e.label} · {e.stage} <Badge state={e.state} />
        </small>
      )}
      <h3>{locationText(c.location)}</h3>
      <dl>
        <dt>채택</dt>
        <dd>{c.content || "미입력"}</dd>
        <dt>이유</dt>
        <dd>{c.reason || "미입력"}</dd>
      </dl>
      {c.previous_id && <ID name="이전 인용" value={c.previous_id} />}
      {c.confirmed_at && (
        <small>
          {time(c.confirmed_at)} 확정 · 판본 확인 기록 v{c.verified_version}
        </small>
      )}
      {c.detached_at && (
        <small>{time(c.detached_at)} 해제 · 과거 결과에서만 표시</small>
      )}
      <Notes rows={c.notes} />
      <Applied w={w} c={c} manage={editable} />
      {editable && <AddNote w={w} row={c} />}
      {editable && (
        <>
          {c.state === "draft" && missing.length > 0 && (
            <p className="alert">
              확정에 필요한 항목 · {missing.join(", ")}
              {missing.length > Number(e.state !== "verified") &&
                " — 수정 인용에 보완하세요."}
            </p>
          )}
          {c.state === "draft" && (
            <button
              className="primary"
              disabled={!!missing.length}
              onClick={() => {
                if (
                  confirm(
                    c.project_name +
                      " · " +
                      e.label +
                      " · " +
                      locationText(c.location) +
                      " 인용을 확정할까요? 확정한 인용은 수정 이력으로만 바꿀 수 있습니다.",
                  )
                )
                  void w.write(
                    "/citations/" + c.citation_id + "/confirm",
                    c.version,
                    { edition_version: e.version, review_hash: c.review_hash },
                  );
              }}
            >
              인용 확정
            </button>
          )}
          {canApply(c) && <ApplyForm w={w} c={c} />}
          <NewCitation w={w} edition={e} previous={c} />
          <button
            className="plain warning"
            onClick={() => {
              if (
                confirm(
                  c.project_name +
                    " · " +
                    e.label +
                    " · " +
                    locationText(c.location) +
                    " 연결만 해제할까요? 원문, 메모와 과거 결과는 이력에 남습니다.",
                )
              )
                void w.write(
                  "/citations/" + c.citation_id + "/detach",
                  c.version,
                );
            }}
          >
            <Unlink2 />
            인용 연결 해제
          </button>
        </>
      )}
    </div>
  );
}
export function Backlinks({ w, rows }: { w: Workspace; rows: Citation[] }) {
  return (
    <section className="panel">
      <Title title="논문 근거" detail={rows.length + "개 인용"}>
        <button
          onClick={() =>
            w.go({
              page: "papers",
              project: w.route.project,
              history: w.route.history,
            })
          }
        >
          <BookMarked />
          논문 목록
        </button>
      </Title>
      {rows.map((c) => (
        <Usage w={w} key={c.citation_id} c={c} embedded />
      ))}
    </section>
  );
}
function EditionView({ w, e }: { w: Workspace; e: DetailedEdition }) {
  return (
    <section
      className="panel edition"
      tabIndex={-1}
      id={"edition-" + e.edition_id}
    >
      <div className="spread">
        <h2>
          {e.label || "판본 미지정"} <Badge state={e.state} />
        </h2>
        <ID value={e.edition_id} name="판본" />
      </div>
      <div className="edition-columns">
        <div className="edition-record">
          <dl>
            <dt>출처</dt>
            <dd>{e.source || "미입력"}</dd>
            <dt>출판 단계</dt>
            <dd>{e.stage || "미입력"}</dd>
            <dt>확인</dt>
            <dd>
              {e.checked_on || "미확인"} {e.scope && " · " + e.scope}
            </dd>
          </dl>
          {e.state !== "verified" && (
            <div className="alert">
              {e.state === "needs_check"
                ? "원문 또는 식별 근거를 다시 확인하세요. 기존 기록은 보존됩니다."
                : "PC에서 읽은 범위를 먼저 확인하세요."}{" "}
              인용 확정과 코드·실행 연결은 잠겨 있습니다.
            </div>
          )}
          {(!!e.sha256 || e.verifications.length > 0) && (
            <details>
              <summary>
                원문 해시와 판본 확인 이력 · {e.verifications.length}건
              </summary>
              {e.sha256 && <p className="mono">SHA-256 · {e.sha256}</p>}
              {e.verifications.map((v) => (
                <div key={v.edition_version} className="entry">
                  <small>
                    v{v.edition_version} · {time(v.recorded_at)}{" "}
                    <Badge state={v.state} />
                  </small>
                  <p>
                    {v.evidence.label} {v.evidence.stage} {v.evidence.source}
                  </p>
                  <p>
                    {v.evidence.checked_on} {v.evidence.scope}
                  </p>
                  <small className="mono">{v.evidence.sha256}</small>
                  {v.reason && (
                    <p>
                      {v.reason === "original_changed"
                        ? "원문 확인 실패"
                        : "판본 불일치"}
                    </p>
                  )}
                </div>
              ))}
            </details>
          )}
          {w.me.role === "admin" && (
            <VerifyEdition key={e.version} w={w} e={e} />
          )}
          <Notes rows={e.notes} />
          <AddNote w={w} row={e} />
        </div>
        <div className="citations">
          <div className="spread">
            <h3>프로젝트별 인용 · {e.citations.length}</h3>
          </div>
          {w.snap.project?.state === "active" ? (
            <NewCitation w={w} edition={e} />
          ) : (
            <small>인용을 추가하려면 위에서 활성 프로젝트를 선택하세요.</small>
          )}
          {e.citations.map((c) => (
            <Usage w={w} c={c} key={c.citation_id} />
          ))}
        </div>
      </div>
    </section>
  );
}
export function Papers({ w }: { w: Workspace }) {
  const [adding, setAdding] = useState(false);
  const [search, filter] = useState("");
  const list = w.snap.papers.filter((x) =>
    [x.title, x.identifier, x.authors, ...x.editions.map((e) => e.label)].some(
      (text) => text.toLowerCase().includes(search.trim().toLowerCase()),
    ),
  );
  const p = w.snap.paper;
  const recent = w.snap.citations ?? [];
  const history = (
    <button
      onClick={() =>
        w.go({
          ...w.route,
          history: !w.route.history,
          project:
            w.snap.project?.state === "archived" ? undefined : w.route.project,
        })
      }
    >
      {w.route.history ? "활성 기록만" : "해제·보관 포함"}
    </button>
  );
  if (p)
    return (
      <>
        <div className="spread">
          <Back w={w} to={{ ...w.route, id: undefined }}>
            논문 목록
          </Back>
          {history}
        </div>
        <Title
          title={p.title}
          detail={[p.authors, p.identifier].filter(Boolean).join(" · ")}
        >
          <ID name="논문" value={p.paper_id} />
        </Title>
        <div className="spread edition-index">
          <div className="actions">
            {p.editions.length > 1 &&
              p.editions.map((e, i) => (
                <button
                  key={e.edition_id}
                  onClick={() =>
                    document.getElementById("edition-" + e.edition_id)?.focus()
                  }
                >
                  {e.label || "판본 " + (i + 1)}
                </button>
              ))}
          </div>
          <MoreEdition w={w} paper={p} />
        </div>
        {p.editions.map((e) => (
          <EditionView w={w} e={e} key={e.edition_id} />
        ))}
      </>
    );
  return (
    <>
      <Title
        title={"내 서재 · " + w.snap.papers.length}
        detail="판본은 공유하고 채택 이유는 프로젝트마다 기록합니다."
      >
        {history}
        <button
          className={adding ? undefined : "primary"}
          onClick={() => setAdding(!adding)}
        >
          {adding ? (
            "작성 취소"
          ) : (
            <>
              <Plus />
              논문 추가
            </>
          )}
        </button>
      </Title>
      {adding ? (
        <PaperForm w={w} />
      ) : (
        <>
          {recent.length > 0 && (
            <section className="panel">
              <h3>{w.snap.project!.name}의 인용</h3>
              {recent.map((c) => (
                <button
                  key={c.citation_id}
                  id={"recent-" + c.citation_id}
                  data-destination={"citation-" + c.citation_id}
                  className="plain recent-citation"
                  onClick={() => w.go({ ...w.route, id: c.paper.paper_id })}
                >
                  <Badge state={c.detached_at ? "detached" : c.state} />
                  <span>
                    {c.paper.title} · {locationText(c.location)}
                  </span>
                  <ChevronRight />
                </button>
              ))}
            </section>
          )}
          <input
            type="search"
            aria-label="논문 검색"
            placeholder="제목, 저자, 식별자 또는 판본으로 검색"
            value={search}
            onChange={(e) => filter(e.target.value)}
          />
          {!list.length && (
            <Empty
              title={
                search ? "일치하는 논문이 없습니다" : "첫 논문을 등록하세요"
              }
            >
              <p>
                직접 확인하기 전에도 판본과 인용 위치를 임시 저장할 수 있습니다.
              </p>
            </Empty>
          )}
          {list.map((x) => (
            <button
              key={x.paper_id}
              className="paper-tile"
              id={"paper-" + x.paper_id}
              onClick={() => w.go({ ...w.route, id: x.paper_id })}
            >
              <span className="spread">
                <strong>
                  <BookOpen /> {x.title}
                </strong>
                <ChevronRight />
              </span>
              <small>
                {x.authors} · {x.identifier}{" "}
                {x.candidates.length > 0
                  ? " · 중복 후보 " + x.candidates.length + "건"
                  : ""}
              </small>
              <span className="actions">
                {x.editions.map((e) => (
                  <span key={e.edition_id}>
                    <Badge state={e.state} /> {e.label || "판본 미지정"}
                  </span>
                ))}
              </span>
            </button>
          ))}
        </>
      )}
    </>
  );
}
