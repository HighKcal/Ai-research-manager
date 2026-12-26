import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  Check,
  Clock3,
  RefreshCw,
  WrapText,
  X,
} from "lucide-react";
import {
  changedRange,
  completeFiles,
  currentTarget,
  sameReview,
  splitPath,
} from "./inspection";
import type { Review, ReviewFile, Workspace } from "./types";
import {
  Back,
  Badge,
  CopyValue,
  Diagnostic,
  ID,
  label,
  moment,
  requestNames,
  short,
  time,
} from "./ui";

export function Diff({
  file,
  paths,
  wrap,
  index,
}: {
  file: ReviewFile;
  paths: string[];
  wrap: boolean;
  index: number;
}) {
  const [showAfter, setAfter] = useState(false);
  const [prefix, suffix] = splitPath(file.path, paths);
  const directory = prefix.lastIndexOf("/") + 1;
  const content = useMemo(
    () => changedRange(file.before, file.after),
    [file.before, file.after],
  );
  return (
    <section
      className="file"
      aria-label={"파일 " + (index + 1) + " " + file.path}
    >
      <div className="filepath">
        <code dir="ltr">
          {prefix.slice(0, directory)}
          <wbr />
          {prefix.slice(directory)}
          <mark>{suffix}</mark>
        </code>
        <CopyValue value={file.path} name="전체 경로" />
      </div>
      {content.rangeOnly && (
        <small>
          변경량이 많아 첫 차이부터 마지막 차이까지 한 범위로 표시합니다. 같은
          줄도 포함될 수 있습니다.
        </small>
      )}
      <div
        className="switch narrow"
        role="group"
        aria-label={file.name + " 전후 전환"}
      >
        <button
          type="button"
          aria-pressed={!showAfter}
          onClick={() => setAfter(false)}
        >
          변경 전
        </button>
        <button
          type="button"
          aria-pressed={showAfter}
          onClick={() => setAfter(true)}
        >
          변경 후
        </button>
      </div>
      <div className={"diff " + (showAfter ? "after" : "before")}>
        {(["before", "after"] as const).map((side, i) => {
          const hash = i ? file.after_hash : file.before_hash;
          const title = i ? "변경 후" : "변경 전";
          return (
            <div key={side} className={side}>
              <small>
                {title}
                <span className="mono">{short(hash)}</span>
              </small>
              <pre
                tabIndex={0}
                aria-label={title + " " + file.name}
                className={wrap ? "" : "nowrap"}
                data-side={side}
              >
                {file[side]
                  ? content[side].map((text, part) =>
                      part % 2 && text ? <mark key={part}>{text}</mark> : text,
                    )
                  : !i && hash === null
                    ? "새 파일"
                    : "빈 파일"}
              </pre>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function Processing({ r }: { r: Review }) {
  return (
    <section className="panel processing">
      <h3>처리 기록</h3>
      <dl>
        <dt>결정</dt>
        <dd>
          <Badge state={r.state} /> {time(r.decided_at)}{" "}
          {r.decision_by && <ID value={r.decision_by} name="기기" />}
        </dd>
        <dt>전송</dt>
        <dd>
          <Badge state={r.delivery} /> {time(r.written_at || r.attempted_at)}
        </dd>
        <dt>대기 종료</dt>
        <dd>
          {time(r.closed_at)} {r.closed_at && "· 응답 반영 주체 미확인"}
        </dd>
        <dt>항목 종료</dt>
        <dd>
          {r.item_state ? label(r.item_state) : "미확인"}{" "}
          {r.exit_code !== null && "· 종료 코드 " + r.exit_code}
        </dd>
        <dt>작업 상태</dt>
        <dd>
          <Badge state={r.task_state} />
        </dd>
        <dt>사본 검증</dt>
        <dd>
          <Badge state={r.effect} />
        </dd>
        {r.reason && (
          <>
            <dt>사유</dt>
            <dd>
              <Diagnostic code={r.reason} />
            </dd>
          </>
        )}
      </dl>
      {r.seal && (
        <details>
          <summary>대화 봉인 시점의 사본 대조</summary>
          <p>
            {time(r.seal.at)} · 연결 프로세스 종료 코드{" "}
            {r.seal.exit_code ?? "미확인"}
          </p>
          {r.seal.files.length > 0 && (
            <p>
              이후 작업도 반영된 최종 사본입니다. 파일이 일치해도 이 응답의 도달
              여부는 확정할 수 없습니다.
            </p>
          )}
          {r.seal.files.map((file) => (
            <div className="entry" key={file.path}>
              <code>{file.path}</code>
              <p>
                {file.matches === "before"
                  ? "변경 전과 일치"
                  : file.matches === "after"
                    ? "제안한 변경 후와 일치"
                    : "변경 전후와 모두 다름"}
              </p>
              <pre>{file.hash ?? "파일 없음"}</pre>
            </div>
          ))}
        </details>
      )}
    </section>
  );
}

function Responses({
  r,
  w,
  allow,
  trial,
  deadline,
}: {
  r: Review;
  w: Workspace;
  allow: boolean;
  trial: boolean;
  deadline: number;
}) {
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [disconnect, setDisconnect] = useState(false);
  const control = {
    project_id: r.project_id,
    task_id: r.task_id,
    control_version: r.control_version,
    target_hash: r.target_hash,
    epoch: r.epoch,
  };
  const questions = r.target.questions ?? [];
  if (r.kind === "question")
    return (
      <>
        {questions.map((q) => (
          <fieldset className="stack" key={q.id}>
            <legend>{q.question}</legend>
            {q.options.map((o) => (
              <label key={o.label}>
                <input
                  type="radio"
                  name={q.id}
                  checked={answers[q.id] === o.label}
                  onChange={() => setAnswers({ ...answers, [q.id]: o.label })}
                />
                {o.label} · {o.description}
              </label>
            ))}
          </fieldset>
        ))}
        <button
          type="button"
          className="primary"
          disabled={!questions.length || !questions.every((q) => answers[q.id])}
          onClick={() => {
            if (performance.now() < deadline)
              void w.write(
                "/questions/" + r.request_id + "/answer",
                r.version,
                { ...control, answers },
              );
          }}
        >
          답변 보내기
        </button>
      </>
    );
  const decide = (decision: "accept" | "decline") => {
    if (performance.now() >= deadline || (decision === "accept" && !allow))
      return;
    void w.write("/requests/" + r.request_id + "/decisions", r.version, {
      ...control,
      decision,
      ...(trial && disconnect ? { disconnect_after_write: true } : {}),
    });
  };
  return (
    <>
      {trial && allow && (
        <label>
          <input
            type="checkbox"
            checked={disconnect}
            onChange={(e) => setDisconnect(e.target.checked)}
          />
          단절 시험 · 이 응답을 쓴 직후 연결을 종료합니다. 적용 여부는
          미확정으로 남으며 재전송하지 않습니다.
        </label>
      )}
      <div className="decisions">
        <button
          type="button"
          className="warning"
          onClick={() => decide("decline")}
        >
          <X />
          거절
        </button>
        <button
          type="button"
          className="primary"
          disabled={!allow}
          onClick={() => decide("accept")}
        >
          <Check />한 번 허용
        </button>
      </div>
    </>
  );
}

export function ReviewPanel({ r, w }: { r: Review; w: Workspace }) {
  const [wrap, setWrap] = useState(true);
  const [initial] = useState(r);
  const [deadline] = useState(
    () =>
      performance.now() +
      (r.expires_at - Math.max(r.server_time, w.me.server_time)),
  );
  const [expired, setExpired] = useState(() => r.expires_at <= r.server_time);
  useEffect(() => {
    if (expired || r.state !== "pending") return;
    const timer = setTimeout(
      () => setExpired(true),
      Math.max(0, deadline - performance.now()),
    );
    return () => clearTimeout(timer);
  }, [deadline, expired, r.state]);
  const target = r.target;
  const closed =
    r.state !== "pending" ||
    !!r.closed_at ||
    r.delivery !== "none" ||
    r.task_state !== "running" ||
    r.conversation_state !== "active";
  const timedOut =
    expired || r.expires_at <= Math.max(w.me.server_time, r.server_time);
  const trial = !!target?.account?.startsWith("trial-");
  const adminOnly = trial && w.me.role !== "admin";
  const changed = !sameReview(initial, r) || !currentTarget(w, r);
  const pending =
    !w.route.notice && !closed && !adminOnly && !timedOut && !changed;
  const allow = completeFiles(r);
  const project = w.snap.projects.find((p) => p.project_id === r.project_id);
  const files = Array.isArray(target?.files)
    ? target.files.filter(
        (f) =>
          f?.path &&
          typeof f.before === "string" &&
          typeof f.after === "string",
      )
    : [];
  const paths = files.map((f) => f.path);
  const account =
    target?.account === "simulation"
      ? "모의 사본"
      : trial
        ? "실제 Codex 시험 사본"
        : target?.account
          ? "실제 Codex 전용 사본"
          : "계정 미확인";
  const limited =
    r.kind === "question"
      ? "보고 형식만 전송"
      : allow
        ? "파일 " + files.length + "개 변경 1회"
        : "거절만 가능";
  return (
    <div className="review">
      <div className="spread links">
        <Back
          w={w}
          to={{
            page: "inbox",
            project: w.route.project,
            history: w.route.history,
          }}
        >
          받은함
        </Back>
        {w.route.notice ? (
          <button
            onClick={() =>
              w.go({
                page: "inbox",
                project: r.project_id,
                id: r.request_id,
                history: w.route.history,
              })
            }
          >
            받은함에서 검토
          </button>
        ) : (
          <button
            className="plain"
            onClick={() =>
              w.go({
                page: "tasks",
                project: r.project_id,
                id: r.task_id,
                history: w.route.history,
              })
            }
          >
            작업 보기 <ArrowRight />
          </button>
        )}
      </div>
      <section className="review-main">
        <div className="review-title">
          <h2>{requestNames[r.kind] ?? "요청"} 검토</h2>
          <span
            className={r.state === "pending" ? "deadline" : ""}
            title={time(r.expires_at)}
          >
            <Clock3 />
            {moment(r.expires_at, w.me.server_time)} 만료
          </span>
        </div>
        {r.delivery === "unknown" && (
          <div className="alert">
            <strong>응답이 전달됐는지 확인할 수 없습니다.</strong>
            <p>
              사본만으로는 응답이 도달했는지 알 수 없습니다. 다시 보내지
              않습니다.
            </p>
            <button onClick={w.refresh}>
              <RefreshCw />
              최신 상태 조회
            </button>
          </div>
        )}
        {closed && (
          <div className="outcome" role="status">
            결정 · {label(r.state)}
            <span>전송 · {label(r.delivery)}</span>사본 · {label(r.effect)}
          </div>
        )}
        <dl className="facts">
          <dt>프로젝트</dt>
          <dd>
            {project ? (
              <strong>{project.name}</strong>
            ) : w.route.notice ? (
              "받은함에서 이름과 브랜치를 확인하세요."
            ) : (
              "프로젝트 정보를 확인할 수 없습니다."
            )}{" "}
            {project?.proof.branch && (
              <span className="mono branch"> · {project.proof.branch}</span>
            )}
          </dd>
          <dt>원래 지시</dt>
          <dd>{r.instruction}</dd>
          <dt>사유</dt>
          <dd>{target?.params?.reason || "제공되지 않음"}</dd>
          <dt>허용 범위</dt>
          <dd>
            {account} <code>{target?.cwd}</code> · <strong>{limited}</strong>
            <small>원본 변경과 도구의 외부 접속 차단</small>
          </dd>
        </dl>
        {adminOnly && (
          <p className="alert">
            이 시험 요청은 PC 관리자만 처리할 수 있습니다.
          </p>
        )}
        {!w.route.notice && !closed && !adminOnly && (timedOut || changed) && (
          <div className="alert" role="status">
            {timedOut
              ? "기한이 지나 결정할 수 없습니다."
              : "검토 대상이 바뀌었거나 범위를 확인할 수 없습니다. 최신 요청을 다시 검토하세요."}
            <button onClick={w.refresh}>다시 조회</button>
          </div>
        )}
        {(files.length > 0 || target?.command) && (
          <div className="spread inspect-tools">
            <h3>
              {files.length ? "변경 파일 " + files.length + "개" : "대상 명령"}
            </h3>
            <button className="plain" onClick={() => setWrap(!wrap)}>
              <WrapText />
              {wrap ? "가로 스크롤" : "줄바꿈"}
            </button>
          </div>
        )}
        {target?.command && (
          <>
            <div className="spread">
              <code>
                {target.params?.kind && target.params.kind + " · "}
                실행 폴더 {target.params?.cwd || target.cwd || "미확인"}
              </code>
              <CopyValue name="명령" value={target.command} />
            </div>
            <pre tabIndex={0} className={wrap ? "" : "nowrap"}>
              {target.command}
            </pre>
          </>
        )}
        {target?.network && (
          <p className="alert">
            {target.network.protocol} · {target.network.host} · 포트{" "}
            {target.network.port ?? "미확인"} · 여러 연결 가능
          </p>
        )}
        {target?.params?.permissions && (
          <div className="alert">
            추가 권한을 부여할 수 없습니다. 거절하면 빈 권한 집합을 보냅니다.
            <pre>{JSON.stringify(target.params.permissions, null, 2)}</pre>
          </div>
        )}
        {files.map((file, i) => (
          <Diff
            key={file.path}
            file={file}
            paths={paths}
            index={i}
            wrap={wrap}
          />
        ))}
        {!allow && r.kind !== "question" && (
          <div className="alert">
            <Diagnostic code={target?.blocked ?? "incomplete_or_unsafe_diff"} />
          </div>
        )}
        <div className="spread identifiers">
          <details>
            <summary>요청 원문과 식별자</summary>
            <div className="actions">
              {!project && <ID value={r.project_id} name="프로젝트" />}
              <ID value={r.task_id} name="작업" />
              <ID value={r.item_id} name="항목" />
              <ID value={r.conversation_id} name="대화" />
              {target?.account && <ID value={target.account} name="계정" />}
            </div>
            <p>만료 {time(r.expires_at)}</p>
            <pre tabIndex={0}>{JSON.stringify(target, null, 2)}</pre>
          </details>
          <ID value={r.request_id} name="요청" />
        </div>
        {pending && (
          <>
            {allow && (
              <div className="decision-scope">
                <strong>{project?.name ?? r.project_id}</strong>
                <span>
                  {account} <code>{target.cwd}</code> · {limited}
                </span>
                <span>{moment(r.expires_at, w.me.server_time)} 만료</span>
              </div>
            )}
            <Responses {...{ w, r, allow, trial, deadline }} />
          </>
        )}
      </section>
      <Processing r={r} />
    </div>
  );
}
