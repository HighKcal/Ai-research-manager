import { useState, type ReactNode } from "react";
import {
  Check,
  Copy,
  ArrowLeft,
  ArrowUpRight,
  Layers3,
  Folder,
  ChevronRight,
  GitBranch,
} from "lucide-react";
import { explain } from "./network";
import type { Route, Workspace } from "./types";
export const time = (ms: number | undefined | null) =>
  ms
    ? new Date(ms).toLocaleString("ko-KR", {
        dateStyle: "short",
        timeStyle: "medium",
        hour12: false,
      })
    : "—";
export const clock = (ms: number) =>
  new Date(ms).toLocaleTimeString("en-GB", {
    hour: "2-digit",
    minute: "2-digit",
  });
export function moment(ms: number, now: number) {
  const date = new Date(ms);
  return (
    (date.toDateString() === new Date(now).toDateString()
      ? ""
      : date.toLocaleDateString("ko-KR", {
          month: "numeric",
          day: "numeric",
          ...(date.getFullYear() !== new Date(now).getFullYear()
            ? { year: "numeric" }
            : {}),
        }) + " ") + clock(ms)
  );
}
export const requestNames: Record<string, string> = {
  question: "질문",
  file: "파일 변경",
  network: "네트워크",
  command: "명령",
  permissions: "권한 추가",
};
export const short = (id?: string | null) => (id ? id.slice(0, 8) : "—");
export function Mark() {
  return (
    <span className="mark" aria-hidden="true">
      <svg viewBox="0 0 40 40">
        <path
          d="M4 30 16 8h8L12 30m10-16 10 16H21l-4-6"
          fill="none"
          stroke="currentColor"
          strokeWidth="4.5"
          strokeLinejoin="round"
          strokeLinecap="round"
        />
      </svg>
    </span>
  );
}
const words: Record<string, string> = {
  active: "활성",
  archived: "보관",
  blocked: "확인 필요",
  opening: "연결 중",
  idle: "대기",
  closed: "닫힘",
  queued: "대기열",
  starting: "준비 중",
  running: "실행 중",
  failed: "실패",
  completed: "완료",
  succeeded: "정상 종료",
  interrupted: "중단",
  interrupting: "중단 중",
  unknown: "미확정",
  pending: "응답 대기",
  declined: "거절",
  accepted: "허용",
  cancelled: "취소",
  expired: "만료",
  invalidated: "무효화",
  none: "미시도",
  attempted: "시도권 확정",
  written: "송신 완료",
  suppressed: "전송 차단",
  matched: "일치",
  mismatch: "불일치",
  unverified: "미검증",
  draft: "임시",
  verified: "판본 확인",
  confirmed: "확정",
  needs_check: "재확인 필요",
  detached: "해제",
  valid: "수집 성공",
  invalid: "형식 오류",
  missing: "결측",
  finalizing: "수집 중",
  skipped: "건너뜀",
  held: "보류",
  inProgress: "진행 중",
  answered: "답변 기록",
  closing: "정리 중",
  recorded: "기록",
  unjudged: "미판정",
  supported: "지지",
  unsupported: "미지지",
  partial: "부분값",
  improved: "개선",
  worse: "악화",
  resolved: "대기 종료",
  in_progress: "진행 중",
  stopped: "정지",
  equal: "같음",
};
export const label = (value: string) => words[value] ?? value;
export function Badge({ state }: { state: string }) {
  return <span className={"badge " + state}>{label(state)}</span>;
}
export function CopyValue({
  value,
  name,
  children,
}: {
  value: string;
  name: string;
  children?: ReactNode;
}) {
  const [done, setDone] = useState(false);
  return (
    <button
      title={value}
      className={children ? "id" : "copy icon-button"}
      aria-label={name + " 복사 " + value}
      type="button"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(value);
          setDone(true);
          setTimeout(() => setDone(false), 1400);
        } catch {
          window.prompt(name, value);
        }
      }}
    >
      {children} {done ? <Check /> : <Copy />}
      <span className="sr-only" role="status">
        {done ? name + " 복사 완료" : ""}
      </span>
    </button>
  );
}
export function ID({ value, name = "ID" }: { value: string; name?: string }) {
  return (
    <CopyValue value={value} name={name}>
      {name} {short(value)}
    </CopyValue>
  );
}
const reasons: Record<string, string> = {
  codex_disabled_invalid:
    "실제 Codex 설정을 읽을 수 없습니다. PC에서 설정 파일의 권한과 형식을 확인하세요.",
  snapshot_changed:
    "등록한 사본이 변경됐습니다. PC에서 파일과 코드 버전을 확인하세요.",
  command_scope_unverified:
    "실행 범위를 검증할 수 없어 이 명령을 허용할 수 없습니다.",
  permissions_not_supported: "추가 권한을 허용할 수 없습니다.",
  incomplete_or_unsafe_diff:
    "변경 전체를 확인할 수 없거나 허용 범위를 벗어났습니다.",
  trial_disconnect:
    "단절 시험으로 송신 직후 연결을 닫았습니다. 응답을 다시 보내지 않습니다.",
  user_interrupt: "사용자가 작업 중단을 요청했습니다.",
  expired: "요청 기한이 지났습니다.",
  device_revoked: "기기 자격이 철회되었습니다.",
};
export function Diagnostic({
  code,
  message,
}: {
  code: string;
  message?: string;
}) {
  const text = message ?? reasons[code] ?? explain(code);
  return (
    <div className="diagnostic">
      <span>
        {text === code
          ? "상태를 확인할 수 없습니다. 최신 상태를 조회하고 PC에서 기록을 확인하세요."
          : text}
      </span>
      <details>
        <summary>진단 코드</summary>
        <CopyValue value={code} name="진단 코드">
          {code}
        </CopyValue>
      </details>
    </div>
  );
}
export function Empty({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <section className="empty">
      <Layers3 />
      <h3>{title}</h3>
      {children}
    </section>
  );
}
export function Back({
  w,
  to,
  children,
}: {
  w: Workspace;
  to: Route;
  children: ReactNode;
}) {
  return (
    <button type="button" className="plain back" onClick={() => w.go(to)}>
      <ArrowLeft />
      {children}
    </button>
  );
}
export function Title({
  title,
  detail,
  children,
}: {
  title: string;
  detail?: string;
  children?: ReactNode;
}) {
  return (
    <div className="section-title">
      <div>
        <h2>{title}</h2>
        {detail && <small>{detail}</small>}
      </div>
      <div className="actions">{children}</div>
    </div>
  );
}
export function Projects({ w }: { w: Workspace }) {
  const { projects } = w.snap;
  const [query, setQuery] = useState("");
  const visible = projects.filter((p) =>
    [p.name, p.proof?.branch, p.project_id].some((text) =>
      text?.toLowerCase().includes(query.trim().toLowerCase()),
    ),
  );
  const empty =
    w.me.role === "admin"
      ? "첫 프로젝트를 등록하세요"
      : "등록된 프로젝트가 없습니다";
  return (
    <>
      <Title
        title={w.route.page === "home" ? "프로젝트" : "프로젝트 선택"}
        detail={projects.length + "개 등록"}
      >
        {(projects.length > 6 || query) && (
          <input
            className="find-project"
            aria-label="프로젝트 검색"
            type="search"
            placeholder="이름, 브랜치, ID 검색"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        )}
        <button
          onClick={() => w.go({ page: "home", history: !w.route.history })}
        >
          {w.route.history ? "활성만 보기" : "보관함 포함"}
        </button>
      </Title>
      {projects.length === 0 ? (
        <Empty title={empty}>
          <p>
            PC 터미널에서 실행 양식과 파일 범위를 지정한 뒤 관리 화면에서
            확인합니다.
          </p>
          {w.me.role === "admin" && (
            <button className="primary" onClick={() => w.go({ page: "admin" })}>
              PC 관리 열기 <ArrowUpRight />
            </button>
          )}
        </Empty>
      ) : (
        <section className="projects">
          {!visible.length && (
            <Empty title="검색한 프로젝트가 없습니다">
              <button onClick={() => setQuery("")}>검색 지우기</button>
            </Empty>
          )}
          {visible.map((p) => (
            <button
              id={"project-" + p.project_id}
              key={p.project_id}
              className="project-tile"
              disabled={p.state === "blocked" && w.me.role !== "admin"}
              onClick={() =>
                p.state === "blocked"
                  ? w.go({ page: "admin" })
                  : w.go({
                      page: w.route.page,
                      project: p.project_id,
                      history: p.state === "archived",
                    })
              }
            >
              <Folder />
              <span>
                <strong>{p.name}</strong>
                <small className="mono">{short(p.project_id)}</small>
              </span>
              <span className="branch">
                {p.state === "blocked" ? (
                  w.me.role === "admin" ? (
                    "PC 관리에서 확인"
                  ) : (
                    "PC에서 등록 확인 필요"
                  )
                ) : (
                  <>
                    <GitBranch />
                    {p.proof?.branch || "로컬 파일"} ·{" "}
                    {p.spec?.cwd === "." ? "루트" : p.spec?.cwd}
                  </>
                )}
              </span>
              <small>{time(p.created_at)}</small>
              <Badge state={p.state} />
              <ChevronRight />
            </button>
          ))}
        </section>
      )}
    </>
  );
}
