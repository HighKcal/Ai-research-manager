import { createRoot } from "react-dom/client";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  ArrowRight,
  BookOpen,
  CalendarDays,
  GitBranch,
  ChevronDown,
  Code2,
  FlaskConical,
  Inbox,
  MessagesSquare,
  LayoutGrid,
  LockKeyhole,
  RefreshCw,
  Settings2,
  Shield,
  X,
} from "lucide-react";
import { encodeRoute, parseRoute } from "./network";
import type { Page, Workspace } from "./types";
import { Badge, Mark, Projects, time } from "./ui";
import { Admin, Code, ProjectOverview, Settings } from "./Management";
import { useWorkspace } from "./workspace";
import { Tasks, InboxView } from "./Tasks";
import { Experiments } from "./Experiments";
import { Activity } from "./Activity";
import { Papers } from "./Papers";
import "./style.css";
import "./activity.css";
import "./review.css";
import "./experiments.css";

const pages = {
  home: ["작업실", LayoutGrid],
  inbox: ["받은함", Inbox],
  tasks: ["작업", MessagesSquare],
  experiments: ["실험", FlaskConical],
  papers: ["논문", BookOpen],
  code: ["코드", Code2],
  settings: ["설정", Settings2],
  admin: ["PC 관리", Shield],
} as const;
function SignIn({
  login,
  message,
  busy,
  returning,
}: {
  login: (secret: string) => Promise<void>;
  message: string;
  busy: boolean;
  returning: boolean;
}) {
  const [secret, setSecret] = useState("");
  return (
    <main className="login">
      <div className="brand">
        <Mark />
        AIRM
      </div>
      <article>
        <div className="illus">
          <svg viewBox="0 0 320 164" aria-hidden="true">
            <defs>
              <pattern
                id="grid"
                width="16"
                height="16"
                patternUnits="userSpaceOnUse"
              >
                <circle cx="8" cy="8" r=".9" fill="#87bcb3" />
              </pattern>
            </defs>
            <rect width="320" height="164" fill="url(#grid)" opacity=".45" />
            <g fill="none" strokeWidth="2.5" strokeLinecap="round">
              <path
                d="M-5 132C72 132 77 44 149 44S245 124 330 61"
                stroke="#8ed5c4"
              />
              <path
                d="M-5 77C54 42 105 120 168 120S227 36 330 36"
                stroke="#ffca80"
              />
              <path
                d="M106 12V152M218 12V152"
                stroke="#9bd0c3"
                strokeWidth="1"
                strokeDasharray="3 5"
              />
            </g>
            <g fill="#133f39" strokeWidth="3">
              <circle cx="106" cy="55" r="6" stroke="#8ed5c4" />
              <circle cx="218" cy="95" r="6" stroke="#ffca80" />
            </g>
          </svg>
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void login(secret);
            setSecret("");
          }}
        >
          <h1>연구 작업실 로그인</h1>
          <p>이 기기에 발급한 로그인 비밀을 입력하세요.</p>
          <label>
            로그인 비밀
            <input
              type="password"
              name="secret"
              autoComplete="off"
              required
              value={secret}
              onChange={(e) => setSecret(e.target.value)}
              placeholder="기기별 로그인 비밀"
            />
          </label>
          {message && (returning || !message.startsWith("세션이")) && (
            <p className="error" role="alert">
              {message}
            </p>
          )}
          <button type="submit" className="primary" disabled={busy || !secret}>
            {busy ? "확인 중" : "로그인"}
            <ArrowRight />
          </button>
        </form>
      </article>
      <small>
        <LockKeyhole /> 개인 연구 환경 · AIRM 0.1
      </small>
    </main>
  );
}

function Content({ w }: { w: Workspace }) {
  if (w.route.page === "admin") return <Admin w={w} />;
  if (w.route.page === "settings") return <Settings w={w} />;
  if (w.route.page === "inbox") return <InboxView w={w} />;
  if (w.route.page === "papers") return <Papers w={w} />;
  if (!w.snap.project)
    return (
      <>
        {w.route.page === "home" && w.snap.projects.length > 0 && (
          <Activity w={w} />
        )}
        <Projects w={w} />
      </>
    );
  if (w.route.page === "tasks")
    return (
      <Tasks
        w={w}
        key={
          w.snap.currentTask?.conversation_id ??
          w.route.dialog ??
          w.snap.conversations[0]?.conversation_id
        }
      />
    );
  if (w.route.page === "experiments") return <Experiments w={w} />;
  if (w.route.page === "code") return <Code w={w} />;
  return (
    <>
      <Activity w={w} />
      <ProjectOverview w={w} />
    </>
  );
}

const primary: Page[] = ["home", "inbox", "tasks", "experiments", "papers"];
function Navigation({ w, tools = false }: { w: Workspace; tools?: boolean }) {
  const links: Page[] = tools ? ["code", "settings"] : primary;
  if (tools && w.me.role === "admin") links.push("admin");
  const count = w.snap.requests.filter((r) => r.state === "pending").length;
  return (
    <nav
      className={tools ? "tools" : "destinations"}
      aria-label={tools ? "코드와 환경" : "주요 메뉴"}
    >
      {links.map((page) => {
        const [name, Icon] = pages[page];
        return (
          <button
            key={page}
            aria-label={name}
            aria-description={
              page === "inbox" && count
                ? "응답 대기 " + count + "건"
                : undefined
            }
            aria-current={page === w.route.page ? "page" : undefined}
            onClick={() =>
              w.go({
                page,
                baseline:
                  page === "experiments" && w.route.page === page
                    ? w.route.baseline
                    : undefined,
                project:
                  page === "admin" || page === "settings"
                    ? undefined
                    : w.route.project,
                history: w.route.history,
              })
            }
          >
            <Icon />
            <span>{name}</span>
            {page === "inbox" && count > 0 && (
              <b className="count" aria-label={"응답 대기 " + count + "건"}>
                {count}
              </b>
            )}
          </button>
        );
      })}
    </nav>
  );
}

// Keep only non-decision list targets in memory. A lock or new account clears
// the return path. Never persist a draft or restore focus to a decision.
function useReadingPosition(w: Workspace | undefined, reset: boolean) {
  const saved = useRef(new Map<string, { el: string; top: number }>());
  const current = useRef("");
  const owner = useRef("");
  const anchor = useRef<string | undefined>(undefined);
  const here = w && !w.route.notice ? encodeRoute(w.route) : "";
  const session = w?.me.session_id;
  useLayoutEffect(() => {
    if (reset || (session && owner.current !== session)) {
      saved.current.clear();
      anchor.current = undefined;
      current.current = "";
      owner.current = session ?? "";
    }
    if (!here || !session) return;
    if (current.current !== here) {
      const back = saved.current.get(here);
      const entry = anchor.current && document.getElementById(anchor.current);
      const target = entry || (back && document.getElementById(back.el));
      (target ?? document.querySelector<HTMLElement>("h1"))?.focus({
        preventScroll: true,
      });
      window.scrollTo(0, entry ? 0 : (back?.top ?? 0));
      if (target) target.scrollIntoView({ block: entry ? "start" : "nearest" });
      anchor.current = undefined;
      saved.current.delete(here);
    }
    current.current = here;
    function remember(event: MouseEvent) {
      const button =
        event.target instanceof Element
          ? event.target.closest<HTMLButtonElement>("button[id]")
          : null;
      anchor.current = button?.dataset.destination;
      if (!button) return;
      const positions = saved.current;
      if (positions.size >= 16)
        positions.delete(positions.keys().next().value!);
      positions.set(here, { el: button.id, top: scrollY });
    }
    document.addEventListener("click", remember, true);
    return () => document.removeEventListener("click", remember, true);
  }, [here, session, reset]);
}

// A focused field can end up under the bottom bar when rotating the phone.
// Don't scroll the reader on polls or on resizes where it still fits.
function useVisibleInput(sticky: boolean) {
  useLayoutEffect(() => {
    const header = document.querySelector(".workspace > header");
    if (!sticky || !header) return;
    const root = document.documentElement.style;
    const size = () =>
      root.setProperty(
        "--sticky",
        header.getBoundingClientRect().height + "px",
      );
    const observer = new ResizeObserver(size);
    size();
    observer.observe(header);
    return () => {
      observer.disconnect();
      root.removeProperty("--sticky");
    };
  }, [sticky]);
  useEffect(() => {
    const viewport = window.visualViewport;
    let frame = 0;
    function adjust() {
      const field = document.activeElement;
      if (!field?.matches(".canvas :is(input, textarea, select)")) return;
      const box = field.getBoundingClientRect();
      const header = document.querySelector(".workspace > header");
      const nav = document.querySelector(".destinations");
      const root = getComputedStyle(document.documentElement);
      const inset = (side: "top" | "bottom") =>
        parseFloat(root.getPropertyValue("--safe-" + side)) || 0;
      const visibleTop = viewport?.offsetTop ?? 0;
      const top = Math.max(
        visibleTop,
        inset("top"),
        header?.getBoundingClientRect().bottom ?? 0,
      );
      const bottom = Math.min(
        visibleTop + (viewport?.height ?? innerHeight),
        nav && getComputedStyle(nav).position === "fixed"
          ? nav.getBoundingClientRect().top
          : innerHeight - inset("bottom"),
      );
      // getBoundingClientRect excludes the keyboard focus indicator.
      const space = (bottom - top - box.height) / 2;
      if (space < 0) return;
      const style = getComputedStyle(field);
      const ring = Math.max(
        0,
        parseFloat(style.outlineWidth) + parseFloat(style.outlineOffset),
      );
      const edge = Math.min(space, ring);
      const gap = Math.min(space, Math.max(8, ring + 1));
      if (box.bottom + edge > bottom)
        window.scrollBy(0, box.bottom - bottom + gap);
      else if (box.top - edge < top) window.scrollBy(0, box.top - top - gap);
    }
    function resize() {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(adjust);
    }
    window.addEventListener("resize", resize);
    viewport?.addEventListener("resize", resize);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", resize);
      viewport?.removeEventListener("resize", resize);
    };
  }, []);
}

function App() {
  const {
    workspace: w,
    mode,
    message,
    busy,
    last,
    login,
    go,
    uncertain,
    refresh,
    dismiss,
  } = useWorkspace();
  useVisibleInput(
    !w?.route.notice &&
      (w?.route.page === "tasks" || w?.route.page === "inbox"),
  );
  useReadingPosition(
    w,
    mode === "failed" || mode === "login" || !!w?.route.notice,
  );
  if (mode === "login")
    return <SignIn {...{ login, message, busy }} returning={!!last} />;
  if (!w)
    return (
      <main className="login">
        <div className="brand">
          <Mark />
          AIRM
        </div>
        {mode === "failed" ? (
          <>
            <h1 role="alert">화면이 잠겼습니다</h1>
            <p>{message}</p>
            <small>마지막 확인 {time(last)}</small>
            <button onClick={refresh}>
              <RefreshCw />
              다시 조회
            </button>
            {parseRoute(location.hash).notice ? (
              <button onClick={() => go({ page: "inbox" })}>받은함</button>
            ) : (
              <button onClick={() => go({ page: "home" })}>작업실로</button>
            )}
          </>
        ) : (
          <p role="status">최신 상태 조회 중…</p>
        )}
      </main>
    );
  if (w.route.notice)
    return (
      <main className="workspace notice">
        <div className="canvas">
          <h1 tabIndex={-1}>알림에서 연 요청</h1>
          <p>
            최신 상태를 조회했습니다. 응답하려면 받은함에서 다시 검토하세요.
          </p>
          <InboxView w={w} />
        </div>
      </main>
    );
  const p =
    w.snap.project ??
    (w.snap.review &&
      w.snap.projects.find(
        (project) => project.project_id === w.snap.review?.project_id,
      ));
  const inTask = ["inbox", "tasks"].includes(w.route.page);
  const requested =
    w.snap.review?.conversation_id ??
    w.snap.currentTask?.conversation_id ??
    w.route.dialog;
  const conversation = inTask
    ? requested
      ? w.snap.conversations.find((c) => c.conversation_id === requested)
      : w.route.page === "tasks"
        ? w.snap.conversations[0]
        : undefined
    : undefined;
  const account = conversation
    ? conversation.account === "simulation"
      ? "모의 계정"
      : conversation.account.startsWith("trial-")
        ? "실제 Codex 시험"
        : "실제 Codex"
    : p?.codex?.permit && !p.codex.reason
      ? "Codex 사용 가능"
      : p?.spec.simulation
        ? "모의 계정"
        : "연동 꺼짐";
  const detail = !!(
    w.snap.review ||
    w.snap.run ||
    w.snap.paper ||
    w.snap.revision
  );
  const today = new Date(w.me.server_time).toLocaleDateString("ko-KR", {
    month: "long",
    day: "numeric",
    weekday: "long",
  });
  return (
    <div className={"layout page-" + w.route.page + (detail ? " detail" : "")}>
      <a
        href="#content"
        className="skip"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("content")?.focus();
        }}
      >
        본문으로 건너뛰기
      </a>
      <aside>
        <button
          className="brand"
          onClick={() => go({ page: "home" })}
          aria-label="AIRM 전체 작업실"
        >
          <Mark />
          AIRM
        </button>
        <Navigation w={w} />
        <Navigation w={w} tools />
        <footer>
          <div className="avatar" aria-hidden="true">
            {Array.from(w.me.name)[0]}
          </div>
          <div>
            <b>{w.me.name}</b>
            <small>{w.me.role === "admin" ? "PC 관리자" : "등록 기기"}</small>
          </div>
        </footer>
      </aside>
      <main className="workspace">
        <header>
          <div className="selection">
            <select
              title={p?.name || "전체 프로젝트"}
              aria-label="프로젝트 선택"
              value={p?.project_id || ""}
              onChange={(e) =>
                go({
                  page:
                    w.route.page === "settings" || w.route.page === "admin"
                      ? "home"
                      : w.route.page,
                  id: w.route.page === "papers" ? w.route.id : undefined,
                  project: e.target.value,
                  history: w.route.history,
                })
              }
            >
              <option value="">전체 프로젝트</option>
              {w.snap.projects
                .filter((x) => x.state !== "blocked")
                .map((row) => (
                  <option key={row.project_id} value={row.project_id}>
                    {row.name}
                  </option>
                ))}
            </select>
            <ChevronDown />
          </div>
          {p && (
            <div
              className="context"
              tabIndex={0}
              role="group"
              aria-label="프로젝트 작업 범위"
            >
              <span className="context-branch">
                <GitBranch />
                {p.proof.branch || "로컬"}
              </span>
              <span className="mono">
                {conversation?.cwd ??
                  (p.spec.cwd === "." ? "루트" : p.spec.cwd)}
              </span>
              <span>{account}</span>
              {p.state === "archived" && <Badge state="archived" />}
            </div>
          )}
          <button
            className="sync plain"
            aria-label="작업실 최신 상태 조회"
            disabled={busy}
            title={"마지막 확인 " + time(last)}
            onClick={refresh}
          >
            <RefreshCw />
            {last && (
              <time>
                {new Date(last).toLocaleTimeString("en-GB", { hour12: false })}
              </time>
            )}
          </button>
        </header>
        <div className="canvas">
          <div className={detail ? "sr-only" : "view-heading"}>
            <h1 id="content" tabIndex={-1}>
              {pages[w.route.page][0]}
            </h1>
            {w.route.page === "home" && (
              <span className="today">
                <CalendarDays />
                {today}
              </span>
            )}
          </div>
          {message && (
            <div className="toast" role="alert">
              {message}
              <button className="plain" aria-label="닫기" onClick={dismiss}>
                <X />
              </button>
            </div>
          )}
          {uncertain && (
            <section className="alert">
              <h3>전송 결과 확인 필요</h3>
              <p>
                이 조작의 접수 기록이 없습니다. 자동으로 다시 보내지 않습니다.
              </p>
              <div className="actions">
                <button disabled={busy} onClick={refresh}>
                  다시 조회
                </button>
                <button
                  disabled={busy}
                  onClick={() =>
                    void w.write("/operations/" + uncertain + "/close", 0)
                  }
                >
                  미접수로 종결
                </button>
              </div>
            </section>
          )}
          <fieldset
            disabled={w.busy}
            className="surface"
            aria-label={pages[w.route.page][0] + " 내용"}
            key={w.route.project}
          >
            <Content w={w} />
          </fieldset>
        </div>
      </main>
    </div>
  );
}
if (import.meta.env.PROD && "serviceWorker" in navigator) {
  void navigator.serviceWorker
    .register("/sw.js", { scope: "/", updateViaCache: "none" })
    .catch(() => {
      /* Settings reports availability. */
    });
}
createRoot(document.getElementById("root")!).render(<App />);
