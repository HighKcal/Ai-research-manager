import { useCallback, useEffect, useRef, useState } from "react";
import { label } from "./ui";
import { matchesPair } from "./comparison";
import { adviceStatus } from "./gpu";
import {
  api,
  currentRead,
  encodeRoute,
  Fault,
  operationKey,
  parseRoute,
  snapshotPath,
  standalone,
  validKey,
} from "./network";
import type {
  Change,
  RunDetail,
  Comparison,
  Log,
  Review,
  TaskDetail,
  RequestRow,
  Read,
  Operation,
  Receipt,
  Route,
  Session,
  Snapshot,
  Workspace,
} from "./types";

type Mode = "locked" | "login" | "ready" | "failed";
const pendingKey = "airm.pending";
const pending = () => sessionStorage.getItem(pendingKey);
function clear(key: string) {
  if (pending() === key) sessionStorage.removeItem(pendingKey);
}

// Only deliberate in-app navigation can be cancelled. An expired session,
// offline event or notice still locks the current view immediately.
function leaveCitation() {
  return (
    !document.querySelector('form[data-unsaved-citation="true"]') ||
    confirm(
      "저장하지 않은 인용이 사라집니다. 저장하지 않고 이동할까요? 취소하면 계속 작성할 수 있습니다.",
    )
  );
}

export function useWorkspace() {
  const [mode, setMode] = useState<Mode>("locked");
  const [state, setState] = useState<{
    me: Session;
    snap: Snapshot;
    route: Route;
  }>();
  const [busy, setBusy] = useState(false);
  const [checkingReceipt, setCheckingReceipt] = useState(false);
  const [message, setMessage] = useState("");
  const [uncertain, setUncertain] = useState<string>();
  const [last, setLast] = useState<number>();
  const lastView = useRef<Snapshot | undefined>(undefined);
  const reading = useRef<AbortController | undefined>(undefined);
  const sending = useRef(false);
  // Remember only the in-memory operation ID for this editor. Never persist
  // the form, proposed action or consent when a reply is missing.
  const pendingAdvice = useRef<string | undefined>(undefined);
  const session = useRef("");
  const [runFilters, setRunFilters] = useState<Record<string, string>>({});
  const filterScope = useRef("");

  const lock = useCallback((why: Mode = "locked") => {
    reading.current?.abort();
    reading.current = undefined;
    lastView.current = undefined;
    pendingAdvice.current = undefined;
    setCheckingReceipt(false);
    setMode(why);
    setState(undefined);
    if (why !== "locked") setRunFilters({});
  }, []);

  // Optional panels may fail independently. An expired session affects the
  // whole workspace, even if the primary snapshot was read successfully.
  const readExtra = useCallback(
    async <T>(path: string, signal?: AbortSignal) => {
      const owner = session.current;
      try {
        return await api<T>(path, { signal });
      } catch (error) {
        if (
          error instanceof Fault &&
          error.status === 401 &&
          !signal?.aborted &&
          session.current === owner &&
          lastView.current
        ) {
          lock("login");
          setMessage(error.message);
        }
        throw error;
      }
    },
    [lock],
  );

  const load = useCallback(
    async (poll = false): Promise<void> => {
      if (poll && (reading.current || sending.current || !lastView.current))
        return;
      if (!poll) lock();
      if (document.hidden) return;
      if (!navigator.onLine) {
        lock("failed");
        setMessage(new Fault(0, "offline").message);
        return;
      }
      const token = new AbortController();
      reading.current = token;
      const read = <T>(path: string) => api<T>(path, { signal: token.signal });
      const route = parseRoute(location.hash);
      try {
        if (pending()) setCheckingReceipt(true);
        let floor = 0;
        const old = lastView.current;
        const me = await read<Session>("/me");
        if (token.signal.aborted || document.hidden) return;
        if (old && session.current !== me.session_id) {
          void load();
          return;
        }
        session.current = me.session_id;
        if (route.notice) {
          setRunFilters({});
          const ref = await read<
            Read & { request_id: string; project_id: string; archived: boolean }
          >("/notices/" + route.notice);
          if (!currentRead(ref, me, me.as_of_seq))
            throw new Fault(409, "reset");
          const latest = await read<Review>(
            "/requests/" +
              ref.request_id +
              "?project_id=" +
              ref.project_id +
              "&history=" +
              ref.archived,
          );
          if (token.signal.aborted || document.hidden) return;
          if (
            !currentRead(latest, ref, ref.as_of_seq) ||
            !currentRead(latest, old, 0)
          )
            throw new Fault(409, "reset");
          const snap: Snapshot = {
            projects: [],
            projects_version: 0,
            tasks: [],
            conversations: [],
            batches: [],
            papers: [],
            papers_version: 0,
            requests: [],
            next_cursor: null,
            as_of_seq: latest.as_of_seq,
            generation: latest.generation,
            server_time: latest.server_time,
            review: latest,
          };
          lastView.current = snap;
          setState({ me, snap, route: { ...route, history: ref.archived } });
          setUncertain(undefined);
          setLast(Date.now());
          setMode("ready");
          return;
        }
        if (old && poll) {
          let cursor = old.as_of_seq;
          // Moving a directory changes no database rows. The scoped feed also
          // revalidates the active registration before the fast path below.
          const check =
            old.project?.state === "active"
              ? "&project_id=" + old.project.project_id
              : "";
          for (;;) {
            const changes = await read<Change>(
              "/changes?after=" +
                cursor +
                "&generation=" +
                old.generation +
                check,
            );
            if (changes.reset) {
              void load();
              return;
            }
            if (!currentRead(changes, old, cursor)) return;
            floor = changes.next;
            if (!changes.more) break;
            cursor = changes.next;
          }
          if (
            floor === old.as_of_seq &&
            !pending() &&
            !old.run &&
            !old.paper &&
            !old.review
          ) {
            if (!token.signal.aborted) {
              setLast(Date.now());
              setState((s) => s && { ...s, me });
            }
            return;
          }
        }
        const path = snapshotPath(route);
        const snap = await read<Snapshot>(path);
        for (let cursor = snap.next_cursor; cursor;) {
          const next = await read<Snapshot>(
            path + "&cursor=" + encodeURIComponent(cursor),
          );
          if (
            !currentRead(next, snap, snap.as_of_seq) ||
            next.as_of_seq !== snap.as_of_seq
          )
            throw new Fault(409, "reset");
          snap.revisions?.push(...(next.revisions ?? []));
          cursor = next.next_cursor;
          snap.next_cursor = cursor;
        }
        if (
          !currentRead(snap, me, me.as_of_seq) ||
          !currentRead(snap, old, floor)
        )
          throw new Fault(409, "reset");
        const scope = new URLSearchParams();
        if (route.history) scope.set("history", "true");
        if (route.project) scope.set("project_id", route.project);
        const detail = async <T extends Read>(url: string) => {
          const data = await read<T>(url);
          if (!currentRead(data, snap, floor)) throw new Fault(409, "reset");
          return data;
        };
        if (route.page === "papers" && route.id)
          snap.paper = await detail<NonNullable<Snapshot["paper"]>>(
            "/papers/" + route.id + "?history=" + !!route.history,
          );
        if (route.page === "code" && route.id && route.project)
          snap.revision = await detail<NonNullable<Snapshot["revision"]>>(
            "/revisions/" + route.id + "/evidence?" + scope,
          );
        if (route.page === "inbox") {
          if (route.id)
            snap.review = await detail<Review>(
              "/requests/" + route.id + "?" + scope,
            );
          else
            snap.requests = (
              await detail<Read & { requests: RequestRow[] }>(
                "/requests?all_states=true&" + scope,
              )
            ).requests;
        }
        if (route.page === "tasks" && route.project) {
          const id =
            route.id ??
            snap.tasks.find(
              (t) =>
                t.conversation_id ===
                (route.dialog ?? snap.conversations[0]?.conversation_id),
            )?.task_id;
          if (id)
            snap.currentTask = await detail<TaskDetail>(
              "/tasks/" + id + "?" + scope,
            );
        }
        if (route.page === "experiments" && route.id && route.project) {
          const path = "/runs/" + route.id;
          const run = (snap.run = await detail<RunDetail>(path + "?" + scope));
          const base = route.baseline || run.baseline_id || run.run_id;
          const listed = snap.batches.flatMap((b) => b.runs);
          const reference = listed.find((r) => r.run_id === base);
          const target = listed.find((r) => r.run_id === route.id);
          const params = new URLSearchParams(scope);
          params.set("baseline_id", base);
          params.set("target_id", route.id);
          params.set(
            "metric",
            reference?.evaluation.metric || run.plan.evaluation.metric,
          );
          const comparison =
            run.plan.gpu?.purpose === "probe" ||
            reference?.gpu_attempt?.purpose === "probe"
              ? undefined
              : await detail<Comparison>("/compare?" + params);
          // The run may have ended between these reads. The next poll will
          // fetch all three again. Never display a verdict for a different run.
          if (
            comparison &&
            reference &&
            target &&
            run.project_id === route.project &&
            currentRead(comparison, run, run.as_of_seq) &&
            matchesPair(comparison, reference, target) &&
            matchesPair(comparison, reference, run)
          )
            snap.comparison = comparison;
          snap.logs = await Promise.all(
            ["stdout", "stderr"].map((stream) =>
              detail<Log>(path + "/log?stream=" + stream + "&" + scope),
            ),
          );
        }
        const key = pending();
        let missing: string | undefined;
        if (key && validKey(key) && !sending.current) {
          try {
            const result = await read<Receipt & Read>("/operations/" + key);
            if (!token.signal.aborted) {
              const gpu = result.kind?.startsWith("gpu_");
              if (gpu && !currentRead(result, snap, snap.as_of_seq))
                throw new Fault(409, "reset");
              clear(key);
              setMessage(
                result.operation === "closed"
                  ? "미접수로 종결되었습니다."
                  : result.kind === "restricted"
                    ? "접수 기록은 있으나 프로젝트 등록을 확인할 때까지 결과를 열 수 없습니다. 다시 제출하지 마세요."
                    : result.kind === "gpu_advice"
                      ? "조언 요청 기록 · " + adviceStatus(result.state)
                      : result.kind === "request"
                        ? "결정 기록 · " +
                          label(result.state) +
                          " / 전송 · " +
                          label(result.delivery) +
                          " / 사본 · " +
                          label(result.effect)
                        : "기존 요청이 처리되었습니다" +
                          (result.state ? " · " + label(result.state) : ""),
              );
              if (gpu && result.as_of_seq > snap.as_of_seq) {
                // The response can be lost before commit. Do not render an
                // actionable draft older than the receipt we just recovered.
                reading.current = undefined;
                await load(result.kind === "gpu_advice" && poll);
                return;
              }
            }
          } catch (e) {
            if (e instanceof Fault && e.code === "not_recorded") missing = key;
            else if (e instanceof Fault && e.code === "not_found") clear(key);
            else throw e;
          }
        }
        if (token.signal.aborted || document.hidden) return;
        lastView.current = snap;
        setUncertain(missing);
        const view =
          route.page === "experiments"
            ? [
                me.session_id,
                snap.generation,
                route.project,
                !!route.history,
              ].join("/")
            : "";
        if (filterScope.current !== view) {
          setRunFilters({});
          filterScope.current = view;
        }
        setState({ me, snap, route });
        setLast(Date.now());
        setMode("ready");
      } catch (e) {
        if (token.signal.aborted) return;
        setMessage((e as Error).message);
        lock(e instanceof Fault && e.status === 401 ? "login" : "failed");
      } finally {
        if (reading.current === token) {
          reading.current = undefined;
          setCheckingReceipt(false);
        }
      }
    },
    [lock],
  );

  useEffect(() => {
    const show = () => {
      if (document.hidden) lock();
      else void load();
    };
    const hide = () => lock();
    const offline = () => {
      lock("failed");
      setMessage(new Fault(0, "offline").message);
    };
    const hash = () => {
      setMessage("");
      show();
    };
    const traverse = (event: NavigateEvent) => {
      if (
        event.navigationType === "traverse" &&
        event.hashChange &&
        event.cancelable &&
        !parseRoute(new URL(event.destination.url).hash).notice &&
        !leaveCitation()
      )
        event.preventDefault();
    };
    const incoming = (e: MessageEvent) => {
      if (
        !navigator.serviceWorker.controller ||
        e.source !== navigator.serviceWorker.controller ||
        e.data?.type !== "airm.notice"
      )
        return;
      const target =
        typeof e.data.ref === "string" && validKey(e.data.ref)
          ? "#notice//" + e.data.ref
          : "#inbox";
      lock();
      if (location.hash === target) show();
      else location.hash = target;
    };
    navigator.serviceWorker?.addEventListener("message", incoming);
    document.addEventListener("visibilitychange", show);
    window.addEventListener("pagehide", hide);
    window.addEventListener("pageshow", show);
    window.addEventListener("online", show);
    window.addEventListener("offline", offline);
    window.addEventListener("hashchange", hash);
    window.navigation?.addEventListener("navigate", traverse);
    const timer = setInterval(() => void load(true), 3000);
    show();
    return () => {
      clearInterval(timer);
      navigator.serviceWorker?.removeEventListener("message", incoming);
      document.removeEventListener("visibilitychange", show);
      window.removeEventListener("pagehide", hide);
      window.removeEventListener("pageshow", show);
      window.removeEventListener("online", show);
      window.removeEventListener("offline", offline);
      window.removeEventListener("hashchange", hash);
      window.navigation?.removeEventListener("navigate", traverse);
      reading.current?.abort();
    };
  }, [load, lock]);

  // Short turns can reach an approval before the regular change poll.
  // Refresh only the transition to a live conversation or a running task.
  const starting =
    mode === "ready" &&
    state?.route.page === "tasks" &&
    (state.snap.conversations[0]?.state === "opening" ||
      ["queued", "starting"].includes(state.snap.currentTask?.state ?? ""));
  useEffect(() => {
    if (!starting) return;
    const timer = setInterval(() => void load(true), 350);
    return () => clearInterval(timer);
  }, [starting, load]);

  const go = (next: Route) => {
    if (!leaveCitation()) return;
    const dest = encodeRoute(next);
    if (location.hash === "#" + dest) void load();
    else location.hash = dest;
  };
  const refresh = () => {
    if (
      busy ||
      checkingReceipt ||
      sending.current ||
      (uncertain && reading.current)
    )
      return;
    if (leaveCitation()) void load(pending() === pendingAdvice.current);
  };
  const login = async (secret: string) => {
    if (sending.current) return;
    sending.current = true;
    setBusy(true);
    try {
      await api("/sessions", { body: { secret, standalone: standalone() } });
      sending.current = false;
      setMessage("");
      await load();
    } catch (e) {
      setMessage((e as Error).message);
    } finally {
      sending.current = false;
      setBusy(false);
    }
  };
  const write: Operation = async (path, version, data = {}) => {
    const currentRoute = parseRoute(location.hash);
    if (
      !state ||
      state.route.notice ||
      currentRoute.notice ||
      encodeRoute(state.route) !== encodeRoute(currentRoute) ||
      lastView.current !== state.snap ||
      mode !== "ready" ||
      sending.current ||
      document.hidden ||
      !navigator.onLine ||
      (!path.startsWith("/operations/") && pending())
    )
      return;
    const key = operationKey();
    const closing = path.startsWith("/operations/") ? pending() : null;
    if (
      path.startsWith("/operations/") &&
      (!closing ||
        reading.current ||
        path !== "/operations/" + closing + "/close")
    )
      return;
    const advisory = closing
      ? closing === pendingAdvice.current
      : (data.mode === "gpu_simulation" || data.mode === "gpu_metrics") &&
        (path.endsWith("/conversations") || path.endsWith("/tasks"));
    if (advisory && !closing) pendingAdvice.current = key;
    sending.current = true;
    setBusy(true);
    setMessage("");
    reading.current?.abort();
    reading.current = undefined;
    try {
      if (!closing) sessionStorage.setItem(pendingKey, key);
      const result = await api<Receipt>(path, {
        body: { ...data, version, op_id: key },
        csrf: state.me.csrf,
      });
      if (closing && advisory && lastView.current === state.snap) {
        // Keep the original key until its terminal receipt is read. A late
        // commit can win the race with an explicit close.
        sending.current = false;
        await load(true);
        return result;
      }
      clear(closing ?? key);
      // An advisory write changes neither the editor nor the project version.
      // Preserve unsaved conditions. The panel reads the committed ID and the
      // ordinary event poll still invalidates old previews on both devices.
      if (result.kind === "gpu_advice") return result;
      if (path === "/logout") {
        lock("login");
        setMessage("");
        return result;
      }
      await load();
      return result;
    } catch (e) {
      if (e instanceof Fault && e.status > 0 && e.status < 500) clear(key);
      setMessage((e as Error).message);
      sending.current = false;
      // Reconcile the receipt as a poll when the same editor is still active.
      // Authentication, navigation and generation resets still clear the view.
      const reconcile =
        advisory &&
        lastView.current === state.snap &&
        !document.hidden &&
        navigator.onLine &&
        !(e instanceof Fault && (e.status === 401 || e.status === 403));
      await load(reconcile);
    } finally {
      sending.current = false;
      setBusy(false);
    }
  };
  const workspace: Workspace | undefined = state && {
    ...state,
    go,
    readExtra,
    runFilters,
    filterRuns: (batch, value) =>
      setRunFilters((current) => ({ ...current, [batch]: value })),
    write,
    busy: busy || !!uncertain,
    refresh,
  };
  return {
    workspace,
    mode,
    message,
    busy: busy || checkingReceipt,
    last,
    login,
    uncertain,
    go,
    refresh,
    dismiss: () => setMessage(""),
  };
}
